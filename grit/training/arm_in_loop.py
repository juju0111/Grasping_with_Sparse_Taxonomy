"""Arm-in-loop: wrist target (mocap) → batched IK → arm joint position control.

``ArmInLoopMixin`` is mixed into :class:`grit.training.rl_env_base.SubEnvHandler`. It is a
complete no-op unless the scene contains robot-arm actuators (``Training.arm_in_loop: true``
swaps the hand MJCF for an "arm + hand" MJCF, see ``scripts/build_sh5_arm_hand_xml.py``).

The policy action is unchanged — ``[Δxyz | Δrot6d | Δfinger]``. The action applier still
computes a wrist target pose and writes it to the mocap body, but in an arm scene the mocap
is only a *marker* (no weld). This mixin solves IK for that pose every control tick, clamps
the joint velocity and writes the arm joint targets to ``ctrl[arm]``. The hand is welded to
the arm flange, so it moves only as far as the arm servos actually follow.

Everything is configured from ``cfg.Training`` (all keys optional, default = off):

  scene / IK      arm_home_qpos · arm_ik_mode (dls | partial_step) · arm_ik_iters ·
                  arm_ik_damping · arm_ik_nullspace_gain · arm_ik_null_qpos ·
                  arm_ik_limit_probe_deg · arm_qvel_max · arm_ctrl_hz
  gravity         arm_gravcomp (false | body | actuator) · arm_gravcomp_dr
  reset           arm_reset_bank · arm_bank_* · arm_reset_joint_noise · arm_ik_reset_iters
  randomisation   arm_base_dr_xy / _z / _yaw_deg · ctrl_delay_arm_s / _hand_s / _dr_s ·
                  obj_perturb_*
  observation     arm_state_obs · act_hist_obs_k · wrist_hist_obs_k
  action / reward wrist_action_ema · wrist_action_rate_w · pregrasp_open_*

See ``docs/ARM.md`` for what each one does and why it exists.
"""
from __future__ import annotations

import numpy as np
import torch
import warp as wp


class ArmInLoopMixin:
    """Arm-in-loop hooks of ``SubEnvHandler`` (see the module docstring)."""

    arm_on: bool = False
    _cd_on: bool = False
    _ah_k: int = 0
    _wh_k: int = 0
    ARM_STATE_OBS_DIM = 13      # wrist tracking error 6 (pos 3 + rotvec 3, wrist frame) + joint-limit proximity 7

    # ══════════════════════════════════════════════════════════════════════
    # Setup
    # ══════════════════════════════════════════════════════════════════════
    def _arm_setup(self) -> None:
        self.arm_on = False
        self._cd_on = False
        env = self.sampled_env
        aids = getattr(env, "arm_act_ids", None)
        if aids is None or len(aids) == 0:
            return
        import mujoco as _mj                                    # noqa: PLC0415
        from grit.util.arm_ik import BatchedArmIK               # noqa: PLC0415
        m = env.mjm
        tr = env.overall_cfg.Training
        wid = int(self.applier.wrist_body_id)
        # hand mounting relpose: eq_data[3:10] (pos, quat) of the weld whose body2 is the hand base
        rel = None
        for e in range(int(m.neq)):
            if int(m.eq_type[e]) == int(_mj.mjtEq.mjEQ_WELD) and int(m.eq_obj2id[e]) == wid:
                rel = np.asarray(m.eq_data[e, 3:10], dtype=np.float64)
        assert rel is not None, "[arm] arm flange ↔ hand weld not found"
        home = tr.get("arm_home_qpos", None)
        home = list(home) if home is not None else None
        self._arm_ik = BatchedArmIK(
            m, list(env.arm_joint_names), ee_rel_pos=rel[0:3], ee_rel_quat=rel[3:7], home_qpos=home,
            device=str(self.torch_device), dtype=torch.float32,
            damping=float(tr.get("arm_ik_damping", 0.05)),
            nullspace_gain=float(tr.get("arm_ik_nullspace_gain", 0.05)),
            # two-pass joint-limit handling (route around a limit through the redundancy); 0 = clip
            limit_probe=float(np.deg2rad(float(tr.get("arm_ik_limit_probe_deg", 0.0) or 0.0))))
        # The real home pose stays the centre of the reset bank and the start of the fallback
        # IK; only the IK nullspace target can be set apart (arm_ik_null_qpos). A home pose
        # that sits on a joint limit would otherwise pull the arm into that limit.
        self._arm_home_real = self._arm_ik.home.clone()
        _nq = tr.get("arm_ik_null_qpos", None)
        if _nq is not None:
            self._arm_ik.home = torch.as_tensor([float(v) for v in _nq], device=self.torch_device, dtype=torch.float32)
            print(f"[arm] IK nullspace target {np.round(np.asarray(list(_nq), float), 3).tolist()} "
                  f"(home {np.round(self._arm_home_real.cpu().numpy(), 3).tolist()})")
        self._arm_act_t  = torch.as_tensor(np.asarray(aids), device=self.torch_device, dtype=torch.long)
        self._arm_qadr_t = torch.as_tensor(self._arm_ik.qpos_adr, device=self.torch_device, dtype=torch.long)
        self._arm_wqa    = int(m.jnt_qposadr[int(m.body_jntadr[wid])])
        self._arm_wid    = wid
        # Gravity feedforward for the mounted hand (Training.arm_gravcomp: actuator): the weight
        # of the hand tree hanging on the flange weld is converted to arm joint torques
        # τ = J(c)ᵀ·(0,0,M·g) and τ/kp is added to the position-servo setpoint. As on the real
        # servo, the motor itself supplies the compensation, so it only holds inside the
        # actuator forcerange (body gravcomp would ignore the torque limit).
        self._arm_gc_ff = str(tr.get("arm_gravcomp", False)).lower() == "actuator"
        self._arm_gc_dr = float(tr.get("arm_gravcomp_dr", 0.0) or 0.0) if self._arm_gc_ff else 0.0
        self._arm_gc_scale = None
        self._arm_bank_nearest = float(tr.get("arm_bank_nearest_fallback_m", 0.0) or 0.0)
        # IK flavour: "dls" (default — converges every tick) | "partial_step" (follows only a
        # fraction of the target per tick with a strong pull to the reset posture; mirrors a
        # streaming real-robot IK controller). "grit" / "rimotion" are accepted aliases.
        _mode = str(tr.get("arm_ik_mode", "dls") or "dls").lower()
        self._arm_ik_mode = {"grit": "dls", "rimotion": "partial_step"}.get(_mode, _mode)
        assert self._arm_ik_mode in ("dls", "partial_step"), f"arm_ik_mode={_mode!r}"
        self._arm_ps_home = None
        if self._arm_ik_mode == "partial_step":
            self._arm_ps_cfg = dict(
                iters=int(tr.get("arm_ik_ps_iters", 6)), n_solve=int(tr.get("arm_ik_ps_solves", 2)),
                aw=float(tr.get("arm_ik_ps_aw", 0.1)), step=float(np.deg2rad(float(tr.get("arm_ik_ps_step_deg", 6.0)))),
                trim=float(np.deg2rad(float(tr.get("arm_ik_ps_trim_deg", 5.0)))),
                probe=float(np.deg2rad(float(tr.get("arm_ik_ps_probe_deg", 3.0)))),
                k_null=float(tr.get("arm_ik_ps_knull", 0.5)), lam=float(tr.get("arm_ik_ps_lam", 1e-6)))
            self._arm_ps_home = self._arm_home_real.expand(int(self.NWORLD), -1).clone()
            print(f"[arm] IK = partial-step {self._arm_ps_cfg}")
        # wrist action EMA α (y = α·y_prev + (1−α)·a) and wrist action-rate penalty
        self._wema_a = float(tr.get("wrist_action_ema", 0.0) or 0.0)
        self._wema = None
        self._wema_n = int(getattr(self.applier, "finger_off", 9))
        self._wema_reset = torch.ones(int(self.NWORLD), dtype=torch.bool, device=self.torch_device)
        if self._wema_a > 0.0:
            print(f"[arm] wrist action EMA ON — α={self._wema_a} (wrist Δ, {self._wema_n} dims)")
        self._obj_perturb_setup(tr)
        self._pregrasp_open_setup(tr)
        self._wrate_w = float(tr.get("wrist_action_rate_w", 0.0) or 0.0)
        self._wraw_prev = None; self._wrate = None
        self._wrate_reset = torch.ones(int(self.NWORLD), dtype=torch.bool, device=self.torch_device)
        if self._wrate_w > 0.0:
            print(f"[arm] wrist action-rate penalty ON — w={self._wrate_w}")
        if self._arm_gc_ff:
            _hr = int(m.body_rootid[wid])
            _ob = int(getattr(self, "obj_body_id", -1))
            hb = [b for b in range(1, int(m.nbody)) if int(m.body_rootid[b]) == _hr and b != _ob]
            self._arm_gc_bodies = torch.as_tensor(hb, device=self.torch_device, dtype=torch.long)
            jids = [int(_mj.mj_name2id(m, _mj.mjtObj.mjOBJ_JOINT, n)) for n in env.arm_joint_names]
            self._arm_gc_jids = torch.as_tensor(jids, device=self.torch_device, dtype=torch.long)
            self._arm_gc_kp = torch.as_tensor(np.asarray(m.actuator_gainprm[np.asarray(aids), 0], np.float32), device=self.torch_device)
            _cr = np.asarray(m.actuator_ctrlrange[np.asarray(aids)], np.float32)
            _cl = np.asarray(m.actuator_ctrllimited[np.asarray(aids)]).astype(bool)
            self._arm_gc_lo = torch.as_tensor(np.where(_cl, _cr[:, 0], -1e9).astype(np.float32), device=self.torch_device)
            self._arm_gc_hi = torch.as_tensor(np.where(_cl, _cr[:, 1], 1e9).astype(np.float32), device=self.torch_device)
            self._arm_gc_g = float(-m.opt.gravity[2])
            print(f"[arm_gravcomp] actuator feedforward — {len(hb)} hand-tree bodies "
                  f"(mass {float(np.asarray(m.body_mass)[hb].sum()):.2f} kg) → {len(jids)} arm joints, setpoint += τ/kp")
        self._arm_iters       = int(tr.get("arm_ik_iters", 4))
        self._arm_reset_iters = int(tr.get("arm_ik_reset_iters", 60))
        self._arm_reset_noise = float(tr.get("arm_reset_joint_noise", 0.03))
        ctrl_dt = float(m.opt.timestep) * int(self.sim_nstep)
        self._arm_dq_max = float(tr.get("arm_qvel_max", 3.14159)) * ctrl_dt
        self._arm_qpos_t  = wp.to_torch(self.d.qpos)
        self._arm_ctrl_t  = wp.to_torch(self.d.ctrl)
        self._arm_mpos_t  = wp.to_torch(self.d.mocap_pos)
        self._arm_mquat_t = wp.to_torch(self.d.mocap_quat)
        self._arm_xpos_t  = wp.to_torch(self.d.xpos)
        self._arm_xquat_t = None
        N = int(self.NWORLD)
        self._arm_q_cmd = self._arm_home_real.expand(N, -1).clone()
        self._arm_tgt_prev = torch.zeros(N, 3, device=self.torch_device)
        self._arm_tgt_prev_q = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.torch_device).expand(N, -1).clone()
        # Arm control loop faster than the policy (opt-in: Training.arm_ctrl_hz, e.g. 50 / 100;
        # 0 = one zero-order-hold update per policy tick). Between policy ticks the wrist target
        # is interpolated from the previous to the new target (position linear, orientation
        # nlerp) and the IK / arm command is refreshed every sub-tick (the command-delay FIFO
        # runs at sub-tick resolution too). Partial-step IK keeps its total iteration budget per
        # policy tick: iters per sub-tick = iters × n_solve / K (override: arm_ctrl_sub_iters).
        self._arm_K = 1
        _hz = float(tr.get("arm_ctrl_hz", 0) or 0)
        if _hz > 0:
            K, S = int(round(ctrl_dt * _hz)), int(self.sim_nstep)
            assert K >= 1 and S % K == 0, f"arm_ctrl_hz={_hz}: {K} sub-ticks per policy tick must divide sim_nstep {S}"
            self._arm_K = K
            if self._arm_ik_mode == "partial_step":
                c = dict(self._arm_ps_cfg)
                tot = c["iters"] * c["n_solve"]
                c["n_solve"] = 1
                c["iters"] = int(tr.get("arm_ctrl_sub_iters", 0) or max(1, int(round(tot / K))))
                self._arm_ps_cfg_sub = c
            print(f"[arm] control loop {1.0 / (ctrl_dt / K):.0f} Hz — {K} sub-ticks per policy tick "
                  f"(wrist-target interpolation + IK), {S // K} substeps per sub-tick"
                  + (f", partial-step iters/sub-tick {self._arm_ps_cfg_sub['iters']}" if self._arm_ik_mode == "partial_step" else ""))
        self.arm_track_err_torch = torch.zeros(N, device=self.torch_device)   # ‖previous target − current hand position‖
        self.arm_ik_err_torch    = torch.zeros(N, device=self.torch_device)   # IK position residual
        self._arm_bank = None
        self._arm_bank_miss = 0
        self._arm_setup_base_dr(tr)
        self._ctrl_delay_setup(tr)
        if bool(tr.get("arm_reset_bank", True)):
            self._arm_build_reset_bank(tr)
        self.arm_on = True
        print(f"[arm] arm-in-loop ON — joints {list(env.arm_joint_names)} ik={self._arm_ik_mode} ik_iters={self._arm_iters} "
              f"reset_iters={self._arm_reset_iters} dq_max={self._arm_dq_max:.3f} rad/tick "
              f"reset_noise={self._arm_reset_noise} limit_probe={np.rad2deg(self._arm_ik.limit_probe):.1f}°")

    def _pwr_done_index(self) -> torch.Tensor:
        """World indices that are done right now (long, GPU)."""
        return torch.nonzero(wp.to_torch(self.done_mask_wp) != 0, as_tuple=False).flatten()

    # ══════════════════════════════════════════════════════════════════════
    # Arm state obs (opt-in: Training.arm_state_obs)
    # ══════════════════════════════════════════════════════════════════════
    @property
    def arm_obs_dim(self) -> int:
        try:
            tr = self.sampled_env.overall_cfg.Training
            return self.ARM_STATE_OBS_DIM if (bool(tr.get("arm_in_loop", False)) and bool(tr.get("arm_state_obs", False))) else 0
        except Exception:
            return 0

    def _arm_obs(self) -> torch.Tensor:
        """(N,13) = [tracking error pos (wrist frame, ×10, clip ±1) | tracking error rotvec
        (wrist frame, clip ±1) | joint-limit proximity 7 (+1 = upper limit, −1 = lower limit,
        0 = at least ``arm_obs_limit_window`` rad from both)].
        Real robot: encoder FK vs the commanded target, and encoder joint angles — both measurable."""
        from grit.util.arm_ik import quat_wxyz_to_mat, rotmat_log   # noqa: PLC0415
        N = int(self.NWORLD)
        if not getattr(self, "arm_on", False):
            return torch.zeros(N, self.ARM_STATE_OBS_DIM, device=self.torch_device)
        ik, mid, wid = self._arm_ik, int(self.mocap_id), self._arm_wid
        if self._arm_xquat_t is None:
            self._arm_xquat_t = wp.to_torch(self.d.xquat)
        Rw = quat_wxyz_to_mat(self._arm_xquat_t[:, wid])
        Rt = quat_wxyz_to_mat(self._arm_mquat_t[:, mid])
        ep = (Rw.transpose(1, 2) @ (self._arm_mpos_t[:, mid] - self._arm_xpos_t[:, wid]).unsqueeze(-1)).squeeze(-1)
        er = rotmat_log(Rw.transpose(1, 2) @ Rt)
        q = self._arm_qpos_t[:, self._arm_qadr_t]
        w = float(self._arm_lim_w)
        prox = (1.0 - (ik.q_max - q) / w).clamp(0.0, 1.0) - (1.0 - (q - ik.q_min) / w).clamp(0.0, 1.0)
        out = torch.cat([(ep * 10.0).clamp(-1.0, 1.0), er.clamp(-1.0, 1.0), prox], dim=-1)
        return torch.nan_to_num(out)

    # ══════════════════════════════════════════════════════════════════════
    # Robot base placement randomisation (opt-in)
    # ══════════════════════════════════════════════════════════════════════
    def _arm_setup_base_dr(self, tr) -> None:
        """Rigidly move the whole robot (its root body) per world: xy / z translation + yaw.

        IK / FK / the reset bank all work in the *nominal placement* frame; only the
        world↔nominal transform (``_arm_Rw``, ``_arm_tw``) is per world:  x_world = R_w · x_nom + t_w.
        Training knobs: arm_base_dr_xy [m] · arm_base_dr_z [m] · arm_base_dr_yaw_deg — all 0 = off.
        The placement is fixed per world (not resampled per episode)."""
        self._arm_lim_w = float(tr.get("arm_obs_limit_window", 0.5))
        dxy = float(tr.get("arm_base_dr_xy", 0.0) or 0.0); dz = float(tr.get("arm_base_dr_z", 0.0) or 0.0)
        dyaw = float(np.deg2rad(float(tr.get("arm_base_dr_yaw_deg", 0.0) or 0.0)))
        self._arm_dr = (dxy, dz, dyaw)
        self._arm_Rw = None; self._arm_tw = None
        self._arm_dr_keep = None
        if dxy <= 0.0 and dz <= 0.0 and dyaw <= 0.0:
            return
        import mujoco as _mj                                    # noqa: PLC0415
        m = self.sampled_env.mjm
        N, dev = int(self.NWORLD), self.torch_device
        root = int(m.jnt_bodyid[self._arm_ik.joint_ids[0]])
        while int(m.body_parentid[root]) != 0:
            root = int(m.body_parentid[root])
        gen = torch.Generator(device="cpu").manual_seed(int(tr.get("arm_base_dr_seed", 0)))
        u = torch.rand(N, 4, generator=gen) * 2.0 - 1.0
        d = torch.stack([u[:, 0] * dxy, u[:, 1] * dxy, u[:, 2] * dz], dim=-1).to(dev)
        yaw = (u[:, 3] * dyaw).to(dev)
        c, s_ = torch.cos(yaw), torch.sin(yaw)
        Rw = torch.zeros(N, 3, 3, device=dev)
        Rw[:, 0, 0] = c; Rw[:, 0, 1] = -s_; Rw[:, 1, 0] = s_; Rw[:, 1, 1] = c; Rw[:, 2, 2] = 1.0
        c0 = torch.as_tensor(np.asarray(m.body_pos[root]), device=dev, dtype=torch.float32)
        tw = c0 + d - (Rw @ c0)
        # Write the root body pose per world into the mjwarp model (Model.body_pos/quat are
        # (nworld|1, nbody)). ⚠ write IN PLACE — replacing the arrays breaks mjwarp's internal
        # references (every body xpos becomes 0 → NaN).
        mw = self.m
        bp = wp.to_torch(mw.body_pos); bq = wp.to_torch(mw.body_quat)
        assert bp.shape[0] == N and bq.shape[0] == N, (
            f"[arm] base placement randomisation needs per-world Model.body_pos/quat (shape {tuple(bp.shape)})")
        q0 = torch.as_tensor(np.asarray(m.body_quat[root]), device=dev, dtype=torch.float32)   # wxyz
        qy = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], dim=-1)
        w1, x1, y1, z1 = qy.unbind(-1); w2, x2, y2, z2 = q0.unbind(-1)
        qn = torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                          w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], dim=-1)
        bp[:, root] = c0 + d
        bq[:, root] = qn
        self._arm_dr_keep = (bp, bq)
        self._arm_dr_root = root                                # lets the eval video renderer pose each world's base
        self._arm_Rw, self._arm_tw = Rw, tw
        print(f"[arm] base placement randomisation ON — xy ±{dxy} m, z ±{dz} m, yaw ±{np.rad2deg(dyaw):.1f}° "
              f"(fixed per world, root body={_mj.mj_id2name(m, _mj.mjtObj.mjOBJ_BODY, root)})")

    def _arm_to_nom(self, p, R=None, idx=None):
        """world → nominal robot frame. ``idx``: world indices (a subset)."""
        if self._arm_Rw is None:
            return (p, R) if R is not None else p
        Rw = self._arm_Rw if idx is None else self._arm_Rw[idx]
        tw = self._arm_tw if idx is None else self._arm_tw[idx]
        pn = (Rw.transpose(1, 2) @ (p - tw).unsqueeze(-1)).squeeze(-1)
        return (pn, Rw.transpose(1, 2) @ R) if R is not None else pn

    def _arm_to_world(self, p, R, idx=None):
        if self._arm_Rw is None:
            return p, R
        Rw = self._arm_Rw if idx is None else self._arm_Rw[idx]
        tw = self._arm_tw if idx is None else self._arm_tw[idx]
        return (Rw @ p.unsqueeze(-1)).squeeze(-1) + tw, Rw @ R

    # ══════════════════════════════════════════════════════════════════════
    # Reset bank — reachable "hand faces the object" arm postures
    # ══════════════════════════════════════════════════════════════════════
    def _arm_build_reset_bank(self, tr) -> None:
        """Bank of arm postures whose hand pose faces the object spawn area.

        Uniform joint samples → FK → keep those where
          · the hand centre is [min_h, max_h] above the table,
          · the point d≈mean(arm_bank_dist) along the hand-centre +X (approach axis) lies inside
            the object spawn area,
          · over the table footprint, the elbow / wrist joint origins stay above the table + margin,
          · the manipulability √det(JJᵀ) is not in the lowest quantile (no near-singular starts),
          · optional approach-direction / elbow filters (arm_bank_inward_min, _down_min, …).
        A reset then picks, per world, a random entry whose approach ray passes the object
        centre at a distance in [d_lo, d_hi] within ``arm_bank_tol`` → the start posture is
        always inside the arm's reach."""
        from grit.util.sim_core.transforms import t2pr           # noqa: PLC0415
        env, ik, dev = self.sampled_env, self._arm_ik, self.torch_device
        th = float(getattr(env, "table_height", 0.0))
        p_wc, R_wc = t2pr(np.asarray(self.hand_util.rh_hand_center, dtype=float))
        self._arm_hc_p = torch.as_tensor(np.asarray(p_wc), device=dev, dtype=torch.float32)
        self._arm_hc_R = torch.as_tensor(np.asarray(R_wc), device=dev, dtype=torch.float32)
        n_s   = int(tr.get("arm_bank_samples", 1_500_000))
        box   = float(tr.get("arm_bank_obj_xy", 0.30))
        min_h, max_h = float(tr.get("arm_bank_min_h", 0.12)), float(tr.get("arm_bank_max_h", 0.60))
        self._arm_bank_d   = tuple(float(v) for v in tr.get("arm_bank_dist", (0.20, 0.35)))
        self._arm_bank_tol = float(tr.get("arm_bank_tol", 0.03))
        # selection bias (>0): among the matching candidates prefer hands farther from the object
        # (approach distance d) and higher (hand-centre z) —
        # score = U(0,1) + bias·(d normalised + height normalised)/2. 0 = uniform.
        self._arm_bank_far_high = float(tr.get("arm_bank_prefer_far_high", 0.0) or 0.0)
        self._arm_bank_hrange = (min_h, max_h); self._arm_bank_th = th
        tbl_half = float(tr.get("arm_bank_table_half", 0.45))
        _dxy, _dz, _dyaw = getattr(self, "_arm_dr", (0.0, 0.0, 0.0))     # margin for the placement randomisation
        box = box + _dxy + 0.5 * float(np.sin(_dyaw))
        gen = torch.Generator(device=dev).manual_seed(int(tr.get("arm_bank_seed", 0)))
        # arm_bank_home_range: null → uniform over the full joint range / scalar or 7-list (rad) → home ± range
        home_rng = tr.get("arm_bank_home_range", None)
        if home_rng is not None:
            home_rng = torch.as_tensor(
                [float(home_rng)] * ik.n if not hasattr(home_rng, "__len__") else [float(v) for v in home_rng],
                device=dev, dtype=torch.float32)
        keep_q, keep_p, keep_x, keep_m, keep_s = [], [], [], [], []
        # start-posture filters (null → off). align: cos lower bound between the (horizontal)
        # approach axis and shoulder→object, lat: max distance of the hand centre from the
        # horizontal shoulder→object line [m], elbow_dz: max elbow − shoulder height [m].
        _ed = tr.get("arm_bank_elbow_dz_max", None)
        elbow_dz_max = None if _ed is None else float(_ed)
        _al = tr.get("arm_bank_align_min", None); _lt = tr.get("arm_bank_lat_max", None)
        # approach-direction filter (null → off): keep postures where the hand comes from outside
        # the robot toward its inside (approach · inward ≥ inward_min) OR from above
        # (approach · −z ≥ down_min) OR diagonally from the front-top
        # (approach · forward ≥ forward_min and · −z ≥ diag_down_min).
        _in = tr.get("arm_bank_inward_min", None); _dn = tr.get("arm_bank_down_min", None)
        _fw = tr.get("arm_bank_forward_min", None); _fd = tr.get("arm_bank_diag_down_min", None)
        inward_min = None if _in is None else float(_in)
        down_min = None if _dn is None else float(_dn)
        fwd_min = None if _fw is None else float(_fw)
        diag_down_min = 0.0 if _fd is None else float(_fd)
        inward_dir = fwd_dir = None
        if inward_min is not None or down_min is not None or fwd_min is not None:
            import mujoco as _mj                                    # noqa: PLC0415
            _m = env.mjm; _d = _mj.MjData(_m); _mj.mj_kinematics(_m, _d)
            _root = int(_m.jnt_bodyid[ik.joint_ids[0]])
            while int(_m.body_parentid[_root]) != 0:
                _root = int(_m.body_parentid[_root])
            _left = np.asarray(_d.xmat[_root]).reshape(3, 3)[:, 1].copy(); _left[2] = 0.0
            _left /= max(np.linalg.norm(_left), 1e-9)
            _side = -1.0 if "_l_" in str(_mj.mj_id2name(_m, _mj.mjtObj.mjOBJ_JOINT, int(ik.joint_ids[0]))) else 1.0
            inward_dir = torch.as_tensor(_side * _left, device=dev, dtype=torch.float32)   # right arm: robot-left = inward
            _fwd = np.asarray(_d.xmat[_root]).reshape(3, 3)[:, 0].copy(); _fwd[2] = 0.0
            _fwd /= max(np.linalg.norm(_fwd), 1e-9)
            fwd_dir = torch.as_tensor(_fwd, device=dev, dtype=torch.float32)               # robot front
        self._arm_bank_align_min = None if _al is None else float(_al)
        self._arm_bank_lat_max = None if _lt is None else float(_lt)
        uniform_in_limits = bool(tr.get("arm_bank_uniform_in_limits", False))
        with torch.no_grad():
            for _ in range(max(1, n_s // 250_000)):
                u = torch.rand(250_000, ik.n, device=dev, generator=gen)
                if home_rng is None:
                    q = ik.q_min + u * (ik.q_max - ik.q_min)
                else:
                    # sample around home: stay near the kinematic branch (elbow side) of the real home pose
                    H = self._arm_home_real
                    if uniform_in_limits:
                        # uniform inside the limits (clamping would pile mass onto a limit when home sits on one)
                        lo_ = torch.maximum(H - home_rng, ik.q_min); hi_ = torch.minimum(H + home_rng, ik.q_max)
                        q = lo_ + u * (hi_ - lo_)
                    else:
                        q = torch.minimum(torch.maximum(H + (2.0 * u - 1.0) * home_rng, ik.q_min), ik.q_max)
                p, R, J = ik.fk(q, with_jac=True)
                O = ik.last_joint_origins                                  # (N,3,J)
                Rc = R @ self._arm_hc_R
                pc = p + (R @ self._arm_hc_p)
                x = Rc[:, :, 0]
                t = pc + 0.5 * (self._arm_bank_d[0] + self._arm_bank_d[1]) * x
                ok = (pc[:, 2] >= th + min_h + _dz) & (pc[:, 2] <= th + max_h)
                ok &= (t[:, 0].abs() <= box) & (t[:, 1].abs() <= box) & (t[:, 2] >= th - 0.02 - _dz) & (t[:, 2] <= th + 0.25 + _dz)
                over = (O[:, 0, 2:].abs() < tbl_half) & (O[:, 1, 2:].abs() < tbl_half)
                ok &= ~(over & (O[:, 2, 2:] < th + 0.06 + _dz)).any(dim=1)
                mani = torch.sqrt(torch.linalg.det(J @ J.transpose(1, 2)).clamp_min(0.0))
                # drop postures whose elbow (joint4 origin) is more than elbow_dz_max above the shoulder (joint2 origin)
                if elbow_dz_max is not None:
                    ok &= (O[:, 2, 3] - O[:, 2, 1]) <= elbow_dz_max
                if inward_dir is not None:
                    _okd = torch.zeros_like(ok)
                    if inward_min is not None:
                        _okd |= (x @ inward_dir) >= inward_min
                    if down_min is not None:
                        _okd |= (-x[:, 2]) >= down_min
                    if fwd_min is not None:
                        _okd |= ((x @ fwd_dir) >= fwd_min) & ((-x[:, 2]) >= diag_down_min)
                    ok &= _okd
                keep_q.append(q[ok]); keep_p.append(pc[ok]); keep_x.append(x[ok]); keep_m.append(mani[ok])
                keep_s.append(O[ok][:, :, 1])
        q, pc, x, mani = torch.cat(keep_q), torch.cat(keep_p), torch.cat(keep_x), torch.cat(keep_m)
        sh = torch.cat(keep_s)
        if q.shape[0] > 0:
            sel = mani >= torch.quantile(mani[:1_000_000], float(tr.get("arm_bank_mani_q", 0.3)))
            q, pc, x, sh = q[sel], pc[sel], x[sel], sh[sel]
        cap = int(tr.get("arm_bank_max", 200_000))
        if q.shape[0] > cap:
            q, pc, x, sh = q[:cap], pc[:cap], x[:cap], sh[:cap]
        self._arm_bank = (q.contiguous(), pc.contiguous(), x.contiguous())
        self._arm_bank_sh = sh.contiguous()
        print(f"[arm] reset bank: {q.shape[0]} arm postures (from {n_s} samples, "
              f"home_range={'full' if home_rng is None else home_rng.tolist()}) "
              f"dist={self._arm_bank_d} tol={self._arm_bank_tol} table_h={th} "
              f"elbow_dz_max={elbow_dz_max} align_min={self._arm_bank_align_min} lat_max={self._arm_bank_lat_max} "
              f"inward_min={inward_min} down_min={down_min} fwd_min={fwd_min}/diag_down={diag_down_min}")

    def _arm_bank_pick(self, obj_p: torch.Tensor):
        """obj_p (n,3) → (q (n,J), found (n,) bool): a random bank entry whose approach ray passes the object."""
        bq, bp, bx = self._arm_bank
        n = obj_p.shape[0]
        out_q = torch.zeros(n, bq.shape[1], device=obj_p.device)
        found = torch.zeros(n, dtype=torch.bool, device=obj_p.device)
        d_lo, d_hi = float(self._arm_bank_d[0]), float(self._arm_bank_d[1])
        for s0 in range(0, n, 128):
            o = obj_p[s0:s0 + 128]
            v = o[:, None, :] - bp[None, :, :]                             # (c, M, 3)
            d = (v * bx[None]).sum(-1)
            perp = (v - d[..., None] * bx[None]).norm(dim=-1)
            valid = (d >= d_lo) & (d <= d_hi) & (perp <= self._arm_bank_tol)
            if self._arm_bank_align_min is not None or self._arm_bank_lat_max is not None:
                sh = self._arm_bank_sh                                       # (M,3)
                u = (o[:, None, :2] - sh[None, :, :2])                       # shoulder→object (horizontal)
                u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                if self._arm_bank_align_min is not None:
                    xh = bx[None, :, :2] / bx[None, :, :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    valid &= (xh * u).sum(-1) >= self._arm_bank_align_min
                if self._arm_bank_lat_max is not None:
                    w = bp[None, :, :2] - sh[None, :, :2]
                    lat = (w - (w * u).sum(-1, keepdim=True) * u).norm(dim=-1)
                    valid &= lat <= self._arm_bank_lat_max
            score = torch.rand_like(d)
            if self._arm_bank_far_high > 0.0:
                h0, h1 = self._arm_bank_hrange
                hz = (bp[:, 2] - self._arm_bank_th - h0) / max(h1 - h0, 1e-6)          # (M,) 0..1
                dn = (d - d_lo) / max(d_hi - d_lo, 1e-6)                               # (c,M) 0..1
                score = score + self._arm_bank_far_high * 0.5 * (dn.clamp(0, 1) + hz.clamp(0, 1)[None])
            score = score * valid
            k = score.argmax(dim=1)
            f = valid.any(dim=1)
            if self._arm_bank_nearest > 0.0:
                # No matching entry (the placement randomisation put the object outside the bank
                # range) → take the entry with the smallest constraint violation. The fallback
                # IK (projecting a random wrist pose) produces twisted, unusable start postures.
                viol = (d_lo - d).clamp_min(0) + (d - d_hi).clamp_min(0) + (perp - self._arm_bank_tol).clamp_min(0)
                vmin, kn = viol.min(dim=1)
                use = (~f) & (vmin <= self._arm_bank_nearest)
                k = torch.where(use, kn, k)
                f = f | use
            out_q[s0:s0 + 128] = bq[k]
            found[s0:s0 + 128] = f
        return out_q, found

    # ══════════════════════════════════════════════════════════════════════
    # Control tick: wrist target → IK → arm command
    # ══════════════════════════════════════════════════════════════════════
    def _arm_apply(self) -> None:
        if self._arm_K > 1:
            # sub-tick mode: the IK runs every sub-tick of _step_physics (_arm_subtick); only
            # record the interpolation segment here.
            mid = int(self.mocap_id)
            p = self._arm_mpos_t[:, mid]
            self.arm_track_err_torch = (self._arm_tgt_prev - self._arm_xpos_t[:, self._arm_wid]).norm(dim=-1)
            self._arm_sub_p0, self._arm_sub_q0 = self._arm_tgt_prev.clone(), self._arm_tgt_prev_q.clone()
            self._arm_sub_p1, self._arm_sub_q1 = p.clone(), self._arm_mquat_t[:, mid].clone()
            self._arm_tgt_prev = p.clone(); self._arm_tgt_prev_q = self._arm_sub_q1.clone()
            return
        from grit.util.arm_ik import quat_wxyz_to_mat           # noqa: PLC0415
        ik, mid = self._arm_ik, int(self.mocap_id)
        p = self._arm_mpos_t[:, mid]
        R = quat_wxyz_to_mat(self._arm_mquat_t[:, mid])
        self.arm_track_err_torch = (self._arm_tgt_prev - self._arm_xpos_t[:, self._arm_wid]).norm(dim=-1)
        pn, Rn = self._arm_to_nom(p, R)
        if self._arm_ik_mode == "partial_step":
            q = ik.solve_partial_step(pn, Rn, self._arm_q_cmd, self._arm_ps_home, **self._arm_ps_cfg)
            ep = (ik.fk(q)[0] - pn).norm(dim=-1)
        else:
            q, ep, _ = ik.solve(pn, Rn, self._arm_q_cmd, iters=self._arm_iters)
        q = torch.minimum(torch.maximum(q, self._arm_q_cmd - self._arm_dq_max), self._arm_q_cmd + self._arm_dq_max)
        q = torch.minimum(torch.maximum(q, ik.q_min), ik.q_max)
        self._arm_ctrl_t[:, self._arm_act_t] = self._arm_gc_offset(q)
        self._arm_q_cmd = q
        self._arm_tgt_prev = p.clone()
        self._arm_tgt_prev_q = self._arm_mquat_t[:, mid].clone()
        self.arm_ik_err_torch = ep

    def _arm_subtick(self, j: int) -> None:
        """Sub-tick j (0..K-1): interpolate the wrist target by (j+1)/K → IK → arm command
        (the gravity feedforward is recomputed from the current state)."""
        from grit.util.arm_ik import quat_wxyz_to_mat           # noqa: PLC0415
        K, ik = self._arm_K, self._arm_ik
        a = float(j + 1) / float(K)
        p = self._arm_sub_p0 + a * (self._arm_sub_p1 - self._arm_sub_p0)
        q0, q1 = self._arm_sub_q0, self._arm_sub_q1
        sgn = torch.where((q0 * q1).sum(-1, keepdim=True) < 0, -1.0, 1.0)
        qq = (1.0 - a) * q0 + a * sgn * q1
        qq = qq / qq.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        pn, Rn = self._arm_to_nom(p, quat_wxyz_to_mat(qq))
        if self._arm_ik_mode == "partial_step":
            q = ik.solve_partial_step(pn, Rn, self._arm_q_cmd, self._arm_ps_home, **self._arm_ps_cfg_sub)
        else:
            q, _, _ = ik.solve(pn, Rn, self._arm_q_cmd, iters=self._arm_iters)
        dqm = self._arm_dq_max / K
        q = torch.minimum(torch.maximum(q, self._arm_q_cmd - dqm), self._arm_q_cmd + dqm)
        q = torch.minimum(torch.maximum(q, ik.q_min), ik.q_max)
        self._arm_q_cmd = q
        self._arm_ctrl_t[:, self._arm_act_t] = self._arm_gc_offset(q)
        if j == K - 1:
            self.arm_ik_err_torch = (ik.fk(q)[0] - pn).norm(dim=-1)

    def _arm_gc_tau(self) -> torch.Tensor:
        """Arm joint torques that carry the hand tree (N, 7): τ_i = (a_i × (c − p_i)) · (0, 0, M·g)."""
        bm = wp.to_torch(self.m.body_mass)
        mb = (bm if bm.dim() == 2 else bm[None])[:, self._arm_gc_bodies]                  # (W|1, B)
        xi = wp.to_torch(self.d.xipos)[:, self._arm_gc_bodies]                             # (N, B, 3)
        M = mb.sum(-1, keepdim=True)                                                       # (W|1, 1)
        c = (xi * mb[..., None]).sum(1) / M.clamp_min(1e-9)                                # (N, 3)
        ax = wp.to_torch(self.d.xaxis)[:, self._arm_gc_jids]                               # (N, 7, 3)
        an = wp.to_torch(self.d.xanchor)[:, self._arm_gc_jids]
        lever = torch.cross(ax, c[:, None, :] - an, dim=-1)                                # ∂c/∂q_i
        return lever[..., 2] * (M * self._arm_gc_g)                                        # (N, 7)

    def _arm_gc_offset(self, q: torch.Tensor) -> torch.Tensor:
        if not self._arm_gc_ff:
            return q
        tau = self._arm_gc_tau()
        if self._arm_gc_scale is not None:
            tau = tau * self._arm_gc_scale[:, None]          # compensation-error DR (per world · episode)
        u = q + tau / self._arm_gc_kp
        return torch.minimum(torch.maximum(u, self._arm_gc_lo), self._arm_gc_hi)

    # ══════════════════════════════════════════════════════════════════════
    # Reset
    # ══════════════════════════════════════════════════════════════════════
    def _arm_reset(self, masked: bool) -> None:
        """Project the wrist pose drawn by the pose-init graph onto a pose the arm can realise
        and make the arm state consistent with it.

        Bank pick (or IK from home) → joint noise → FK, and the FK pose is written back as the
        **actual hand pose**, so hand and arm always agree (no weld blow-up) and the start
        posture is inside the arm's reach."""
        from grit.util.arm_ik import quat_wxyz_to_mat, mat_to_quat_wxyz   # noqa: PLC0415
        ik, mid, a0 = self._arm_ik, int(self.mocap_id), self._arm_wqa
        if masked:
            idx = self._pwr_done_index()
            if idx.numel() == 0:
                return
        else:
            idx = torch.arange(int(self.NWORLD), device=self.torch_device)
        found = None
        if self._arm_bank is not None and self._arm_bank[0].shape[0] > 0 and getattr(self, "has_object", 0):
            # (preferred) a bank posture that faces the object — always reachable
            q, found = self._arm_bank_pick(self._arm_to_nom(self._arm_xpos_t[idx, int(self.obj_body_id)], idx=idx))
        if found is None or not bool(found.all()):
            # (fallback) project the pose-init wrist pose with IK
            wq = self._arm_qpos_t[idx, a0:a0 + 7]
            q0 = self._arm_home_real.expand(idx.numel(), -1)
            _pn, _Rn = self._arm_to_nom(wq[:, 0:3], quat_wxyz_to_mat(wq[:, 3:7]), idx=idx)
            q_ik, _, _ = ik.solve(_pn, _Rn, q0, iters=self._arm_reset_iters)
            q = q_ik if found is None else torch.where(found[:, None], q, q_ik)
            self._arm_bank_miss = int((~found).sum()) if found is not None else int(idx.numel())
        self._wema_reset.index_fill_(0, idx, True)
        self._wrate_reset.index_fill_(0, idx, True)
        if self._arm_gc_dr > 0.0:
            # compensation-error DR: the real controller's hand-weight compensation is imperfect
            # (model error, held object) → τ scale 1 ± dr per episode
            if self._arm_gc_scale is None:
                self._arm_gc_scale = torch.ones(int(self.NWORLD), device=self.torch_device)
            self._arm_gc_scale[idx] = 1.0 + (2.0 * torch.rand(idx.numel(), device=self.torch_device) - 1.0) * self._arm_gc_dr
        if self._arm_reset_noise > 0.0:
            q = q + torch.randn_like(q) * self._arm_reset_noise
            q = torch.minimum(torch.maximum(q, ik.q_min), ik.q_max)
        p, R = ik.fk(q)
        p, R = self._arm_to_world(p, R, idx=idx)
        quat = mat_to_quat_wxyz(R)
        rows = idx[:, None]
        self._arm_qpos_t[rows, self._arm_qadr_t[None, :]] = q
        self._arm_qpos_t[idx, a0:a0 + 3] = p
        self._arm_qpos_t[idx, a0 + 3:a0 + 7] = quat
        self._arm_mpos_t[idx, mid] = p
        self._arm_mquat_t[idx, mid] = quat
        # (the gravity feedforward starts at the next _arm_apply — xanchor is stale right after a reset)
        self._arm_ctrl_t[rows, self._arm_act_t[None, :]] = q
        self._arm_q_cmd[idx] = q
        if self._arm_ps_home is not None:
            self._arm_ps_home[idx] = q                      # partial-step IK nullspace reference = posture at reset
        self._arm_tgt_prev[idx] = p
        self._arm_tgt_prev_q[idx] = quat

    # ══════════════════════════════════════════════════════════════════════
    # Recent action history obs (opt-in: Training.act_hist_obs_k = K)
    # ══════════════════════════════════════════════════════════════════════
    # When the command delay (ctrl_delay_*) exceeds the policy period, the command acting on
    # the actuators right now is 1~2 ticks old and the current obs alone is non-Markov → the
    # last K policy actions go into the obs (newest first, normalised policy action as is).
    # Zeroed at episode reset. A student whose applied action differs from its command (delay
    # DR) may set ``_act_hist_src`` to the action to record instead.
    def _act_hist_setup(self) -> None:
        try:
            k = int(self.sampled_env.overall_cfg.Training.get("act_hist_obs_k", 0) or 0)
        except Exception:
            k = 0
        self._ah_k = max(k, 0)
        self._act_hist_src = None
        if self._ah_k > 0:
            self._ah_buf = torch.zeros(int(self.NWORLD), self._ah_k, int(self.action_dim), device=self.torch_device)
            print(f"[obs] act_hist ON — K={self._ah_k} × action {self.action_dim} = {self.act_hist_obs_dim} dims")

    @property
    def act_hist_obs_dim(self) -> int:
        return int(getattr(self, "_ah_k", 0)) * int(self.action_dim)

    def _act_hist_push(self) -> None:
        src = self._act_hist_src if self._act_hist_src is not None else self.action_torch
        self._ah_buf = torch.roll(self._ah_buf, 1, dims=1)
        self._ah_buf[:, 0].copy_(src)

    # ══════════════════════════════════════════════════════════════════════
    # Wrist pose history obs (opt-in: Training.wrist_hist_obs_k = K)
    # ══════════════════════════════════════════════════════════════════════
    # Wrist pose of the last K ticks **relative to the current wrist frame**:
    # [Δp ×100 (cm) 3 | (rot6d(R_curᵀ R_past) − I) ×10 6] × K, newest (1 tick ago) first. The obs
    # normaliser passes these columns through, hence the scales that bring a few mm / degrees
    # per tick to O(0.1~1). Under a command delay of 1~3 ticks the policy sees its past motion,
    # which damps delay over-correction. Episode start: filled with the current pose (all 0).
    def _wrist_hist_setup(self) -> None:
        try:
            k = int(self.sampled_env.overall_cfg.Training.get("wrist_hist_obs_k", 0) or 0)
        except Exception:
            k = 0
        self._wh_k = max(k, 0)
        if self._wh_k > 0:
            N, dev = int(self.NWORLD), self.torch_device
            self._wh_p = torch.zeros(N, self._wh_k + 1, 3, device=dev)
            self._wh_R = torch.eye(3, device=dev).expand(N, self._wh_k + 1, 3, 3).clone()
            self._wh_fill = torch.ones(N, dtype=torch.bool, device=dev)
            print(f"[obs] wrist_hist ON — K={self._wh_k} × 9 = {self.wrist_hist_obs_dim} dims (Δp · rot6d relative to the current wrist frame)")

    @property
    def wrist_hist_obs_dim(self) -> int:
        return int(getattr(self, "_wh_k", 0)) * 9

    def _wrist_hist_obs(self) -> torch.Tensor:
        """Push the current wrist pose → (N, 9K) relative history."""
        wid = int(self.wrist_body_id)
        p = wp.to_torch(self.d.xpos)[:, wid]
        R = wp.to_torch(self.d.xmat)[:, wid].view(-1, 3, 3)
        f = self._wh_fill
        self._wh_p = torch.roll(self._wh_p, 1, dims=1); self._wh_R = torch.roll(self._wh_R, 1, dims=1)
        self._wh_p[:, 0] = p; self._wh_R[:, 0] = R
        # new-episode worlds: whole history := current pose (``where`` instead of boolean
        # indexing keeps the step free of GPU→host syncs)
        self._wh_p = torch.where(f[:, None, None], p[:, None].expand(-1, self._wh_k + 1, -1), self._wh_p)
        self._wh_R = torch.where(f[:, None, None, None], R[:, None].expand(-1, self._wh_k + 1, -1, -1), self._wh_R)
        f.zero_()
        Rt = R.transpose(1, 2)
        dp = (Rt[:, None] @ (self._wh_p[:, 1:] - p[:, None]).unsqueeze(-1)).squeeze(-1) * 100.0      # (N,K,3) cm
        Rr = Rt[:, None] @ self._wh_R[:, 1:]                                                        # (N,K,3,3)
        I = torch.eye(3, device=R.device)
        r6 = torch.cat([Rr[..., :, 0] - I[:, 0], Rr[..., :, 1] - I[:, 1]], dim=-1) * 10.0           # (N,K,6)
        return torch.cat([dp, r6], dim=-1).reshape(p.shape[0], -1)

    def _arm_obs_blocks_dim(self) -> int:
        """Total width of the opt-in arm obs blocks (arm state + action history + wrist history)."""
        return int(self.arm_obs_dim) + int(self.act_hist_obs_dim) + int(self.wrist_hist_obs_dim)

    def _arm_obs_blocks_reset(self, masked: bool) -> None:
        """Clear the history blocks of the reset worlds (all worlds when ``masked`` is False)."""
        if self._ah_k > 0:
            if masked:
                self._ah_buf.mul_((wp.to_torch(self.done_mask_wp) == 0).to(self._ah_buf.dtype)[:, None, None])
            else:
                self._ah_buf.zero_()
        if self._wh_k > 0:
            if masked:
                self._wh_fill |= (wp.to_torch(self.done_mask_wp) != 0)
            else:
                self._wh_fill.fill_(True)

    # ══════════════════════════════════════════════════════════════════════
    # Command delay (opt-in: Training.ctrl_delay_arm_s / ctrl_delay_hand_s; arm scenes only)
    # ══════════════════════════════════════════════════════════════════════
    # Reproduces the transport delay found by system identification (it cannot be expressed in
    # MJCF) with a command buffer at sim-substep resolution. Outside the physics ``d.ctrl`` is
    # always the **commanded** value (obs / reward / applier semantics unchanged); every substep
    # writes the command from ``delay`` ago per world · actuator and the commanded value is
    # restored afterwards. The delay is resampled per world every episode
    # (nominal ± ctrl_delay_dr_s, uniform).
    def _ctrl_delay_setup(self, tr) -> None:
        arm_s = float(tr.get("ctrl_delay_arm_s", 0.0) or 0.0)
        hand_s = float(tr.get("ctrl_delay_hand_s", 0.0) or 0.0)
        dr_s = float(tr.get("ctrl_delay_dr_s", 0.0) or 0.0)
        if arm_s <= 0.0 and hand_s <= 0.0:
            return
        dev, N, nu = self.torch_device, int(self.NWORLD), int(self.d.ctrl.shape[1])
        dt, S = float(self.sampled_env.mjm.opt.timestep), int(self.sim_nstep)
        self._cd_dt, self._cd_arm_s, self._cd_hand_s, self._cd_dr_s = dt, arm_s, hand_s, dr_s
        self._cd_nmax = int(np.ceil((max(arm_s, hand_s) + dr_s) / dt - 1e-9))
        H = int(np.ceil(self._cd_nmax / (S // int(self._arm_K)))) + 1   # sub-tick resolution (arm_ctrl_hz)
        self._cd_hist = torch.zeros(H, N, nu, device=dev)                 # [0] = newest command
        self._cd_is_arm = torch.zeros(nu, dtype=torch.bool, device=dev)
        self._cd_is_arm[self._arm_act_t] = True
        self._cd_n = torch.zeros(N, nu, dtype=torch.long, device=dev)     # delay in substeps
        self._ctrl_delay_sample(torch.arange(N, device=dev))
        self._cd_on = True
        print(f"[arm] ctrl delay ON — arm {arm_s * 1e3:.0f} ms / hand {hand_s * 1e3:.0f} ms ± {dr_s * 1e3:.0f} ms "
              f"(substep {dt * 1e3:.0f} ms, max {self._cd_nmax} substeps, history {H} ticks)")

    def _ctrl_delay_sample(self, idx: torch.Tensor) -> None:
        u = torch.rand(idx.numel(), 2, device=self.torch_device) * 2.0 - 1.0
        n_arm = torch.round((self._cd_arm_s + u[:, 0] * self._cd_dr_s) / self._cd_dt).clamp(0, self._cd_nmax).long()
        n_hand = torch.round((self._cd_hand_s + u[:, 1] * self._cd_dr_s) / self._cd_dt).clamp(0, self._cd_nmax).long()
        self._cd_n[idx] = torch.where(self._cd_is_arm[None, :], n_arm[:, None], n_hand[:, None])

    def _ctrl_delay_reset(self, masked: bool) -> None:
        if not self._cd_on:
            return
        if masked:
            idx = self._pwr_done_index()
            if idx.numel() == 0:
                return
        else:
            idx = torch.arange(int(self.NWORLD), device=self.torch_device)
        self._cd_hist[:, idx] = self._arm_ctrl_t[idx].unsqueeze(0)       # past commands := the reset command
        self._ctrl_delay_sample(idx)

    def _arm_step_physics(self, step_once, sub_hook) -> bool:
        """Physics stepping for the arm sub-tick loop / command delay. Returns False when
        neither is active (the caller then runs its plain substep loop)."""
        if self.arm_on and self._arm_K > 1:
            self._step_physics_subtick(step_once, sub_hook)
            return True
        if self._cd_on:
            self._step_physics_delayed(step_once, sub_hook)
            return True
        return False

    def _step_physics_subtick(self, step_once, sub_hook) -> None:
        """arm_ctrl_hz: split the policy tick into K sub-ticks — refresh IK / arm command, then
        S/K substeps. The command-delay FIFO has sub-tick resolution (lag = ⌈(n − s) / m⌉)."""
        ctrl, K = self._arm_ctrl_t, int(self._arm_K)
        m = int(self.sim_nstep) // K
        for j in range(K):
            self._arm_subtick(j)
            if self._cd_on:
                self._cd_hist = torch.roll(self._cd_hist, 1, 0)
                self._cd_hist[0].copy_(ctrl)
            for s in range(m):
                if self._cd_on:
                    lag = ((self._cd_n - s).clamp(min=0) + (m - 1)) // m
                    ctrl.copy_(self._cd_hist.gather(0, lag.unsqueeze(0)).squeeze(0))
                step_once()
                if sub_hook is not None:
                    sub_hook()
            if self._cd_on:
                ctrl.copy_(self._cd_hist[0])

    def _step_physics_delayed(self, step_once, sub_hook) -> None:
        ctrl, S = self._arm_ctrl_t, int(self.sim_nstep)
        self._cd_hist = torch.roll(self._cd_hist, 1, 0)
        self._cd_hist[0].copy_(ctrl)
        for s in range(S):
            lag = ((self._cd_n - s).clamp(min=0) + (S - 1)) // S          # (N, nu): how many ticks old
            ctrl.copy_(self._cd_hist.gather(0, lag.unsqueeze(0)).squeeze(0))
            step_once()
            if sub_hook is not None:
                sub_hook()
        ctrl.copy_(self._cd_hist[0])

    # ══════════════════════════════════════════════════════════════════════
    # Wrist action filter: rate penalty + EMA (opt-in)
    # ══════════════════════════════════════════════════════════════════════
    def _wrist_action_filter(self) -> None:
        """In place on the wrist Δ (first ``_wema_n`` columns) of ``self.action_torch``:
        record the action-rate penalty term, then apply the EMA."""
        if getattr(self, "_wrate_w", 0.0) > 0.0:
            # rate of the raw (pre-EMA) policy wrist action — the penalty is applied in
            # _arm_step_rewards. 0 on the first step after a reset.
            n = int(self._wema_n)
            raw = self.action_torch[:, :n]
            if self._wraw_prev is None:
                self._wraw_prev = raw.clone()
            rr = self._wrate_reset
            self._wrate = torch.where(rr, torch.zeros_like(rr, dtype=raw.dtype), ((raw - self._wraw_prev) ** 2).mean(-1))
            rr.zero_()
            self._wraw_prev.copy_(raw)
        if getattr(self, "_wema_a", 0.0) > 0.0:
            # Wrist action EMA (Training.wrist_action_ema): first-order low-pass so the tick-to-
            # tick direction jitter of the policy wrist Δ is not sent to the robot. The first
            # action of an episode initialises the filter. act_hist records the filtered value,
            # so a deployed decoder / obs builder must apply the same filter.
            n = int(self._wema_n)
            a = self.action_torch[:, :n]
            if self._wema is None:
                self._wema = a.clone()
            r = self._wema_reset
            self._wema = torch.where(r[:, None], a, self._wema_a * self._wema + (1.0 - self._wema_a) * a)
            r.zero_()
            self.action_torch[:, :n] = self._wema

    def _arm_step_rewards(self) -> None:
        """Reward terms owned by the arm block (called after the task reward/success kernels)."""
        if getattr(self, "_open_w", 0.0) > 0.0:
            self._pregrasp_open_reward()
        if getattr(self, "_wrate_w", 0.0) > 0.0 and self._wrate is not None:
            self.reward_torch -= self._wrate_w * self._wrate
            m = getattr(self, "metrics", None)
            if isinstance(m, dict):
                m["wrist_act_rate"] = self._wrate

    # ══════════════════════════════════════════════════════════════════════
    # Pre-grasp hand-opening reward (opt-in: Training.pregrasp_open_w > 0)
    # ══════════════════════════════════════════════════════════════════════
    # Open the hand just before the grasp, leave the fingers free in the air. During the
    # approach stage (ep_step < LIFT_STEP), with no object contact and the hand-centre ↔ object
    # surface distance in [near, far]:
    #   reward += w · clamp((θ0 − mean flexion) / θ0, 0, 1)
    # (flexion = mean of the flexion joints (ctrlrange lower bound ≥ 0) of fingers 2~5, rad)
    def _pregrasp_open_setup(self, tr) -> None:
        self._open_w = float(tr.get("pregrasp_open_w", 0.0) or 0.0)
        if self._open_w <= 0.0:
            return
        self._open_near, self._open_far = [float(x) for x in tr.get("pregrasp_open_dist", [0.03, 0.12])]
        self._open_th0 = float(tr.get("pregrasp_open_theta0", 0.35))
        a = self.applier
        cmin = torch.as_tensor(np.asarray(a._ctrl_min.numpy()), device=self.torch_device)
        qpa = torch.as_tensor(np.asarray(a._ctrl_qpa.numpy()), device=self.torch_device).long()
        flex = cmin > -0.01
        flex[:4] = False                                   # thumb excluded — its flexion direction differs
        self._open_qadr = qpa[flex]
        print(f"[reward] pre-grasp hand opening ON — w={self._open_w}, distance {self._open_near}~{self._open_far} m, "
              f"θ0={self._open_th0} rad, {int(flex.sum())} flexion joints")

    def _pregrasp_open_reward(self) -> None:
        d = getattr(self, "best_dist_hc_torch", None)
        if d is None:
            return
        q = wp.to_torch(self.d.qpos)[:, self._open_qadr].mean(-1)
        opn = ((self._open_th0 - q) / self._open_th0).clamp(0.0, 1.0)
        gate = (self.ep_step_torch < int(self.LIFT_STEP)) & (d >= self._open_near) & (d <= self._open_far)
        c = getattr(self, "raw_contact_ratio_torch", None)
        if c is not None:
            gate = gate & (c <= 0.0)
        r = self._open_w * opn * gate.float()
        self.reward_torch += r
        m = getattr(self, "metrics", None)
        if isinstance(m, dict):
            m["pregrasp_open_r"] = r

    # ══════════════════════════════════════════════════════════════════════
    # Object push while held (opt-in: Training.obj_perturb_prob > 0)
    # ══════════════════════════════════════════════════════════════════════
    # In worlds whose object is lifted by at least obj_perturb_min_lift, each tick starts with
    # probability p a force of magnitude U[lo,hi]·m·g (random direction) for obj_perturb_ticks,
    # plus the torque of applying it U[lever] away from the object centre. Hardens the hold
    # against disturbances. Only the object row of d.xfrc_applied is written.
    def _obj_perturb_setup(self, tr) -> None:
        self._pt_prob = float(tr.get("obj_perturb_prob", 0.0) or 0.0)
        if self._pt_prob <= 0.0:
            return
        N, dev = int(self.NWORLD), self.torch_device
        self._pt_ticks = int(tr.get("obj_perturb_ticks", 2))
        self._pt_mg = [float(x) for x in tr.get("obj_perturb_mg", [0.5, 2.5])]
        self._pt_lever = [float(x) for x in tr.get("obj_perturb_lever", [0.03, 0.10])]
        self._pt_lift = float(tr.get("obj_perturb_min_lift", 0.03))
        self._pt_left = torch.zeros(N, dtype=torch.long, device=dev)
        self._pt_w = torch.zeros(N, 6, device=dev)
        print(f"[perturb] object push ON — p={self._pt_prob}/tick, {self._pt_ticks} ticks, |F|=U{self._pt_mg}·m·g, "
              f"lever U{self._pt_lever} m, once the object is {self._pt_lift} m up")

    def _obj_perturb_apply(self) -> None:
        dev, oid = self.torch_device, int(self.obj_body_id)
        xp = wp.to_torch(self.d.xpos)
        try:
            z0 = wp.to_torch(self.cond.get("obj_p_init"))[:, 2]
        except Exception:
            z0 = xp[:, oid, 2] * 0.0
        lifted = (xp[:, oid, 2] - z0) > self._pt_lift
        N = lifted.shape[0]
        start = lifted & (self._pt_left <= 0) & (torch.rand(N, device=dev) < self._pt_prob)
        # sample for every world and select with ``where`` — no GPU→host sync per step
        bm = wp.to_torch(self.m.body_mass)
        mass = bm[:, oid] if bm.dim() == 2 else bm[oid].expand(N)
        d = torch.nn.functional.normalize(torch.randn(N, 3, device=dev), dim=-1)
        mag = (self._pt_mg[0] + (self._pt_mg[1] - self._pt_mg[0]) * torch.rand(N, device=dev)) * mass * 9.81
        F = d * mag[:, None]
        r = torch.nn.functional.normalize(torch.randn(N, 3, device=dev), dim=-1) \
            * (self._pt_lever[0] + (self._pt_lever[1] - self._pt_lever[0]) * torch.rand(N, 1, device=dev))
        self._pt_w = torch.where(start[:, None], torch.cat([F, torch.cross(r, F, dim=-1)], dim=-1), self._pt_w)
        self._pt_left = torch.where(start, torch.full_like(self._pt_left, self._pt_ticks), self._pt_left)
        act = (self._pt_left > 0) & lifted
        xf = wp.to_torch(self.d.xfrc_applied)
        xf[:, oid] = torch.where(act[:, None], self._pt_w, torch.zeros_like(self._pt_w))
        self._pt_left = (self._pt_left - 1).clamp_min(0)
        self._pt_left = torch.where(lifted, self._pt_left, torch.zeros_like(self._pt_left))
