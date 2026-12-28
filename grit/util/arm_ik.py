"""Batched (torch, GPU) serial-arm IK — arm-in-loop wrist control.

Damped least squares with a nullspace pull toward a home posture, batched over NWORLD:

    Δq = Jᵀ (J Jᵀ + λ² I₆)⁻¹ e  +  (I − J⁺J) · k · (q_home − q)
    ‖Δq‖ > step_max → scaled down (direction kept),  q ← clip(q + Δq, range)

e = [p_des − p(q) ; log(R_des R(q)ᵀ)] (world frame). Converged worlds skip the step (the
convergence test runs before the step, so a stationary tick gets no nullspace pull either).

The chain geometry (body offsets / joint axes / ranges) is read from the compiled ``MjModel``,
so it always matches the XML. The base (parent of the first joint body) is assumed fixed in
the world. EE = a frame rigidly attached to the last joint body (``ee_rel_pos/quat`` = the
hand mounting relpose), so the IK target is the hand base pose itself.
"""
from __future__ import annotations

from typing import Sequence

import mujoco
import numpy as np
import torch


def _solve_nosync(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Same LU solve as ``torch.linalg.solve`` without the singularity check (reading ``info``
    back to the host is a **GPU sync**).

    The IK calls this dozens of times per control step; with the check, python blocks on every
    call until the GPU queue drains. The damping λ keeps the system non-singular; if it ever
    is, inf/nan flows through instead of an exception and the world gets a non-finite reset."""
    return torch.linalg.solve_ex(A, B, check_errors=False)[0]


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, dtype=np.float64))
    return R.reshape(3, 3)


def _axis_angle_to_mat(axis: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
    """axis (J,3) unit, ang (N,J) → (N,J,3,3) Rodrigues."""
    K = torch.zeros(axis.shape[0], 3, 3, dtype=ang.dtype, device=ang.device)
    K[:, 0, 1], K[:, 0, 2] = -axis[:, 2], axis[:, 1]
    K[:, 1, 0], K[:, 1, 2] = axis[:, 2], -axis[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -axis[:, 1], axis[:, 0]
    s = torch.sin(ang)[..., None, None]
    c = torch.cos(ang)[..., None, None]
    eye = torch.eye(3, dtype=ang.dtype, device=ang.device)
    return eye + s * K + (1.0 - c) * (K @ K)


def rotmat_log(R: torch.Tensor) -> torch.Tensor:
    """SO(3) log map, (N,3,3) → rotation vector (N,3). Near π the axis is recovered from the diagonal."""
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    cos = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0)
    ang = torch.acos(cos)
    v = torch.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], dim=-1)
    sin = torch.sin(ang)
    small = ang < 1e-6
    near_pi = (torch.pi - ang) < 1e-3
    scale = torch.where(small, torch.full_like(ang, 0.5), ang / (2.0 * sin.clamp_min(1e-12)))
    out = v * scale[:, None]
    # The near-π branch is always computed and selected with ``where`` — an
    # ``if near_pi.any()`` would cost a GPU→host sync per call.
    d = torch.stack([R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]], dim=-1)
    ax = torch.sqrt(((d + 1.0) * 0.5).clamp_min(0.0))
    sgn = torch.where(v >= 0, torch.ones_like(v), -torch.ones_like(v))
    return torch.where(near_pi[:, None], ax * sgn * ang[:, None], out)


class BatchedArmIK:
    def __init__(self, mjm: mujoco.MjModel, joint_names: Sequence[str],
                 ee_rel_pos=(0.0, 0.0, 0.0), ee_rel_quat=(1.0, 0.0, 0.0, 0.0),
                 home_qpos=None, device="cuda:0", dtype=torch.float32,
                 damping: float = 0.05, nullspace_gain: float = 0.05, step_max: float = 0.3,
                 pos_tol: float = 1e-4, rot_tol: float = 1e-3,
                 limit_probe: float = 0.0):
        """limit_probe > 0 (rad): two-pass joint-limit handling — a joint that would cross its
        limit after moving ``limit_probe`` along the DLS step is dropped from that step's
        Jacobian and the step is re-solved, so the remaining DoF (the 7-DoF redundancy, e.g. the
        elbow) take over the task. The nullspace pull also acts on the remaining joints only.
        0 = solve once and clip to the limits. ``home`` may be a (J,) or a per-world (N,J) tensor."""
        self.n = len(joint_names)
        jids = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, n) for n in joint_names]
        assert all(j >= 0 for j in jids), f"arm joint missing: {joint_names}"
        bids = [int(mjm.jnt_bodyid[j]) for j in jids]
        for k in range(1, self.n):
            assert int(mjm.body_parentid[bids[k]]) == bids[k - 1], "arm joints must form a serial chain"
        # base (parent of the first joint body) world pose from qpos0 kinematics; assumed fixed.
        d = mujoco.MjData(mjm)
        mujoco.mj_kinematics(mjm, d)
        b0 = int(mjm.body_parentid[bids[0]])
        kw = dict(dtype=dtype, device=device)
        self.base_p = torch.tensor(d.xpos[b0].copy(), **kw)
        self.base_R = torch.tensor(d.xmat[b0].reshape(3, 3).copy(), **kw)
        self.off_p = torch.tensor(np.stack([mjm.body_pos[b] for b in bids]), **kw)                 # (J,3)
        self.off_R = torch.tensor(np.stack([_quat_to_mat(mjm.body_quat[b]) for b in bids]), **kw)  # (J,3,3)
        self.axis = torch.tensor(np.stack([mjm.jnt_axis[j] for j in jids]), **kw)                  # (J,3) body-local
        self.jpos = torch.tensor(np.stack([mjm.jnt_pos[j] for j in jids]), **kw)                   # (J,3) body-local
        self.q_min = torch.tensor(mjm.jnt_range[jids, 0].copy(), **kw)
        self.q_max = torch.tensor(mjm.jnt_range[jids, 1].copy(), **kw)
        self.ee_p = torch.tensor(np.asarray(ee_rel_pos, dtype=np.float64), **kw)
        self.ee_R = torch.tensor(_quat_to_mat(np.asarray(ee_rel_quat, dtype=np.float64)), **kw)
        self.home = (torch.tensor(np.asarray(home_qpos, dtype=np.float64), **kw) if home_qpos is not None
                     else 0.5 * (self.q_min + self.q_max))
        self.lam2 = float(damping) ** 2
        self.kns = float(nullspace_gain)
        self.step_max = float(step_max)
        self.limit_probe = float(limit_probe)
        self.pos_tol, self.rot_tol = float(pos_tol), float(rot_tol)
        self.joint_ids = jids
        self.qpos_adr = [int(mjm.jnt_qposadr[j]) for j in jids]
        self.dof_adr = [int(mjm.jnt_dofadr[j]) for j in jids]
        self._eye6 = torch.eye(6, **kw)
        self._eye_n = torch.eye(self.n, **kw)

    # ── FK + geometric Jacobian ─────────────────────────────────────────────
    def fk(self, q: torch.Tensor, with_jac: bool = False):
        """q (N,J) → EE world pos (N,3), R (N,3,3) [, J (N,6,J) world-frame geometric]."""
        N = q.shape[0]
        Rq = _axis_angle_to_mat(self.axis, q)                       # (N,J,3,3)
        R = self.base_R.expand(N, 3, 3)
        p = self.base_p.expand(N, 3)
        ax_w, org_w = [], []
        for k in range(self.n):
            p = p + (R @ self.off_p[k])                             # body origin
            R = R @ self.off_R[k]                                   # body frame (before joint)
            if with_jac:
                ax_w.append(R @ self.axis[k])
                org_w.append(p + R @ self.jpos[k])
            # joint rotation about anchor jpos:  x_w = p + R (Rq (x − jpos) + jpos)
            p = p + (R @ (self.jpos[k] - (Rq[:, k] @ self.jpos[k])).unsqueeze(-1)).squeeze(-1)
            R = R @ Rq[:, k]
        p_ee = p + (R @ self.ee_p)
        R_ee = R @ self.ee_R
        if not with_jac:
            return p_ee, R_ee
        A = torch.stack(ax_w, dim=-1)                               # (N,3,J)
        O = torch.stack(org_w, dim=-1)                              # (N,3,J)
        self.last_joint_origins = O                                 # (N,3,J) world — used by the reset-bank filters
        Jp = torch.cross(A, p_ee.unsqueeze(-1) - O, dim=1)
        return p_ee, R_ee, torch.cat([Jp, A], dim=1)                # (N,6,J)

    def pose_error(self, q, p_des, R_des):
        p, R = self.fk(q)
        return (p_des - p).norm(dim=-1), rotmat_log(R_des @ R.transpose(1, 2)).norm(dim=-1)

    # ── Partial-step IK (mirrors a real-robot streaming IK controller) ─────────
    @torch.no_grad()
    def solve_partial_step(self, p_des: torch.Tensor, R_des: torch.Tensor, q0: torch.Tensor, q_home: torch.Tensor,
                       iters: int = 6, n_solve: int = 2, aw: float = 0.1, step: float = float(np.deg2rad(6.0)),
                       trim: float = float(np.deg2rad(5.0)), probe: float = float(np.deg2rad(3.0)),
                       k_null: float = 0.5, lam: float = 1e-6):
        """Batched port of the streaming IK that runs on the real robot (7-joint arm, one EE).

        · target = three points at distance ``aw`` along the EE x/y/z axes (9 rows, weight 1)
        · dq = DLS(λ, normalised by max|J|) × step — only a fraction of the Gauss-Newton step
          per iteration (default 6° ≈ 0.105)
        · joint limits: a joint that would cross its limit after ``probe`` along the step is
          dropped for that iteration (two-pass)
        · nullspace: k_null·(q_home − q) projected with the same damped metric, × step
        · max|dq| ≤ trim per iteration, clipped to the limits; each solve keeps the lowest-error
          q; repeated ``n_solve`` times
        → the target is not met immediately but followed a bit every tick (a built-in low-pass),
          with a strong pull toward the current posture."""
        q = q0.clone()
        N, n = q.shape[0], self.n
        eye = self._eye_n
        tgt = torch.cat([p_des + aw * R_des[:, :, k] for k in range(3)], dim=-1)        # (N,9)

        def jac_pts(qq):
            p, R, J = self.fk(qq, with_jac=True)
            Jp, A = J[:, :3], J[:, 3:]
            rows, f = [], []
            for k in range(3):
                r = aw * R[:, :, k]                                                      # (N,3)
                rows.append(Jp + torch.cross(A, r.unsqueeze(-1).expand_as(A), dim=1))    # (N,3,J)
                f.append(p + r)
            return torch.cat(rows, dim=1), torch.cat(f, dim=-1)                          # (N,9,J), (N,9)

        def dls(Jm, e):
            s = Jm.abs().amax(dim=(1, 2)).clamp_min(1e-12)                               # (N,)
            Js, es = Jm / s[:, None, None], e / s[:, None]
            H = Js.transpose(1, 2) @ Js + eye * (lam / (s * s)).clamp_min(1e-12)[:, None, None]
            return _solve_nosync(H, (Js.transpose(1, 2) @ es.unsqueeze(-1))).squeeze(-1), Js, H

        for _ in range(int(n_solve)):
            best_q = q.clone(); best_e = None
            for it in range(int(iters) + 1):
                J, f = jac_pts(q)
                e = tgt - f
                en = e.norm(dim=-1)
                if best_e is None:
                    best_e = en.clone()
                else:
                    better = en < best_e
                    best_e = torch.where(better, en, best_e)
                    best_q = torch.where(better[:, None], q, best_q)
                if it == int(iters):
                    break
                dq, _, _ = dls(J, e)
                dq = dq * step
                nxt = q + probe * torch.sign(dq)
                bad = ((nxt > self.q_max) & (dq > 0)) | ((nxt < self.q_min) & (dq < 0))
                valid = (~bad).to(J.dtype)                                               # (N,J)
                Jm = J * valid[:, None, :]
                dq2, Js, H = dls(Jm, e)
                dq = torch.where(bad.any(dim=1, keepdim=True), dq2 * step * valid, dq)
                if k_null > 0.0:
                    dqn = k_null * (q_home - q) * valid
                    cn = Jm.norm(dim=1)                                                  # (N,J)
                    dqn = dqn * (cn > torch.clamp(1e-6 * cn.amax(dim=1, keepdim=True), min=1e-12)).to(J.dtype)
                    proj = dqn - _solve_nosync(H, (Js.transpose(1, 2) @ (Js @ dqn.unsqueeze(-1)))).squeeze(-1)
                    dq = dq + proj * valid * step
                mx = dq.abs().amax(dim=1, keepdim=True)
                dq = dq * torch.clamp(trim / mx.clamp_min(1e-12), max=1.0)
                q = torch.minimum(torch.maximum(q + dq, self.q_min), self.q_max)
            q = best_q
        return q

    # ── IK ─────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def solve(self, p_des: torch.Tensor, R_des: torch.Tensor, q0: torch.Tensor, iters: int = 8, sync: bool = True,
              nullspace: bool = True):
        """warm-start ``q0`` (N,J) → q (N,J), pos_err (N,), rot_err (N,) (last measured errors).
        ``sync=False``: fixed ``iters`` iterations without the host-side early-exit / limit-probe
        checks (same rule, zero GPU→host syncs).
        ``nullspace=False``: skip the home-pull nullspace term (batched pinv = SVD, slow)."""
        q = q0.clone()
        ep_n = er_n = None
        for _ in range(int(iters)):
            p, R, J = self.fk(q, with_jac=True)
            ep = p_des - p
            er = rotmat_log(R_des @ R.transpose(1, 2))
            ep_n, er_n = ep.norm(dim=-1), er.norm(dim=-1)
            active = (ep_n >= self.pos_tol) | (er_n >= self.rot_tol)
            if sync and not bool(active.any()):
                break
            e = torch.cat([ep, er], dim=-1).unsqueeze(-1)           # (N,6,1)
            Jt = J.transpose(1, 2)
            JJt = J @ Jt
            dq = (Jt @ _solve_nosync(JJt + self.lam2 * self._eye6, e)).squeeze(-1)
            mask = None
            if self.limit_probe > 0.0:
                # two-pass: drop joints that would cross a limit after ``probe`` along the step, re-solve
                qp = q + self.limit_probe * torch.sign(dq)
                viol = ((qp > self.q_max) & (dq > 0)) | ((qp < self.q_min) & (dq < 0))
                if (not sync) or bool(viol.any()):
                    mask = (~viol).to(J.dtype)                     # (N,J) 1 = used
                    Jm = J * mask[:, None, :]
                    Jmt = Jm.transpose(1, 2)
                    dq = (Jmt @ _solve_nosync(Jm @ Jmt + self.lam2 * self._eye6, e)).squeeze(-1)
                    J = Jm
            if nullspace and self.kns > 0.0:
                # true pseudo-inverse projection (a damped inverse leaks into the task space)
                Jpinv = torch.linalg.pinv(J)
                Nproj = self._eye_n - Jpinv @ J
                dqn = self.kns * (self.home - q)
                if mask is not None:
                    dqn = dqn * mask
                    Nproj = Nproj * mask[:, :, None] * mask[:, None, :]
                dq = dq + (Nproj @ dqn.unsqueeze(-1)).squeeze(-1)
            n = dq.norm(dim=-1, keepdim=True)
            dq = dq * torch.clamp(self.step_max / n.clamp_min(1e-9), max=1.0)
            dq = torch.where(active[:, None], dq, torch.zeros_like(dq))
            q = torch.minimum(torch.maximum(q + dq, self.q_min), self.q_max)
        return q, ep_n, er_n


# ── torch pose helpers (wxyz) ───────────────────────────────────────────────
def quat_wxyz_to_mat(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=-1).reshape(*q.shape[:-1], 3, 3)


def mat_to_quat_wxyz(R: torch.Tensor) -> torch.Tensor:
    """(N,3,3) → (N,4) wxyz, w ≥ 0. 4-branch (Shepperd), numerically stable everywhere."""
    m00, m11, m22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    cand = torch.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22,
                        1 - m00 + m11 - m22, 1 - m00 - m11 + m22], dim=-1)
    k = cand.argmax(dim=-1)
    s = 2.0 * torch.sqrt(cand.gather(1, k[:, None]).squeeze(1).clamp_min(1e-12))
    q0 = torch.stack([0.25 * s, (R[:, 2, 1] - R[:, 1, 2]) / s, (R[:, 0, 2] - R[:, 2, 0]) / s, (R[:, 1, 0] - R[:, 0, 1]) / s], -1)
    q1 = torch.stack([(R[:, 2, 1] - R[:, 1, 2]) / s, 0.25 * s, (R[:, 0, 1] + R[:, 1, 0]) / s, (R[:, 0, 2] + R[:, 2, 0]) / s], -1)
    q2 = torch.stack([(R[:, 0, 2] - R[:, 2, 0]) / s, (R[:, 0, 1] + R[:, 1, 0]) / s, 0.25 * s, (R[:, 1, 2] + R[:, 2, 1]) / s], -1)
    q3 = torch.stack([(R[:, 1, 0] - R[:, 0, 1]) / s, (R[:, 0, 2] + R[:, 2, 0]) / s, (R[:, 1, 2] + R[:, 2, 1]) / s, 0.25 * s], -1)
    q = torch.stack([q0, q1, q2, q3], dim=1).gather(1, k[:, None, None].expand(-1, 1, 4)).squeeze(1)
    q = torch.where(q[:, :1] < 0, -q, q)
    return q / q.norm(dim=-1, keepdim=True)
