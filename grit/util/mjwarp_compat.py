"""MuJoCo Warp version compatibility.

MuJoCo Warp 4.x dropped the world-frame rotation *matrices* from ``Data``
(``xmat`` / ``geom_xmat`` / ``site_xmat``) and keeps quaternions instead
(``xquat`` / ``geom_xquat`` / ``site_xquat``). The task kernels of this repository
read the matrices, so on 4.x they are re-created as plain warp arrays attached to
the ``Data`` object and refreshed after every ``step`` / ``forward``:

    d = mjwarp.make_data(...); attach_rotmats(d)
    step(m, d) / forward(m, d)        # instead of mjwarp.step / mjwarp.forward

On versions that still have the fields (<= 3.17) every function here is a plain
pass-through. The refresh is three small kernels, and because ``step`` / ``forward``
are also what gets recorded inside ``wp.ScopedCapture`` blocks, captured graphs
stay consistent.
"""
from __future__ import annotations

import mujoco_warp as mjwarp
import warp as wp

_PAIRS = (("xmat", "xquat"), ("geom_xmat", "geom_xquat"), ("site_xmat", "site_xquat"))


@wp.kernel
def _quat_to_mat_kernel(quat: wp.array2d(dtype=wp.quat),      # type: ignore  (nworld, n) — MuJoCo order (w, x, y, z)
                        mat:  wp.array2d(dtype=wp.mat33)):    # type: ignore
    w, i = wp.tid()
    q = quat[w, i]
    # MuJoCo Warp stores (w, x, y, z) in the wp.quat slots; warp's own convention is (x, y, z, w)
    mat[w, i] = wp.quat_to_matrix(wp.quat(q[1], q[2], q[3], q[0]))


def attach_rotmats(d) -> bool:
    """Give ``d`` the rotation-matrix arrays it lacks. Returns True when a shim was attached."""
    todo = [(mn, qn) for mn, qn in _PAIRS if not hasattr(d, mn) and hasattr(d, qn)]
    for mn, qn in todo:
        q = getattr(d, qn)
        setattr(d, mn, wp.zeros(q.shape, dtype=wp.mat33, device=q.device))
    d._grit_rotmat_shim = tuple(todo)
    if todo:
        sync_rotmats(d)
    return bool(todo)


def sync_rotmats(d) -> None:
    """Refresh the shim matrices from the current quaternions (no-op without a shim)."""
    for mn, qn in getattr(d, "_grit_rotmat_shim", ()):
        q = getattr(d, qn)
        if q.shape[1] > 0:
            wp.launch(_quat_to_mat_kernel, dim=q.shape, inputs=[q], outputs=[getattr(d, mn)], device=q.device)


def step(m, d) -> None:
    mjwarp.step(m, d)
    sync_rotmats(d)


def forward(m, d) -> None:
    mjwarp.forward(m, d)
    sync_rotmats(d)
