"""System identification of joint actuation from recorded trajectories (``mujoco.sysid``).

    config.py      robot description for identification (``config/sysid/<robot>.yaml``)
    model.py       lightweight identification model of one joint group, built from any MJCF
    data.py        recorded episodes → ``mujoco.sysid`` model sequences
    fit.py         parameters, bounds, optimisation, identifiability diagnostics
    asset.py       write identified values back into an MJCF
    excitation.py  sine excitation programs + frequency-response fit
    recorder.py    multi-stream episode recorder (npz + json)
    replay.py      trajectory replay controller (approach / settle / replay, rate limit, leash)

Needs MuJoCo 4.x with the ``sysid`` extra (``pip install "mujoco[sysid]"``). See docs/SYSID.md.
"""
