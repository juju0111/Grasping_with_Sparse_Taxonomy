"""Template for the robot class ``scripts/sysid_collect.py --robot`` expects.

Copy this file, keep the three methods and put your robot's communication in them. As shipped it
is a stand-in that needs no hardware: a MuJoCo model of the config's group that runs in real
time, so the command line can be tried as is::

    python scripts/sysid_collect.py -c allegro --group index --out output/sysid_episodes/allegro_example \\
        --robot scripts/sysid_robot_example.py:ExampleRobot --robot-arg config=allegro --robot-arg group=index \\
        --joints rh_ffj1 --periods 1.0 --duration 6 --approach-min-s 1 --approach-vmax 1.0 --yes
"""
import os
import sys
import time

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grit.sysid.config import load_config  # noqa: E402
from grit.sysid.model import build_spec  # noqa: E402


class ExampleRobot:
    def __init__(self, joints, config='allegro', group='index', realtime=True):
        """joints: joint names of the group, in the order read() and send() must use.
        On hardware: open the connection here and wait for the first state message."""
        spec, info = build_spec(load_config(config), group)
        assert list(joints) == list(info['joints'])
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.qadr = [self.m.jnt_qposadr[self.m.joint(j).id] for j in joints]
        self.d.qpos[self.qadr] = np.clip(0.5, self.m.jnt_range[[self.m.joint(j).id for j in joints], 0] + 0.1,
                                         self.m.jnt_range[[self.m.joint(j).id for j in joints], 1] - 0.1)
        self.d.ctrl[:] = self.d.qpos[self.qadr]
        mujoco.mj_forward(self.m, self.d)
        self.realtime = realtime

    def read(self):
        """→ (t, q): time stamp [s] of the latest measurement and the joint positions.
        Use the encoder's own time stamp if the robot provides one; a repeated time stamp is
        recorded as "no new measurement"."""
        return float(self.d.time), self.d.qpos[self.qadr].copy()

    def send(self, q_cmd):
        """Send position commands for the joints (same order as read())."""
        self.d.ctrl[:] = q_cmd

    def wait(self, dt):
        """Let dt seconds pass. On hardware: time.sleep(dt) (or wait for the next state message)."""
        t0 = time.perf_counter()
        for _ in range(int(round(dt / self.m.opt.timestep))):
            mujoco.mj_step(self.m, self.d)
        if self.realtime:
            time.sleep(max(0.0, dt - (time.perf_counter() - t0)))

    def close(self):
        """Optional: called once after the last episode."""
