"""MuJoCo environment for suspended-payload delivery experiments."""
from pathlib import Path
from math import cos, sin
import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
from skycrane.delivery import DeliveryJudge
from skycrane.rewards import delivery_reward
from skycrane.waves import deck_motion

class SkyCraneEnv(gym.Env):
    def __init__(self, max_steps=1000, platform_speed=0.0, wind=0.0, *, swell=0.0, model=None):
        self.model = (model if model is not None else
                      mujoco.MjModel.from_xml_path(str(Path(__file__).with_name('scene.xml'))))
        self.data = mujoco.MjData(self.model)
        self.action_space = spaces.Box(-1, 1, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(25,), dtype=np.float32)
        self.max_steps, self.platform_speed, self.wind = max_steps, float(platform_speed), float(wind)
        self.swell = float(swell)
        self.drone = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'drone')
        self.payload = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'payload')
        self.deck = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'deck')
        load_joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'load_free')
        self.load_dof = self.model.jnt_dofadr[load_joint]
        self.link = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, 'payload_link')
        self.released = False
        self.steps = 0
        self.judge = DeliveryJudge()
        self.pre_release_contact = 0.0
        self.impact_speed = None
        self.deck_vertical_speed = self.deck_pitch_rate = 0.0

    def _obs(self):
        return np.concatenate((self.data.qpos[:3], self.data.qvel[:3], self.data.qpos[3:7],
            self.data.qpos[7:9], self.data.qvel[6:8], self.data.geom_xpos[self.payload],
            self.data.mocap_pos[0][:2], self.data.qvel[self.load_dof:self.load_dof+3],
            [self.platform_speed, self.wind, float(self.released)])).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        offset = self.np_random.uniform(-.3, .3, 2)
        self.data.qpos[:2] = offset
        load_joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'load_free')
        self.data.qpos[self.model.jnt_qposadr[load_joint]:self.model.jnt_qposadr[load_joint]+2] = offset
        self.data.mocap_pos[0] = (0, 0, .25)
        if self.swell:
            self._set_deck_pose(0, 0)
        self.released, self.steps = False, 0
        self.judge = DeliveryJudge()
        self.pre_release_contact = 0.0
        self.impact_speed = None
        mujoco.mj_forward(self.model, self.data)
        return self._obs(), {'success': False}

    def release_payload(self):
        self.data.eq_active[self.link] = False
        self.released = True

    def _set_deck_pose(self, x, time):
        height, self.deck_vertical_speed, pitch, self.deck_pitch_rate = deck_motion(
            x, time, self.platform_speed, self.swell)
        self.data.mocap_pos[0] = (x, 0, height)
        self.data.mocap_quat[0] = (cos(pitch / 2), 0, sin(pitch / 2), 0)

    def _update_delivery(self):
        contact = any({c.geom1, c.geom2} == {self.payload, self.deck} for c in self.data.contact[:self.data.ncon])
        relative_speed = 0.0
        if contact:
            velocity = self.data.qvel[self.load_dof:self.load_dof+3]
            dx, _, dz = self.data.geom_xpos[self.payload] - self.data.mocap_pos[0]
            deck_velocity = (self.platform_speed + self.deck_pitch_rate * dz, 0,
                             self.deck_vertical_speed - self.deck_pitch_rate * dx)
            relative_speed = float(np.linalg.norm(velocity - deck_velocity))
        if contact and not self.judge.was_contact and self.impact_speed is None:
            self.impact_speed = relative_speed
        dt = self.model.opt.timestep
        self.pre_release_contact = self.pre_release_contact + dt if contact and relative_speed <= self.judge.max_impact else 0.0
        if not self.released and self.pre_release_contact >= dt and not self.judge.hard_impact:
            self.release_payload()
        self.judge.update(contact=contact, released=self.released, relative_speed=relative_speed, dt=dt)

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (3,) or not np.isfinite(action).all():
            raise ValueError('action must be a finite 3-vector')
        action = np.clip(action, -1, 1)
        target = np.array([self.data.mocap_pos[0, 0], self.data.mocap_pos[0, 1], max(1.43, 2.5 - 0.18 * self.data.time)])
        force = 3 * (target - self.data.qpos[:3]) - 2 * self.data.qvel[:3] + action * 2
        force[2] += 1.22 * 9.81
        force[0] += self.wind
        self.data.xfrc_applied[self.drone, :3] = force
        # shortcut: hold attitude level; replace with motor torques for full flight dynamics.
        self.data.xfrc_applied[self.drone, 3:] = -5 * self.data.qpos[4:7] - self.data.qvel[3:6]
        previous_impact = self.impact_speed
        previous_hard_impact = self.judge.hard_impact
        for _ in range(4):
            dt = self.model.opt.timestep
            x = self.data.mocap_pos[0, 0] + self.platform_speed * dt
            if self.swell:
                self._set_deck_pose(x, self.data.time + dt)
            else:
                self.data.mocap_pos[0, 0] = x
            mujoco.mj_step(self.model, self.data)
            self._update_delivery()
        self.steps += 1
        distance = np.linalg.norm(self.data.geom_xpos[self.payload] - np.array([*self.data.mocap_pos[0,:2], .44]))
        terminated = bool(self.judge.success or self.data.qpos[2] < .25 or not np.isfinite(self.data.qpos).all())
        truncated = self.steps >= self.max_steps
        reward = delivery_reward(
            distance, np.linalg.norm(self.data.qpos[7:9]), np.linalg.norm(action),
            impact_speed=self.impact_speed if previous_impact is None else None,
            success=self.judge.success,
            hard_impact=self.judge.hard_impact and not previous_hard_impact,
            failed=not self.judge.success and (terminated or truncated),
        )
        info = {'distance': float(distance), 'success': self.judge.success,
                'released': self.released, 'impact_speed': self.impact_speed}
        return self._obs(), reward, terminated, truncated, info
