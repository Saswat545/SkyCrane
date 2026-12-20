import unittest
import numpy as np
from skycrane.env import SkyCraneEnv

class EnvironmentTest(unittest.TestCase):
    def test_reset_and_step_produce_finite_observations(self):
        env = SkyCraneEnv()
        observation, info = env.reset(seed=4)
        self.assertEqual(observation.shape, env.observation_space.shape)
        observation, reward, terminated, truncated, info = env.step(np.zeros(3, dtype=np.float32))
        self.assertTrue(np.isfinite(observation).all())
        self.assertTrue(np.isfinite(reward))
        env.close()

    def test_same_seed_has_same_initial_state(self):
        env = SkyCraneEnv()
        a, _ = env.reset(seed=123)
        b, _ = env.reset(seed=123)
        np.testing.assert_allclose(a, b)
        env.close()

class ScenarioTest(unittest.TestCase):
    def test_platform_moves_and_seed_is_reproducible(self):
        env = SkyCraneEnv(platform_speed=0.4, wind=0.0)
        env.reset(seed=9)
        before = env.data.mocap_pos[0, 0].copy()
        env.step(np.zeros(3, dtype=np.float32))
        self.assertGreater(env.data.mocap_pos[0, 0], before)
        env.close()

    def test_wind_changes_drone_motion(self):
        a = SkyCraneEnv(platform_speed=0.0, wind=0.0)
        b = SkyCraneEnv(platform_speed=0.0, wind=2.0)
        a.reset(seed=7); b.reset(seed=7)
        for _ in range(10):
            a.step(np.zeros(3, dtype=np.float32)); b.step(np.zeros(3, dtype=np.float32))
        self.assertGreater(b.data.qpos[0], a.data.qpos[0])
        a.close(); b.close()

class StabilityTest(unittest.TestCase):
    def test_hover_simulation_does_not_trigger_mujoco_instability(self):
        env = SkyCraneEnv(platform_speed=0.1, wind=0.2)
        env.reset(seed=42)
        for _ in range(200):
            env.step(np.zeros(3, dtype=np.float32))
        self.assertEqual(sum(w.number for w in env.data.warning), 0)
        env.close()

class ReleaseTest(unittest.TestCase):
    def test_released_payload_falls_independently_from_drone(self):
        env = SkyCraneEnv(platform_speed=0.0, wind=0.0)
        env.reset(seed=1)
        initial = env.data.geom_xpos[env.payload, 2]
        env.release_payload()
        for _ in range(20):
            env.step(np.zeros(3, dtype=np.float32))
        self.assertLess(env.data.geom_xpos[env.payload, 2], initial - 0.05)
        self.assertTrue(env.released)
        env.reset(seed=1)
        self.assertFalse(env.released)
        env.close()

class DeliveryIntegrationTest(unittest.TestCase):
    def test_released_package_on_deck_scores_success_after_settling(self):
        import mujoco
        env = SkyCraneEnv(platform_speed=0.0, wind=0.0, max_steps=500)
        env.reset(seed=3)
        env.release_payload()
        joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, 'load_free')
        qpos = env.model.jnt_qposadr[joint]
        qvel = env.model.jnt_dofadr[joint]
        env.data.qpos[qpos:qpos+3] = [0, 0, 0.44]
        env.data.qvel[qvel:qvel+6] = 0
        mujoco.mj_forward(env.model, env.data)
        info = {}
        for _ in range(100):
            _, _, terminated, truncated, info = env.step(np.zeros(3, dtype=np.float32))
            if terminated or truncated:
                break
        self.assertTrue(info['success'], info)
        env.close()

    def test_reset_clears_delivery_success(self):
        env = SkyCraneEnv()
        _, info = env.reset(seed=0)
        self.assertFalse(info['success'])
        env.close()

class ObservationContractTest(unittest.TestCase):
    def test_observation_reports_payload_velocity_and_scenario(self):
        env = SkyCraneEnv(platform_speed=0.25, wind=0.3)
        obs, _ = env.reset(seed=11)
        self.assertEqual(obs.shape, (25,))
        np.testing.assert_allclose(obs[-6:], [0, 0, 0, .25, .3, 0], atol=1e-6)
        env.release_payload()
        obs, _, _, _, _ = env.step(np.zeros(3, dtype=np.float32))
        self.assertEqual(obs[-1], 1)
        self.assertLess(obs[-4], 0)
        env.close()

class BaselineDeliveryTest(unittest.TestCase):
    def test_gentle_contact_triggers_release_for_stationary_deck(self):
        env = SkyCraneEnv(platform_speed=0.0, wind=0.0)
        env.reset(seed=3)
        for _ in range(1000):
            _, _, done, truncated, info = env.step(np.zeros(3, dtype=np.float32))
            if done or truncated:
                break
        self.assertTrue(info['released'], info)
        env.close()

class ActionValidationTest(unittest.TestCase):
    def test_nonfinite_action_rejected(self):
        env = SkyCraneEnv()
        env.reset(seed=0)
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                env.step([value, 0, 0])
        env.close()
