import json
import subprocess
import unittest
import mujoco
import numpy as np
import onnxruntime as ort
from skycrane.env import SkyCraneEnv

class BrowserParityTest(unittest.TestCase):
    def test_zero_action_rollout_matches_python_through_delivery(self):
        result = subprocess.run(['node', 'tests/browser_rollout.mjs'], capture_output=True, text=True, check=True)
        actual = json.loads(result.stdout)
        env = SkyCraneEnv(platform_speed=0.1, wind=0.2)
        env.reset(seed=1)
        env.data.qpos[:2] = 0
        env.data.qpos[9:11] = 0
        mujoco.mj_forward(env.model, env.data)
        for _ in range(1000):
            observation, _, terminated, truncated, info = env.step(np.zeros(3, dtype=np.float32))
            if terminated or truncated:
                break
        self.assertEqual(actual['result']['success'], info['success'])
        self.assertEqual(actual['result']['released'], info['released'])
        self.assertAlmostEqual(actual['time'], env.data.time, places=6)
        np.testing.assert_allclose(actual['observation'], observation, atol=1e-5, rtol=1e-5)
        env.close()

    def test_exported_policy_on_light_and_higher_swell(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession('web/public/policy.onnx', sess_options=options,
                                       providers=['CPUExecutionProvider'])
        for swell, success in ((.02, True), (.04, False)):
            with self.subTest(swell=swell):
                case = ['node', 'tests/coastal_policy.mjs', str(swell), 'success' if success else 'fail']
                result = subprocess.run(case, capture_output=True, text=True, check=True)
                browser = json.loads(result.stdout)
                env = SkyCraneEnv(platform_speed=.1, wind=.2, swell=swell)
                try:
                    env.reset(seed=1)
                    env.data.qpos[:2] = 0
                    env.data.qpos[9:11] = 0
                    mujoco.mj_forward(env.model, env.data)
                    observation = env._obs()
                    for _ in range(env.max_steps):
                        action, = session.run(None, {'observation': observation[None, :]})
                        observation, _, terminated, truncated, info = env.step(action[0])
                        if terminated or truncated:
                            break
                    self.assertEqual(info['success'], success)
                    self.assertEqual(browser['result']['hardImpact'], env.judge.hard_impact)
                    self.assertAlmostEqual(browser['result']['impactSpeed'], info['impact_speed'], places=5)
                    self.assertAlmostEqual(browser['time'], env.data.time, places=6)
                finally:
                    env.close()
