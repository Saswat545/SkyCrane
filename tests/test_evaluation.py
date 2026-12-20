import math
import unittest
import numpy as np
from skycrane.evaluation import evaluate

class EvaluationTest(unittest.TestCase):
    def test_result_counts_failures_and_is_reproducible(self):
        scenarios = [{'speed': 0.0, 'wind': 0.0, 'seed': 3}, {'speed': 0.1, 'wind': 0.2, 'seed': 7}]
        policy = lambda obs: np.zeros(3, dtype=np.float32)
        a = evaluate(scenarios, policy, max_steps=2)
        b = evaluate(scenarios, policy, max_steps=2)
        self.assertEqual(a, b)
        self.assertEqual(a['attempts'], 2)
        self.assertEqual(len(a['episodes']), 2)
        self.assertEqual(a['successes'], 0)
        self.assertEqual(a['success_rate'], 0.0)
        for scenario, episode in zip(scenarios, a['episodes']):
            with self.subTest(seed=scenario['seed']):
                self.assertEqual(episode['seed'], scenario['seed'])
                self.assertEqual(episode['speed'], scenario['speed'])
                self.assertEqual(episode['wind'], scenario['wind'])

    def test_episode_metrics_are_valid_and_nonnegative(self):
        result = evaluate(
            [{'speed': 0.0, 'wind': 0.0, 'seed': 3}],
            lambda obs: np.zeros(3, dtype=np.float32),
            max_steps=600,
        )
        episode = result['episodes'][0]
        self.assertTrue(math.isfinite(episode['max_swing_radians']))
        self.assertGreaterEqual(episode['max_swing_radians'], 0.0)
        self.assertIsNotNone(episode['impact_speed'])
        self.assertTrue(math.isfinite(episode['impact_speed']))
        self.assertGreaterEqual(episode['impact_speed'], 0.0)

    def test_policy_error_is_propagated(self):
        def failing_policy(observation):
            raise RuntimeError('policy failed')

        with self.assertRaisesRegex(RuntimeError, 'policy failed'):
            evaluate(
                [{'speed': 0.0, 'wind': 0.0, 'seed': 3}],
                failing_policy,
                max_steps=1,
            )

    def test_empty_scenarios_are_rejected(self):
        with self.assertRaises(ValueError):
            evaluate([], lambda obs: np.zeros(3))
