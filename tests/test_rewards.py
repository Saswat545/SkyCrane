import unittest

from skycrane.rewards import delivery_reward


class RewardTests(unittest.TestCase):
    def test_gentler_impact_receives_higher_reward(self):
        gentle = delivery_reward(0.1, 0.0, 0.0, impact_speed=0.05)
        hard = delivery_reward(0.1, 0.0, 0.0, impact_speed=0.4)
        self.assertGreater(gentle, hard)

    def test_swing_and_excess_correction_are_penalized(self):
        calm = delivery_reward(0.2, 0.0, 0.0)
        self.assertGreater(calm, delivery_reward(0.2, 0.3, 0.0))
        self.assertGreater(calm, delivery_reward(0.2, 0.0, 1.0))

    def test_success_and_hard_contact_have_distinct_outcomes(self):
        self.assertGreater(delivery_reward(0.1, 0, 0, success=True),
                           delivery_reward(0.1, 0, 0))
        self.assertLess(delivery_reward(0.1, 0, 0, hard_impact=True),
                        delivery_reward(0.1, 0, 0))
        self.assertLess(delivery_reward(0.1, 0, 0, failed=True),
                        delivery_reward(0.1, 0, 0))
