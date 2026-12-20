import unittest
from skycrane.delivery import DeliveryJudge

class DeliveryJudgeTest(unittest.TestCase):
    def test_requires_release_and_stable_contact(self):
        judge = DeliveryJudge(settle_seconds=1.0, max_impact=0.4)
        for _ in range(20):
            judge.update(contact=True, released=False, relative_speed=0.1, dt=0.1)
        self.assertFalse(judge.success)
        for _ in range(11):
            judge.update(contact=True, released=True, relative_speed=0.1, dt=0.1)
        self.assertTrue(judge.success)

    def test_loss_of_contact_resets_settling_timer(self):
        judge = DeliveryJudge(settle_seconds=1.0, max_impact=0.4)
        judge.update(contact=True, released=True, relative_speed=0.1, dt=0.5)
        judge.update(contact=False, released=True, relative_speed=0.1, dt=0.1)

        for _ in range(4):
            judge.update(contact=True, released=True, relative_speed=0.1, dt=0.125)
        self.assertFalse(judge.success)
        for _ in range(4):
            judge.update(contact=True, released=True, relative_speed=0.1, dt=0.125)
        self.assertTrue(judge.success)

    def test_gentle_landing_after_release_requires_uninterrupted_settling(self):
        judge = DeliveryJudge(settle_seconds=1.0, max_impact=0.4)
        judge.update(contact=True, released=False, relative_speed=0.1, dt=0.5)
        for _ in range(2):
            judge.update(contact=True, released=True, relative_speed=0.1, dt=0.25)
        self.assertFalse(judge.success)

        judge.update(contact=False, released=True, relative_speed=0.1, dt=0.1)
        for _ in range(3):
            judge.update(contact=True, released=True, relative_speed=0.1, dt=0.25)
        self.assertFalse(judge.success)
        judge.update(contact=True, released=True, relative_speed=0.1, dt=0.25)
        self.assertTrue(judge.success)

    def test_nonpositive_dt_raises_value_error(self):
        judge = DeliveryJudge()
        for dt in (0, -0.1):
            with self.subTest(dt=dt), self.assertRaises(ValueError):
                judge.update(contact=True, released=True, relative_speed=0.1, dt=dt)

    def test_negative_speed_raises_value_error(self):
        judge = DeliveryJudge()
        with self.assertRaises(ValueError):
            judge.update(contact=True, released=True, relative_speed=-0.1, dt=0.1)

    def test_hard_first_impact_cannot_later_become_success(self):
        judge = DeliveryJudge(settle_seconds=1.0, max_impact=0.4)
        judge.update(contact=True, released=True, relative_speed=0.9, dt=0.1)
        for _ in range(12):
            judge.update(contact=True, released=True, relative_speed=0.1, dt=0.1)
        self.assertFalse(judge.success)

if __name__ == '__main__': unittest.main()
