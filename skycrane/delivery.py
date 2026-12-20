"""Delivery outcome logic for the SkyCrane simulation."""

class DeliveryJudge:
    def __init__(self, settle_seconds=1.0, max_impact=0.4):
        self.settle_seconds = settle_seconds
        self.max_impact = max_impact
        self.contact_time = 0.0
        self.was_contact = False
        self.hard_impact = False
        self.success = False

    def update(self, *, contact, released, relative_speed, dt):
        if dt <= 0 or relative_speed < 0:
            raise ValueError("dt must be positive and speed cannot be negative")
        if contact and not self.was_contact and relative_speed > self.max_impact:
            self.hard_impact = True
        self.was_contact = contact
        self.contact_time = self.contact_time + dt if contact and released else 0.0
        self.success = self.contact_time >= self.settle_seconds and not self.hard_impact
        return self.success
