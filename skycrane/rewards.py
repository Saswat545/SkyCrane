"""Reward gentle, stable deliveries while discouraging unnecessary corrections."""

def delivery_reward(distance, swing, correction, *, impact_speed=None,
                    success=False, hard_impact=False, failed=False):
    # Per-step costs are scaled to the 20 ms control interval. Impact is
    # charged once, at first contact, rather than on every settling step.
    reward = -0.02 * (distance + 2.0 * swing + 0.1 * correction)
    if impact_speed is not None:
        reward -= 5.0 * impact_speed
    if hard_impact:
        reward -= 3.0
    if success:
        reward += 5.0
    if failed:
        reward -= 10.0
    return float(reward)
