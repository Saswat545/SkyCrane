"""Evaluation on explicit, repeatable delivery scenarios."""
import numpy as np
from skycrane.env import SkyCraneEnv

def evaluate(scenarios, policy, max_steps=1000):
    if not scenarios:
        raise ValueError('at least one scenario is required')
    episodes = []
    for scenario in scenarios:
        env = SkyCraneEnv(max_steps=max_steps, platform_speed=scenario['speed'], wind=scenario['wind'])
        try:
            observation, _ = env.reset(seed=scenario['seed'])
            max_swing = 0.0
            for step in range(max_steps):
                observation, _, terminated, truncated, info = env.step(policy(observation))
                max_swing = max(max_swing, float(np.linalg.norm(env.data.qpos[7:9])))
                if terminated or truncated:
                    break
            episodes.append({'seed': scenario['seed'], 'speed': scenario['speed'], 'wind': scenario['wind'],
                             'success': bool(info['success']), 'released': bool(info['released']),
                             'impact_speed': info['impact_speed'], 'max_swing_radians': max_swing,
                             'steps': step + 1})
        finally:
            env.close()
    successes = sum(int(x['success']) for x in episodes)
    return {'attempts': len(episodes), 'successes': successes,
            'success_rate': successes / len(episodes), 'episodes': episodes}
