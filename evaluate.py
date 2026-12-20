"""Compare baseline and trained policy using the same held-out scenarios."""
import argparse
import json
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from skycrane.evaluation import evaluate

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', help='PPO model zip; baseline always evaluated')
    parser.add_argument('--output', default='runs/evaluation.json')
    parser.add_argument('--suite', choices=('standard', 'stress'), default='standard',
                        help='Stress suite includes conditions beyond the training range')
    args = parser.parse_args()
    # Fixed test scenarios are outside the seeds used for training.
    if args.suite == 'stress':
        speeds, winds, seeds = (-0.1, 0.05, 0.25), (-0.5, 0.5), (201, 202)
    else:
        speeds, winds, seeds = (0.0, 0.1, 0.2), (-0.3, 0.0, 0.3), (101, 102, 103)
    scenarios = [{'speed': speed, 'wind': wind, 'seed': seed}
                 for speed in speeds for wind in winds for seed in seeds]
    results = {'baseline': evaluate(scenarios, lambda obs: np.zeros(3, dtype=np.float32))}
    if args.model:
        model = PPO.load(args.model, device='cpu')
        results['trained'] = evaluate(scenarios, lambda obs: model.predict(obs, deterministic=True)[0])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(results, indent=2), encoding='utf-8')
    for name, result in results.items():
        print(f"{name}: {result['successes']}/{result['attempts']} successful ({result['success_rate']:.1%})")
        impacts = [episode['impact_speed'] for episode in result['episodes'] if episode['impact_speed'] is not None]
        if impacts:
            print(f"  mean impact: {np.mean(impacts):.3f} m/s; mean maximum swing: {np.degrees(np.mean([e['max_swing_radians'] for e in result['episodes']])):.2f} degrees")
    print(f'Full per-attempt results: {args.output}')

if __name__ == '__main__':
    main()
