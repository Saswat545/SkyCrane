"""Evaluate the selected checkpoint on frozen scenarios outside validation."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from stable_baselines3 import PPO
import torch

from skycrane.evaluation import evaluate


def suite(seeds, speeds, winds):
    return [{'seed': seed, 'speed': speed, 'wind': wind}
            for seed in seeds for speed in speeds for wind in winds]


def summarize(result):
    episodes = result['episodes']
    impacts = [episode['impact_speed'] for episode in episodes if episode['impact_speed'] is not None]
    return {
        **result,
        'contacts': len(impacts),
        'mean_impact_m_s': mean(impacts) if impacts else None,
        'mean_max_swing_degrees': math.degrees(mean(e['max_swing_radians'] for e in episodes)),
        'mean_success_seconds': (
            mean(e['steps'] * .02 for e in episodes if e['success']) if result['successes'] else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir', type=Path, default=Path('runs/showcase'))
    parser.add_argument('--final', type=Path, required=True)
    parser.add_argument('--intermediate', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    selected = PPO.load(args.checkpoint_dir / 'best.zip', device='cpu')
    final = PPO.load(args.final, device='cpu')
    previous = PPO.load('models/delivery_trial.zip', device='cpu')
    report = {
        'selected_step': int((args.checkpoint_dir / 'best_step.txt').read_text(encoding='utf-8')),
        'total_steps': final.num_timesteps,
    }
    suites = {
        'standard': suite((511, 512, 513, 514), (.0, .1, .2), (-.3, .0, .3)),
        'stress': suite((624, 625, 626, 627), (-.1, .05, .25), (-.5, .5)),
    }
    policies = {
        'baseline': lambda _: np.zeros(3, dtype=np.float32),
        'previous': lambda obs: previous.predict(obs, deterministic=True)[0],
        'selected': lambda obs: selected.predict(obs, deterministic=True)[0],
        'final': lambda obs: final.predict(obs, deterministic=True)[0],
    }
    if args.intermediate:
        intermediate = PPO.load(args.intermediate, device='cpu')
        report['intermediate_step'] = intermediate.num_timesteps
        policies['intermediate'] = lambda obs: intermediate.predict(obs, deterministic=True)[0]
    for name, scenarios in suites.items():
        report[name] = {}
        for controller, policy in policies.items():
            result = summarize(evaluate(scenarios, policy))
            report[name][controller] = result
            print(f"{name} {controller}: {result['successes']}/{result['attempts']}, "
                  f"impact {result['mean_impact_m_s']}, swing {result['mean_max_swing_degrees']:.2f}°",
                  flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
