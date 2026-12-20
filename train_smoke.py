"""Run a short PPO smoke test, not delivery training."""
import argparse
from pathlib import Path
from stable_baselines3 import PPO
from skycrane.env import SkyCraneEnv

parser = argparse.ArgumentParser()
parser.add_argument('--steps', type=int, default=4096)
parser.add_argument('--output', default='models/smoke_ppo')
args = parser.parse_args()
if args.steps < 1:
    parser.error('--steps must be positive')
Path(args.output).parent.mkdir(parents=True, exist_ok=True)
env = SkyCraneEnv(platform_speed=0.1, wind=0.2, max_steps=300)
model = PPO('MlpPolicy', env, n_steps=256, batch_size=64, n_epochs=3, device='cpu', seed=42, verbose=1)
model.learn(total_timesteps=args.steps)
model.save(args.output)
env.close()
print('Smoke policy saved; this policy is not a trained delivery controller.')
