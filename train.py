"""Train resumable PPO residual control with randomized simulated conditions."""
import argparse
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from skycrane.env import SkyCraneEnv
from skycrane.evaluation import evaluate

class TrainingEnv(SkyCraneEnv):
    def reset(self, *, seed=None, options=None):
        observation, info = super().reset(seed=seed, options=options)
        self.platform_speed = float(self.np_random.uniform(0.0, 0.2))
        self.wind = float(self.np_random.uniform(-0.4, 0.4))
        return self._obs(), info


class ValidationCheckpoint(BaseCallback):
    """Rank checkpoints on separate validation scenarios, starting with the initial policy."""

    def __init__(self, directory):
        super().__init__()
        self.directory = directory
        self.best = None
        self.scenarios = [
            {'seed': seed, 'speed': speed, 'wind': wind}
            for seed in (401, 402, 403)
            for speed, wind in ((.02, -.35), (.12, .0), (.18, .35))
        ]

    def _on_training_start(self):
        self.validate()

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        if self.n_calls and self.n_calls % 20480 == 0:
            self.validate()

    def _on_training_end(self):
        self.validate()

    def validate(self):
        result = evaluate(self.scenarios, lambda obs: self.model.predict(obs, deterministic=True)[0])
        episodes = result['episodes']
        # Missing contact cannot reduce the impact cost.
        impact = np.mean([e['impact_speed'] if e['impact_speed'] is not None else .4 for e in episodes])
        swing = np.mean([e['max_swing_radians'] for e in episodes])
        steps = np.mean([e['steps'] for e in episodes])
        score = (result['successes'], -(impact + swing + .0001 * steps))
        print(f"Validation at {self.num_timesteps}: {score[0]}/{len(episodes)}, "
              f"impact {impact:.3f} m/s, swing {np.degrees(swing):.2f} deg, {steps:.0f} steps", flush=True)
        if self.best is None or score > self.best:
            self.best = score
            self.model.save(self.directory / 'best')
            (self.directory / 'best_step.txt').write_text(str(self.num_timesteps), encoding='utf-8')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=100000)
    parser.add_argument('--checkpoint-dir', default='runs/checkpoints')
    parser.add_argument('--save', default='models/delivery_ppo')
    parser.add_argument('--resume', help='Existing PPO zip checkpoint to resume')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--small-residuals', action='store_true',
                        help='Start a new policy at the baseline with small exploration noise')
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error('--steps must be positive')
    if args.small_residuals and args.resume:
        parser.error('--small-residuals initializes a new policy and cannot be used with --resume')
    torch.set_num_threads(1)
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    env = TrainingEnv(max_steps=1000)
    if args.resume:
        model = PPO.load(args.resume, env=env, device='cpu')
    elif args.small_residuals:
        model = PPO('MlpPolicy', env, n_steps=1024, batch_size=128, n_epochs=4,
                    gamma=.997, learning_rate=1e-4, target_kl=.015,
                    policy_kwargs={'log_std_init': -2.5},
                    seed=args.seed, device='cpu', verbose=0)
        with torch.no_grad():
            model.policy.action_net.weight.zero_()
            model.policy.action_net.bias.zero_()
    else:
        model = PPO('MlpPolicy', env, n_steps=512, batch_size=64, n_epochs=3,
                    seed=args.seed, device='cpu', verbose=1)
    callback = CheckpointCallback(save_freq=10000, save_path=args.checkpoint_dir, name_prefix='skycrane')
    if args.small_residuals:
        callback = [callback, ValidationCheckpoint(Path(args.checkpoint_dir))]
    try:
        model.learn(total_timesteps=args.steps, callback=callback, reset_num_timesteps=not bool(args.resume))
        model.save(args.save)
        print(f'Model saved: {args.save}.zip')
    finally:
        env.close()

if __name__ == '__main__':
    main()
