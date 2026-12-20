"""Export a delivery PPO policy and verify inference on a saved observation."""
import argparse
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch
from stable_baselines3 import PPO
from skycrane.env import SkyCraneEnv

class Actor(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy
    def forward(self, observations):
        return self.policy(observations, deterministic=True)[0].clamp(-1.0, 1.0)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', default='web/public/policy.onnx')
    args = parser.parse_args()
    env = SkyCraneEnv()
    obs, _ = env.reset(seed=12)
    actor = Actor(PPO.load(args.model, device='cpu').policy).eval()
    sample = torch.as_tensor(obs[None, :], dtype=torch.float32)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(actor, sample, args.output, input_names=['observation'],
                      output_names=['action'], opset_version=17, dynamo=False)
    with torch.no_grad():
        expected = actor(sample).numpy()
    actual = ort.InferenceSession(args.output, providers=['CPUExecutionProvider']).run(
        None, {'observation': sample.numpy()})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    env.close()
    print('ONNX parity check passed on one observation:', args.output)

if __name__ == '__main__':
    main()
