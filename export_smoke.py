"""Export and check the prototype smoke policy. Not a delivery policy."""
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
        return self.policy(observations, deterministic=True)[0]

env = SkyCraneEnv()
obs, _ = env.reset(seed=12)
policy = PPO.load('models/smoke_ppo', device='cpu').policy
actor = Actor(policy).eval()
sample = torch.as_tensor(obs[None, :], dtype=torch.float32)
torch.onnx.export(actor, sample, 'models/smoke_actor.onnx', input_names=['observation'], output_names=['action'], opset_version=17, dynamo=False)
with torch.no_grad():
    expected = actor(sample).numpy()
actual = ort.InferenceSession('models/smoke_actor.onnx', providers=['CPUExecutionProvider']).run(None, {'observation': sample.numpy()})[0]
np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
print('ONNX smoke policy matches PyTorch on one observation; browser parity remains untested.')
