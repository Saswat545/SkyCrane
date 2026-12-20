import time
import numpy as np
from skycrane.env import SkyCraneEnv

env = SkyCraneEnv(platform_speed=0.1, wind=0.2, max_steps=1000)
env.reset(seed=42)
start = time.perf_counter()
for _ in range(10000):
    _, _, terminated, truncated, _ = env.step(np.zeros(3, dtype=np.float32))
    if terminated or truncated:
        env.reset()
elapsed = time.perf_counter() - start
print(f"10000 environment steps in {elapsed:.2f}s ({10000/elapsed:.0f} steps/s); physics only, no RL training")
