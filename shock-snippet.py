import numpy as np
from env import StressEnv, SHOCKS
e = StressEnv()
e.reset(seed=1, shock=SHOCKS["severe"])
for _ in range(10):
    info, done = e.step()
    print(info["n_alive"], info["new_defaults"])
    if done: break