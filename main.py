import numpy as np
import config

def main():
  rng=np.random.default_rng(config.SEED)
  print(f"{config.NUM_OF_BANKS} banks,seed {config.SEED}, first draw:{rng.random():.4f}")

if __name__=="__main__":
  main()