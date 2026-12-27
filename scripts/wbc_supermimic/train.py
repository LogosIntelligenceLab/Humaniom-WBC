"""Train a world model and optimize the policy on imagined trajectories."""

from scripts._train_common import train
from src.tasks import SUPERMIMIC_TASKS
from src.tasks.wbc_supermimic.rl.env.vec_env import VecEnvWrapper


def main():
  train(SUPERMIMIC_TASKS, VecEnvWrapper)


if __name__ == "__main__":
  main()
