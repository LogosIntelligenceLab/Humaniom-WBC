"""Train whole-body control using grouped PPO."""

from scripts._train_common import train
from src.tasks import PPO_TASKS
from src.tasks.wbc.rl.env.vec_env import VecEnvWrapper


def main():
  train(PPO_TASKS, VecEnvWrapper)


if __name__ == "__main__":
  main()
