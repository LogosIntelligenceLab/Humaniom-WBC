"""Export a WBC checkpoint and compare ONNX Runtime against its native actor."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from tensordict import TensorDict

from src.tasks.wbc.rl.export import export_actor, load_checkpoint_actor


@torch.inference_mode()
def export_and_verify(checkpoint: Path, output_dir: Path, *, ema: bool = False):
  # A rolling checkpoint can be replaced during export. Verify the same weights.
  policy, infos = load_checkpoint_actor(checkpoint, ema=ema)
  config = export_actor(policy, infos, output_dir)
  options = ort.SessionOptions()
  options.intra_op_num_threads = options.inter_op_num_threads = 1
  session = ort.InferenceSession(
    str(output_dir / "policy.onnx"),
    sess_options=options,
    providers=["CPUExecutionProvider"],
  )
  shapes = {arg.name: arg.shape for arg in session.get_inputs()}
  expected = {k: list(infos["obs_shapes"][k]) for k in policy.obs_groups}
  if shapes != expected or list(shapes) != list(expected):
    raise ValueError(f"Native and ONNX inputs differ: {expected}, {shapes}")
  rng = np.random.default_rng(0)
  errors = []
  for i in range(32):
    arrays = {k: rng.normal(size=v).astype(np.float32) for k, v in shapes.items()}
    if i == 0:
      for array in arrays.values():
        array.fill(0)
    obs = TensorDict({k: torch.from_numpy(v)[None] for k, v in arrays.items()}, [1])
    action = policy(obs)[0].numpy()
    result = session.run(["action"], arrays)[0]
    if not np.isfinite(result).all():
      raise ValueError("Non-finite ONNX output")
    np.testing.assert_allclose(action, result, atol=1e-5, rtol=1e-4, equal_nan=False)
    errors.append(float(np.max(np.abs(action - result))))
  return config, dict(
    ema=ema, inputs=shapes, trials=len(errors), max_abs_delta=max(errors)
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--ema", action="store_true", help="Use the trained EMA actor")
  args = parser.parse_args()
  torch.set_num_threads(1)
  config, result = export_and_verify(args.checkpoint, args.output_dir, ema=args.ema)
  (args.output_dir / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
  print(f"{config}  {result}")


if __name__ == "__main__":
  main()
