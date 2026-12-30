"""Evaluate G1 on MotionDecode or a humanoid policy on matching custom clips."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import onnxruntime as ort
import torch

from .datasets import DEFAULT_ROOT, MOTIONDECODE, benchmark_roots, clips, load_reference
from .sim import Rollout


def summarize(rows):
  return {
    "motions": len(rows),
    "completed": sum(r["completed"] for r in rows),
    **{k: mean(r[k] for r in rows) for k in rows[0] if k.endswith(("_cm", "_mm"))},
  }


def motiondecode_summary(groups):
  """Aggregate the four complete MotionDecode splits independently of clip counts."""
  sizes = {name: split.count for name, split in MOTIONDECODE.items()}
  splits = {Path(k).name: v for k, v in groups.items() if Path(k).name in sizes}
  if {k: v["motions"] for k, v in splits.items()} != sizes:
    return None
  return {
    "motions": sum(sizes.values()),
    "completed": sum(v["completed"] for v in splits.values()),
    "body_mm": mean(v["body_mm"] for v in splits.values()),
    "wrist_mm": mean(splits[k]["wrist_mm"] for k in ("locomotion", "manipulation")),
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  model = parser.add_mutually_exclusive_group(required=True)
  model.add_argument("--policy", type=Path, help="Path to policy.yaml")
  model.add_argument(
    "--checkpoint", type=Path, help="Evaluate a PyTorch checkpoint on GPU"
  )
  parser.add_argument(
    "--ema", action="store_true", help="Use the EMA actor with --checkpoint"
  )
  parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
  parser.add_argument(
    "--batch-size",
    type=int,
    default=96,
    help="Parallel GPU worlds (default: %(default)s)",
  )
  parser.add_argument("--output-dir", type=Path, required=True)
  source = parser.add_mutually_exclusive_group()
  source.add_argument(
    "--datasets-root",
    type=Path,
    default=DEFAULT_ROOT,
    help="MotionDecode directory (default: %(default)s)",
  )
  source.add_argument(
    "--motions", type=Path, nargs="+", help="Evaluate custom NPZ files or directories"
  )
  parser.add_argument("--limit", type=int, help="Maximum clips per directory")
  parser.add_argument("--delay-ms", type=int, default=0)
  parser.add_argument("--save-trajectories", action="store_true")
  args = parser.parse_args()
  if args.limit is not None and args.limit < 1:
    parser.error("--limit must be positive")
  if args.batch_size < 1:
    parser.error("--batch-size must be positive")
  if args.ema and not args.checkpoint:
    parser.error("--ema requires --checkpoint")
  if args.checkpoint and args.device == "cpu":
    parser.error("CPU evaluation requires an exported --policy")
  if args.delay_ms < 0 or args.delay_ms % 5:
    parser.error("--delay-ms must be a non-negative multiple of 5")
  try:
    roots = args.motions or benchmark_roots(args.datasets_root)
  except (FileNotFoundError, ValueError) as exc:
    parser.error(f"{exc}. See docs/evaluation.md for MotionDecode setup.")
  out = args.output_dir
  if args.save_trajectories and any(
    p.is_dir() and out.resolve().is_relative_to(p.resolve()) for p in roots
  ):
    parser.error("Save trajectories outside the reference motion directories")
  if args.device == "gpu":
    if not torch.cuda.is_available():
      parser.error("CUDA is unavailable. Use --device cpu with an exported --policy.")
    from .gpu import GpuRollout

    sim = GpuRollout(
      args.policy, args.delay_ms, checkpoint=args.checkpoint, ema=args.ema
    )
  else:
    sim = Rollout(args.policy, args.delay_ms)
  if args.motions is None and sim.robot != "g1":
    parser.error(f"MotionDecode is G1-only. Use --motions with {sim.robot} clips.")
  out.mkdir(parents=True, exist_ok=True)
  jobs = []
  spans = {}
  for root in roots:
    start = len(jobs)
    for path, fps in clips(root, sim.joints, args.limit):
      trace = out / f"{len(jobs):04d}.npz" if args.save_trajectories else None
      if trace is not None and trace.exists():
        parser.error(f"Trajectory already exists: {trace}")
      jobs.append((path, fps, trace))
    spans[str(root)] = slice(start, len(jobs))
  if args.device == "gpu":
    results = sim.run_many(jobs, args.batch_size)
  else:
    results = [
      sim.run(load_reference(path, fps, sim.robot), trace=trace)
      for path, fps, trace in jobs
    ]
  rows = [
    {"motion": str(job[0]), **result} for job, result in zip(jobs, results, strict=True)
  ]
  groups = {root: summarize(rows[span]) for root, span in spans.items()}
  report = {
    "device": args.device,
    "robot": sim.robot,
    "physics": "mujoco_warp" if args.device == "gpu" else "mujoco",
    "onnxruntime": ort.__version__ if args.policy else None,
    "g1_sim2real_revision": "0ea97bb" if sim.robot == "g1" else None,
    "delay_ms": args.delay_ms,
    "all": summarize(rows),
    "groups": groups,
  }
  if args.device == "gpu":
    report["batch_size"] = min(args.batch_size, len(jobs))
  if args.motions is None and (motiondecode := motiondecode_summary(groups)):
    report["motiondecode"] = motiondecode
  with (out / "motions.csv").open("w", newline="") as f:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
  (out / "summary.json").write_text(
    json.dumps(report, indent=2, allow_nan=False) + "\n"
  )
  print(report.get("motiondecode", report["all"]))


if __name__ == "__main__":
  main()
