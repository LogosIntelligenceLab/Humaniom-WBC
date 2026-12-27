"""Convert precomputed FP16 motion caches into portable training shards."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

FIELD_WIDTHS = {
  "body_pos_w": 3,
  "body_lin_vel_w": 3,
  "body_quat_w": 4,
  "body_ang_vel_w": 3,
  "joint_pos": 1,
  "joint_vel": 1,
}


def checked_json(path, digest):
  raw = path.read_bytes()
  if hashlib.sha256(raw).hexdigest() != digest:
    raise ValueError(f"Metadata checksum mismatch for {path}")
  return json.loads(raw)


def import_unit(
  source: Path, output: Path, unit: dict, link: bool, schema=None, *, joint_names=None
):
  """Publish a complete data block at once. Never rewrite existing files."""
  if schema is None:
    cache = source / unit["cache"]
    frames = cache / unit["backing"]
  else:
    cache = frames = source / "cache" / unit["id"]
  index = checked_json(cache / "motion_index.json", unit["index_sha256"])
  meta = checked_json(frames / "meta.json", unit["backing_meta_sha256"])
  if joint_names is not None and meta.get("joint_names") != joint_names:
    raise ValueError(f"Unexpected joint order in {frames / 'meta.json'}")
  ends = np.asarray(index["ends"], dtype="<i8")
  starts = (
    np.asarray(index["starts"], dtype="<i8")
    if "starts" in index
    else np.r_[0, ends[:-1]]
  )
  if (
    not ends.size
    or starts.shape != ends.shape
    or starts[0] < 0
    or ends[-1] > unit["frames"]
    or (ends <= starts).any()
    or (starts[1:] < ends[:-1]).any()
  ):
    raise ValueError(f"Overlapping or invalid clip boundaries in {cache}")
  # Filtered releases retain their original on-disk offsets. Compact the
  # clip ends now and copy only the retained runs into RAM at loading time.
  logical = np.cumsum(ends - starts, dtype="<i8")
  if logical[-1] != unit.get("logical_frames", unit["frames"]):
    raise ValueError(f"Incorrect logical frame count in {cache}")
  ranges = {}
  if logical[-1] != unit["frames"]:
    if unit.get("storage") != "view":
      raise ValueError(f"Expected contiguous motion clips in {cache}")
    gaps = np.flatnonzero(starts[1:] != ends[:-1])
    lo = starts[np.r_[0, gaps + 1]]
    hi = ends[np.r_[gaps, len(ends) - 1]]
    ranges["source_ranges"] = np.stack((lo, hi), axis=1).tolist()
  if schema is not None:
    info = checked_json(cache / "cache_meta.json", unit["meta_sha256"])
    if (
      "starts" not in index
      or len(ends) != unit["motions"]
      or index["num_motions"] != unit["motions"]
      or meta["dtype"] != "torch.float16"
      or info["target_fps"] != schema["fps"]
      or index.get("target_fps", schema["fps"]) != schema["fps"]
      or not index["total_length"] == meta["total_length"] == unit["frames"]
      # Only backing metadata defines the stored columns. A view may list
      # the full robot in the source index or omit names entirely.
      or any(meta[key] != schema[key] for key in ("joint_names", "body_names"))
    ):
      raise ValueError(f"Incompatible motion metadata in {cache}")
  ends = logical.tobytes()
  digest = hashlib.sha256(ends).hexdigest()
  if schema is None and digest != unit["ends_sha256"]:
    raise ValueError(f"Invalid clip index in {cache}")
  destination = output / unit["id"]
  with TemporaryDirectory(dir=output) as tmp:
    staging = Path(tmp)
    (staging / "ends.bin").write_bytes(ends)
    for key, width in FIELD_WIDTHS.items():
      name = f"{key}.memmap"
      src = frames / name
      channels = meta["body_names" if key.startswith("body_") else "joint_names"]
      expected = unit["frames"] * len(channels) * width * 2
      if src.stat().st_size != expected:
        raise ValueError(f"Unexpected file size for {src}")
      if link:
        os.link(src.resolve(), staging / name)
      else:
        shutil.copyfile(src, staging / name)
    staging.rename(destination)
  return dict(
    id=unit["id"],
    frames=unit["frames"],
    motions=len(index["ends"]),
    ends_sha256=digest,
    **ranges,
  )


def import_release(source: Path, output: Path, ranks, link: bool):
  """Rebuild portable manifests from the profiles supplied with the cache."""
  profile_dirs = sorted({p.parent for p in (source / "training").glob("*/rank*.json")})
  if not profile_dirs:
    raise ValueError(f"No training profiles in {source}")
  profiles, blocks, manifests = {}, {}, {}
  for rank in ranks:
    units = {}
    for directory in profile_dirs:
      name = directory.name
      path = directory / f"rank{rank}.json"
      profile = json.loads(path.read_text())
      weights = profile["source_weights"]
      if (
        not weights
        or weights != profiles.setdefault(name, weights)
        or any(not np.isfinite(w) or w <= 0 for w in weights.values())
        or len(weights) != len(profile["units"])
        or weights.keys() != {u["key"] for u in profile["units"]}
      ):
        raise ValueError(f"Inconsistent source weights in {path}")
      for unit in profile["units"]:
        key, uid = unit.pop("key"), unit["id"]
        if not uid or Path(uid).name != uid or uid == "..":
          raise ValueError(f"Invalid cache ID in {path}")
        if unit["storage"] not in ("view", "packed"):
          raise ValueError(f"Unsupported release layout in {path}")
        if units.setdefault(key, uid) != uid or blocks.setdefault(uid, unit) != unit:
          raise ValueError(f"Conflicting data block {uid} in {path}")
    manifests[rank] = units

  first = next(iter(blocks.values()))
  cache = source / "cache" / first["id"]
  meta = checked_json(cache / "meta.json", first["backing_meta_sha256"])
  schema = {k: meta[k] for k in ("body_names", "joint_names")}
  schema["fps"] = checked_json(cache / "cache_meta.json", first["meta_sha256"])[
    "target_fps"
  ]

  # Different releases reuse block IDs. Publish the entire set together.
  if output.exists() and any(output.iterdir()):
    raise FileExistsError(f"Use a fresh destination for a release: {output}")
  output.parent.mkdir(parents=True, exist_ok=True)
  with TemporaryDirectory(dir=output.parent) as tmp:
    staging = Path(tmp)
    imported = {
      uid: import_unit(source, staging, unit, link, schema)
      for uid, unit in blocks.items()
    }
    for rank, units in manifests.items():
      manifest = dict(
        schema, rank=rank, units={k: imported[v] for k, v in units.items()}
      )
      (staging / f"rank{rank}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for name, weights in profiles.items():
      sources = {k: {"path": ".", "weight": w} for k, w in weights.items()}
      (staging / f"{name}.yaml").write_text(
        yaml.safe_dump({"sources": sources}, sort_keys=False)
      )
    staging.rename(output)
  print(f"Imported {len(blocks)} release blocks into {output}.")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("source", type=Path, help="Directory of precomputed FP16 caches")
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument(
    "--manifest-dir",
    type=Path,
    help="Directory of rankN.json files for unprofiled caches",
  )
  parser.add_argument(
    "--link", action="store_true", help="Hard-link immutable FP16 files"
  )
  parser.add_argument("--rank", type=int, help="Import one shard (default: all)")
  args = parser.parse_args()
  profiled = args.manifest_dir is None
  root = args.source / "training" if profiled else args.manifest_dir
  pattern = "*/rank*.json" if profiled else "rank*.json"
  ranks = sorted({int(p.stem[4:]) for p in root.glob(pattern) if p.stem[4:].isdigit()})
  if not ranks:
    parser.error(
      f"No rank manifests in {root}. Use --manifest-dir for external manifests."
    )
  if args.rank is not None:
    if args.rank not in ranks:
      parser.error(f"Missing rank {args.rank} in {root}")
    ranks = [args.rank]
  if profiled:
    import_release(args.source, args.output, ranks, args.link)
    return
  units = {}
  joint_names = None
  for rank in ranks:
    path = root / f"rank{rank}.json"
    manifest = json.loads(path.read_text())
    if "joint_names" in manifest:
      names = manifest["joint_names"]
      if not names or (joint_names is not None and joint_names != names):
        raise ValueError(f"Inconsistent joint order in {path}")
      joint_names = names
    for unit in manifest["units"].values():
      units[unit["id"]] = unit
  args.output.mkdir(parents=True, exist_ok=True)
  imported = 0
  for name, unit in units.items():
    if (args.output / name).exists():
      continue
    import_unit(args.source, args.output, unit, args.link, joint_names=joint_names)
    imported += 1
  print(f"Imported {imported} blocks, skipped {len(units) - imported} existing blocks.")


if __name__ == "__main__":
  main()
