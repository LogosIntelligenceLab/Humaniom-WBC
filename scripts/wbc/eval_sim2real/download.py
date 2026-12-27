"""Download and verify the four Sim2Real MotionDecode splits."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote
from urllib.request import urlopen

from .datasets import DEFAULT_ROOT, MOTIONDECODE


def fetch(url: str, path: Path, digest: str):
  if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
    return
  for attempt in range(3):
    try:
      with urlopen(url, timeout=60) as response:
        data = response.read()
      break
    except (OSError, IncompleteRead) as exc:
      if attempt == 2:
        raise OSError(f"{path}: {exc}") from exc
      time.sleep(2**attempt)
  if hashlib.sha256(data).hexdigest() != digest:
    raise ValueError(f"Checksum mismatch for {path}")
  path.parent.mkdir(parents=True, exist_ok=True)
  with TemporaryDirectory(dir=path.parent) as staging:
    temp = Path(staging) / path.name
    temp.write_bytes(data)
    temp.replace(path)


def download(base: Path):
  with ThreadPoolExecutor(max_workers=6) as pool:
    for name, split in MOTIONDECODE.items():
      root = base / name
      url = (
        f"https://huggingface.co/datasets/elijahgalahad/"
        f"any4hdmi-g1-motiondecode-{name}/resolve/{split.revision}"
      )
      checksums = root / "checksums.json"
      fetch(f"{url}/checksums.json", checksums, split.digest)
      hashes = json.loads(checksums.read_bytes())
      jobs = [
        pool.submit(fetch, f"{url}/{quote(key)}", root / key, digest)
        for key, digest in hashes.items()
      ]
      for job in jobs:
        job.result()
      print(f"{root}: {split.count} motions verified", flush=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--datasets-root",
    type=Path,
    default=DEFAULT_ROOT,
    help="MotionDecode directory (default: %(default)s)",
  )
  args = parser.parse_args()
  try:
    download(args.datasets_root)
  except (OSError, ValueError) as exc:
    parser.exit(1, f"Download failed: {exc}\n")


if __name__ == "__main__":
  main()
