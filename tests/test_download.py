import hashlib
import json
from io import BytesIO

import pytest

from scripts.wbc.eval_sim2real import download
from scripts.wbc.eval_sim2real.datasets import Split


def test_download_verifies_and_reuses_files(tmp_path, monkeypatch):
  motion = b"motion"
  checksums = json.dumps({"motions/a.npz": hashlib.sha256(motion).hexdigest()}).encode()
  split = Split(1, "pinned", hashlib.sha256(checksums).hexdigest())
  monkeypatch.setattr(download, "MOTIONDECODE", {"dance": split})
  files = {"checksums.json": checksums, "motions/a.npz": motion}

  def open_file(url, timeout):
    key = url.split("/resolve/pinned/")[1]
    return BytesIO(files.pop(key))

  monkeypatch.setattr(download, "urlopen", open_file)
  download.download(tmp_path)
  assert not files
  download.download(tmp_path)
  path = tmp_path / "dance/motions/a.npz"
  assert path.read_bytes() == motion
  path.write_bytes(b"damaged")
  files["motions/a.npz"] = motion
  download.download(tmp_path)
  assert path.read_bytes() == motion

  files["checksums.json"] = b"{}"
  with pytest.raises(ValueError, match="Checksum mismatch"):
    download.download(tmp_path / "new")
  assert not (tmp_path / "new/dance/checksums.json").exists()
