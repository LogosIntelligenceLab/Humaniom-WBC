import os
from pathlib import Path
from unittest.mock import patch

import pytest

from src.utils import compile_cache


@pytest.fixture(autouse=True)
def clean_cache_env():
  with patch.dict(os.environ):
    for name in (*compile_cache.CACHE_DIRS, "WBC_CACHE_ROOT", "SUPERMIMIC_CACHE_ROOT"):
      os.environ.pop(name, None)
    yield


def test_project_cache_is_independent_of_working_directory(tmp_path, monkeypatch):
  monkeypatch.chdir(tmp_path)
  project = Path(__file__).resolve().parents[1]
  assert compile_cache.DEFAULT_CACHE_ROOT == project / ".cache/compiled"
  root = tmp_path / "checkout/.cache/compiled"
  monkeypatch.setattr(compile_cache, "DEFAULT_CACHE_ROOT", root)
  paths = compile_cache.configure_compiler_cache()
  assert compile_cache.configure_compiler_cache() == paths
  for key, folder in compile_cache.CACHE_DIRS.items():
    path = Path(paths[key])
    assert path.is_dir() and path.name == folder
    assert path.parent.parent == root


def test_cache_overrides(tmp_path, monkeypatch):
  monkeypatch.setenv("SUPERMIMIC_CACHE_ROOT", str(tmp_path / "legacy"))
  monkeypatch.setenv("WARP_CACHE_PATH", str(tmp_path / "warp"))
  paths = compile_cache.configure_compiler_cache()
  assert Path(paths["TORCHINDUCTOR_CACHE_DIR"]).is_relative_to(tmp_path / "legacy")
  assert Path(paths["WARP_CACHE_PATH"]) == tmp_path / "warp"

  for name in compile_cache.CACHE_DIRS:
    monkeypatch.delenv(name)
  monkeypatch.setenv("WBC_CACHE_ROOT", str(tmp_path / "shared"))
  paths = compile_cache.configure_compiler_cache()
  assert all(Path(path).is_relative_to(tmp_path / "shared") for path in paths.values())
