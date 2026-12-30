"""Humanoid training models. G1 retains the original Mode 15 policy order."""

from .roboparty_rp1.rp1_constants import get_rp1_asset
from .unitree_g1.g1_mode15_constants import get_g1_mode15_asset
from .unitree_h2.h2_constants import get_h2_asset
from .unitree_r1.r1_constants import get_r1_asset

ROBOTS = {
  "g1": get_g1_mode15_asset,
  "r1": get_r1_asset,
  "h2": get_h2_asset,
  "rp1": get_rp1_asset,
}
# Both training entry points default to the first registered model.
DEFAULT_ROBOT = next(iter(ROBOTS))
