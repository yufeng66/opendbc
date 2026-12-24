"""
The cars ahead in the two neighbor lanes, for the little boxes in the instrument cluster (display only: no command to the car reads this).

The car's own unit (ADRV) sends the distance of the nearest car ahead in the left lane in 0x399 and in the right lane in 0x39a. Under openpilot
longitudinal control the unit is muted; with the param HyundaiClusterSideCars openpilot fills the two frames from the front radar's tracks.
"""
from dataclasses import dataclass

from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import RadarFrame
from opendbc.sunnypilot.car.hyundai.stock_acc.target import MOTION_MOVING, STOCK_TARGET_PARAMS

# The band and the motion state were compared with the car's own frames on stock-cruise segments (route 000001da, 2026-12-24)
SIDE_LANE_MIN = 1.8  # m, lateral distance from the ego path (left positive on the left side, right positive on the right side)
SIDE_LANE_MAX = 4.5  # m
SIDE_D_MAX = 80.0  # m, the car's own unit never showed a side car beyond 79.7 m

PATH_D_ARC = STOCK_TARGET_PARAMS['D_ARC']  # m, the path of the target selector (target.py rule 1)


@dataclass(frozen=True, slots=True)
class SideCars:
  left: float = 0.0  # m, distance of the nearest car ahead in the left lane, 0 = none
  right: float = 0.0  # m, the same in the right lane
  bit_19: bool = False  # set bit 19 of 0x399 (meaning unknown), as in most of the car's own frames


NO_SIDE_CARS = SideCars()


def pick_side_cars(radar: RadarFrame, curvature: float) -> SideCars:
  """The nearest valid moving track inside each neighbor lane. curvature: of the ego path, 1/m, left positive (the target selector's)"""
  left = right = SIDE_D_MAX
  for trk in radar.tracks:
    d = trk.d_rel
    if trk.motion_state != MOTION_MOVING or not trk.valid or not 0.0 < d < SIDE_D_MAX:
      continue
    dc = min(d, PATH_D_ARC)
    off = trk.y_rel - curvature * dc * dc / 2
    if SIDE_LANE_MIN < off < SIDE_LANE_MAX:
      left = min(left, d)
    elif -SIDE_LANE_MAX < off < -SIDE_LANE_MIN:
      right = min(right, d)
  return SideCars(left if left < SIDE_D_MAX else 0.0, right if right < SIDE_D_MAX else 0.0)
