"""
Thresholds and limits of the stock-like cruise, in one place.
"""
from dataclasses import dataclass

from opendbc.car.hyundai.values import CarControllerParams


@dataclass(frozen=True)
class StockAccParams:
  # front radar: age of the last complete track cycle (0x210-0x21F), from CAN timestamps
  radar_stale_s: float = 0.3  # older: no valid target and no positive acceleration request
  radar_fault_s: float = 1.0  # older while openpilot is engaged: latched fault

  # car camera object list (0x180/0x181): older than this counts as no camera data (only the radar-empty check uses it)
  camera_stale_s: float = 0.3

  # "radar alive but empty": the radar sends complete cycles with zero valid tracks while the camera reports an object
  # ahead, continuously for longer than radar_empty_fault_s while engaged -> latched fault. None = check off.
  radar_empty_fault_s: float | None = None
  radar_empty_cam_max_lat_m: float = 1.5  # camera object counts as ahead within this lateral distance
  radar_empty_cam_max_dist_m: float = 80.0  # and up to this distance

  # limits of the cruise frame fields
  accel_min: float = CarControllerParams.ACCEL_MIN  # m/s^2, also the panda's limit for aReqRaw and aReqValue
  accel_max: float = CarControllerParams.ACCEL_MAX
  jerk_max: float = 12.7  # m/s^3, JerkUpperLimit / JerkLowerLimit field range (7 bits x 0.1)
  comfort_max: float = 1.26  # m/s^2, ComfortBandUpper / ComfortBandLower field range (6 bits x 0.02)


DEFAULT_PARAMS = StockAccParams()
