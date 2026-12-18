"""
Thresholds and limits of the stock-like cruise, in one place.
"""
from dataclasses import dataclass

from opendbc.car.hyundai.values import CarControllerParams


@dataclass(frozen=True)
class StockAccParams:
  # front radar: age of the last complete track cycle (0x210-0x21F), or of the last valid arrival of any one of its 16 frames
  # if that is older (RadarFrame.health_age_s), from CAN timestamps
  radar_stale_s: float = 0.3  # older: no valid target and no positive acceleration request
  # older while openpilot is engaged: input fault (carState.accFaulted). Armed by the first complete cycle of the drive;
  # before it, after radar_fault_s of engaged time
  radar_fault_s: float = 1.0
  input_recover_s: float = 2.0  # an input fault clears once the inputs were healthy (radar fresh) this long

  # car camera object list (0x180/0x181): older than this counts as no camera data (no camera confirmation for the
  # target selector, no object ahead for the radar-empty check)
  camera_stale_s: float = 0.3

  # the cluster fields of the cruise frame (object distance, relative speed, object valid) carry the target selector's
  # target (on), or today's lead data of the car controller (off). Display only: the acceleration fields do not depend on it.
  cluster_from_selector: bool = True

  # control law (law.py): hidden states of the car's own unit that no bus signal shows (with the car's "Based on Driving
  # Style" on, the unit learns them). speed_profile: speed-control gain, 'A' (0.07 m/s^2 per 0.5 mph step) or 'B'
  # (0.0625 below 55 mph set speed, 0.055 above). gap3_profile: reference distance of gap level 3, 'auto' (flat until the gap
  # level is changed in the drive, then rise), 'rise' or 'flat'.
  speed_profile: str = 'A'
  gap3_profile: str = 'auto'

  # stop hold without a target (not in the car's unit as modeled): while the law holds the car at a stop (StopReq) and the
  # target is lost (radar frame lost, radar stale, the selector drops it), the hold stays until gas, a target that the law
  # moves off for, or longitudinal control inactive. Off: the reference law (the hold ends when the speed control asks to move).
  hold_without_target: bool = True

  # "radar alive but empty": the radar sends complete cycles with zero valid tracks while the camera reports an object
  # ahead, continuously for longer than radar_empty_fault_s while engaged -> input fault. None = check off.
  radar_empty_fault_s: float | None = None
  radar_empty_cam_max_lat_m: float = 1.5  # camera object counts as ahead within this lateral distance
  radar_empty_cam_max_dist_m: float = 80.0  # and up to this distance

  # limits of the cruise frame fields
  accel_min: float = CarControllerParams.ACCEL_MIN  # m/s^2, also the panda's limit for aReqRaw and aReqValue
  accel_max: float = CarControllerParams.ACCEL_MAX
  jerk_max: float = 12.7  # m/s^3, JerkUpperLimit / JerkLowerLimit field range (7 bits x 0.1)
  comfort_max: float = 1.26  # m/s^2, ComfortBandUpper / ComfortBandLower field range (6 bits x 0.02)


DEFAULT_PARAMS = StockAccParams()
