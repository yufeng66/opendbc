"""
Thresholds and limits of the stock-like cruise, in one place.

Two parameter sets exist:
  DEFAULT_PARAMS  the copy of the car's own cruise (HyundaiStockLikeAcc = 1, controller 2). FROZEN: it is not touched again
                  unless a major problem shows up (tests/test_stock_acc_freeze.py pins it and the bytes it sends). One change since the
                  freeze (user decision 12-19): law version 5, hard braking as firm as the car's own unit (hard_brake_v5 below; the
                  freeze test's expected data was made again for it, and only the hard-braking moments differ).
  TUNED_PARAMS    the tuned controller (HyundaiStockLikeAcc = 2, controller 3): the same classes with this set. All tuning goes here
                  and in the new parameters of StockAccParams.

RULE for every tuning feature: it is a new field of StockAccParams whose DEFAULT_PARAMS value switches the feature off, so that the
code path of the copy stays what it was (identity, None, 0, off). TUNED_PARAMS then turns it on. A feature that cannot be written
that way is a change of the copy and needs the user's decision first. A tunable number also gets an entry in TUNABLE with its valid
range, so the live tuning (HyundaiStockAccTune) can set it for the tuned controller only.
"""
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from typing import Any

from opendbc.car.carlog import carlog
from opendbc.car.hyundai.values import CarControllerParams


# gap_mix of the copy: tuned level i uses stock level i alone (row i = the weights over the stock levels 1-4)
IDENTITY_GAP_MIX = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))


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

  # following distance (law.py gap_policy): per gap level of the driver (row 1-4) the weights over the car's own levels 1-4; the
  # reference distance is the weighted sum of the stock levels' reference distances at the speed (and level 3's profile). The
  # identity is the copy: every level is the stock level. Each row sums to 1.
  gap_mix: tuple[tuple[float, ...], ...] = IDENTITY_GAP_MIX

  # hard braking (law.py version 5): the distance control's request grows with the car's own deceleration once it brakes hard (below
  # -1.5 m/s^2, while the control already asks for -0.5 m/s^2 or more). In 124 hard-braking windows of the 52 stock routes version 4 peaked
  # 0.5 m/s^2 weaker than the car's own cruise unit (lead deceleration of 3 m/s^2 or more); version 5 closes most of the gap and changes
  # nothing outside hard braking. False = version 4 exactly. On in DEFAULT_PARAMS (the copy) and TUNED_PARAMS; a rollback is one line.
  hard_brake_v5: bool = False

  # camera fusion (fusion.py): the target also follows a lead that the comma camera (CarControlSP.leadOne) or the car camera's in-lane
  # object shows. Off = the radar selector alone (the copy). Rule (12-19): a lead is followed only when two of the three sensors (radar,
  # comma camera, car camera) agree on it; a moving radar track in the path is followed on the radar alone.
  # fuse_car_camera: the car camera's object counts as a sensor;
  # fuse_take_s: how long a camera lead must be there before it is taken (s); fuse_far_take_m: how far a fused lead may be taken (the radar
  # selector's own reach stays 120 m); beyond 120 m a lead needs a radar track and fuse_far_sensors sensors in agreement (2 or 3).
  fuse_cameras: bool = False
  fuse_car_camera: bool = False
  fuse_take_s: float = 0.3
  fuse_far_take_m: float = 120.0
  fuse_far_sensors: int = 2
  # fuse_keep_s: how long a taken lead stays on its radar track after the cameras let go. fuse_stand_confirm: the radar selector's
  # takes of a standing radar track (never seen moving) need a camera that confirms an object in the way at its place (comma lead or
  # car camera object, slow or standing, in the lane); off = the copy's takes.
  fuse_keep_s: float = 1.5
  fuse_stand_confirm: bool = False

  # limits of the cruise frame fields
  accel_min: float = CarControllerParams.ACCEL_MIN  # m/s^2, also the panda's limit for aReqRaw and aReqValue
  accel_max: float = CarControllerParams.ACCEL_MAX
  jerk_max: float = 12.7  # m/s^3, JerkUpperLimit / JerkLowerLimit field range (7 bits x 0.1)
  comfort_max: float = 1.26  # m/s^2, ComfortBandUpper / ComfortBandLower field range (6 bits x 0.02)


DEFAULT_PARAMS = StockAccParams(hard_brake_v5=True)  # law version 5 (user decision 12-19); hard_brake_v5=False = law version 4, the copy as frozen

# the tuned controller's set (inherits hard_brake_v5 from the copy); the tuning features and their values come here (see the RULE above)
TUNED_PARAMS = replace(
  DEFAULT_PARAMS,
  # following distance: level 1 = stock 1; level 2 = 2/3 stock 2 + 1/3 stock 1; level 3 = 1/2 stock 2 + 1/2 stock 3; level 4 = stock 4
  gap_mix=((1.0, 0.0, 0.0, 0.0), (1 / 3, 2 / 3, 0.0, 0.0), (0.0, 0.5, 0.5, 0.0), (0.0, 0.0, 0.0, 1.0)),
  # level 3 always uses stock level 3's "flat" profile (the level-3 distance of the drive's start), also after the driver changed the
  # gap level in the drive (the copy's 'auto' switches to the "rise" profile then)
  gap3_profile='flat',
  # camera fusion on: both cameras, taken after 0.3 s, up to 200 m with the radar and one camera in agreement
  fuse_cameras=True,
  fuse_car_camera=True,
  fuse_far_take_m=200.0,
  fuse_keep_s=1.5,
  fuse_stand_confirm=True,
)


# *** live tuning (controller 3 only) ***
# The param HyundaiStockAccTune holds a JSON object, for example {"speed_profile": "B", "accel_max": 1.5}. At card start its keys
# replace the fields of TUNED_PARAMS. A key that is not in TUNABLE, has the wrong type or lies outside its range is ignored (the
# built-in value stays) with one error line that names the key. Nothing here can fault the car. The copy (controller 2) never reads it.
# Not tunable: the radar and input fault timing (radar_stale_s, radar_fault_s, input_recover_s, radar_empty_*): they guard against a
# silent radar and change only with the code; accel_min and jerk_max (below).

def _bool() -> Callable[[Any], bool]:
  def check(v):
    if not isinstance(v, bool):
      raise ValueError("not true or false")
    return v
  return check


def _float(lo: float, hi: float) -> Callable[[Any], float]:
  def check(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
      raise ValueError("not a number")
    if not math.isfinite(v):
      raise ValueError("not finite")
    if not lo <= v <= hi:
      raise ValueError(f"outside [{lo}, {hi}]")
    return float(v)
  return check


def _choice(*choices: str) -> Callable[[Any], str]:
  def check(v):
    if v not in choices or not isinstance(v, str):
      raise ValueError(f"not one of {list(choices)}")
    return v
  return check


def _int(lo: int, hi: int) -> Callable[[Any], int]:
  def check(v):
    if isinstance(v, bool) or not isinstance(v, int):
      raise ValueError("not a whole number")
    if not lo <= v <= hi:
      raise ValueError(f"outside [{lo}, {hi}]")
    return v
  return check


def _gap_mix() -> Callable[[Any], tuple[tuple[float, ...], ...]]:
  def check(v):
    if not isinstance(v, list) or len(v) != 4 or any(not isinstance(r, list) or len(r) != 4 for r in v):
      raise ValueError("not 4 rows of 4 numbers")
    rows = []
    for row in v:
      w = [_float(0.0, 1.0)(x) for x in row]
      total = sum(w)
      if abs(total - 1.0) > 0.01:
        raise ValueError("a row does not sum to 1")
      rows.append(tuple(x / total for x in w) if abs(total - 1.0) > 1e-9 else tuple(w))
    return tuple(rows)
  return check


# field name -> function that returns the checked (and converted) value or raises ValueError with the reason
TUNABLE: dict[str, Callable[[Any], Any]] = {
  "cluster_from_selector": _bool(),
  "speed_profile": _choice("A", "B"),
  "gap3_profile": _choice("auto", "rise", "flat"),
  "hold_without_target": _bool(),
  "hard_brake_v5": _bool(),
  "camera_stale_s": _float(0.2, 1.0),
  "gap_mix": _gap_mix(),
  "fuse_cameras": _bool(),
  "fuse_car_camera": _bool(),
  "fuse_take_s": _float(0.1, 1.0),
  "fuse_far_take_m": _float(120.0, 204.0),  # the radar's range (LONG_DIST 204 m)
  "fuse_far_sensors": _int(2, 3),
  "fuse_keep_s": _float(0.5, 3.0),
  "fuse_stand_confirm": _bool(),
  # accel_min and jerk_max are not tunable: a higher accel_min caps braking (also the driver-monitoring forced deceleration) and
  # leaves the law's ramp deeper than the output; braking changes come as their own features
  "accel_max": _float(0.2, CarControllerParams.ACCEL_MAX),
  "comfort_max": _float(0.0, 1.26),
}


def apply_live_tune(base: StockAccParams, text: str | bytes | None) -> StockAccParams:
  """base with the keys of the JSON text that are valid; every other key is ignored with one error line. Never raises: any
  failure (deep nesting, huge numbers, ...) gives base and one error line with key <json>."""
  try:
    return _apply_live_tune(base, text)
  except Exception as e:  # RecursionError, OverflowError, MemoryError ...: the car must start
    carlog.error({"event": "stock-like cruise tune ignored", "key": "<json>", "reason": f"{type(e).__name__}: {str(e)[:100]}"})
    return base


def _apply_live_tune(base: StockAccParams, text: str | bytes | None) -> StockAccParams:
  if isinstance(text, bytes):
    text = text.decode("utf-8", errors="replace")
  if text is None or not text.strip():
    return base

  def reject(constant):  # json accepts NaN / Infinity by default
    raise ValueError(f"not allowed: {constant}")

  try:
    tune = json.loads(text, parse_constant=reject)
    if not isinstance(tune, dict):
      raise ValueError("not a JSON object")
  except ValueError as e:
    carlog.error({"event": "stock-like cruise tune ignored", "key": "<json>", "reason": str(e)})
    return base
  valid = {f.name for f in fields(base)}
  changes = {}
  for key, value in tune.items():
    check = TUNABLE.get(key)
    if check is None or key not in valid:
      carlog.error({"event": "stock-like cruise tune ignored", "key": key,
                    "reason": "not tunable" if key in valid else "unknown key"})
      continue
    try:
      changes[key] = check(value)
    except Exception as e:  # a huge int raises OverflowError in math.isfinite
      carlog.error({"event": "stock-like cruise tune ignored", "key": key, "reason": str(e) if isinstance(e, ValueError) else type(e).__name__})
  return replace(base, **changes) if changes else base
