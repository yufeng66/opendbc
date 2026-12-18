"""
The one shaping step between the law and the cruise frame. Always on while the mode runs.

Rules, in this order:
  1. a NaN or inf in the law's output (or in the planner's request while it is used) raises NonFiniteOutput: the
     caller latches a fault;
  2. while openpilot forces a deceleration (CC.driverMonitoringEscalation), both acceleration fields are at most the
     planner's request (CC.actuators.accel);
  3. both acceleration fields are clipped to the car's limits (the panda checks the same range), and to at most 0
     while positive requests are not allowed (stale radar);
  4. not longActive, or gas pressed: both acceleration fields are exactly 0.0 (the panda demands it) and the law's
     ramp state is reset;
  5. the jerk fields are clipped to [0, 12.7] and the comfort fields to [0, 1.26]: the packer masks values outside the
     field instead of clipping them.
"""
import math
from dataclasses import replace

from opendbc.sunnypilot.car.hyundai.stock_acc.law import AccOutput
from opendbc.sunnypilot.car.hyundai.stock_acc.params import StockAccParams


class NonFiniteOutput(ValueError):
  pass


def _clip(value: float, lo: float, hi: float) -> float:
  # plain min/max: a value inside the range is returned unchanged (same float, no numpy type)
  return min(max(value, lo), hi)


def shape_output(out: AccOutput, params: StockAccParams, *, long_active: bool, gas_pressed: bool, force_decel: bool,
                 planner_accel: float, allow_positive: bool) -> tuple[AccOutput, bool]:
  """Returns (output for the frame, reset the law's ramp state)."""
  if not out.finite():
    raise NonFiniteOutput(f"law output not finite: {out}")

  a_raw, a_value = out.a_req_raw, out.a_req_value
  if force_decel:
    if not math.isfinite(planner_accel):
      raise NonFiniteOutput(f"planner request not finite: {planner_accel}")
    a_raw = min(a_raw, planner_accel)
    a_value = min(a_value, planner_accel)

  accel_hi = params.accel_max if allow_positive else min(params.accel_max, 0.0)
  a_raw = _clip(a_raw, params.accel_min, accel_hi)
  a_value = _clip(a_value, params.accel_min, accel_hi)

  reset_ramp = not long_active or gas_pressed
  if reset_ramp:
    a_raw = 0.0
    a_value = 0.0

  shaped = replace(out, a_req_raw=a_raw, a_req_value=a_value,
                   jerk_upper=_clip(out.jerk_upper, 0.0, params.jerk_max), jerk_lower=_clip(out.jerk_lower, 0.0, params.jerk_max),
                   comfort_upper=_clip(out.comfort_upper, 0.0, params.comfort_max),
                   comfort_lower=_clip(out.comfort_lower, 0.0, params.comfort_max))
  return shaped, reset_ramp
