"""
The shaping of the stock-like cruise: bounds the law's ramp sees, and the last step between the law and the cruise frame.
Both always run while the mode runs.

raw_upper_bound(): upper bounds on aReqRaw, applied inside the law BEFORE its ramp, so aReqValue moves to the bounded
value at the jerk limits and the law's ramp state is always what is sent (no step when a bound starts or ends):
  - the car's limit accel_max (the law's own cap reaches 2.16 m/s^2 at low speed; the panda allows 2.0);
  - no positive request while the radar is stale (bound 0.0);
  - during a forced deceleration (CC.driverMonitoringEscalation): not above openpilot's own request (CC.actuators.accel);
  - net_bound (item 6, the controller's gate on openpilot's request, math.inf = none): never above it. A bound is only ever added, so
    the request is never above what it would be without the bound.
A NaN or inf planner request while it is used raises NonFiniteOutput.

shape_output(), the last step, hard and unconditional, in this order:
  1. a NaN or inf in the law's output raises NonFiniteOutput: the caller latches a fault;
  2. both acceleration fields are clipped to the car's limits [accel_min, accel_max] (the panda checks the same range);
  3. not longActive, or gas pressed: both acceleration fields are exactly 0.0 (the panda demands it), StopReq is 0 and the
     law's ramp state is reset (the caller calls law.reset());
  4. the jerk fields are clipped to [0, 12.7] and the comfort fields to [0, 1.26]: the packer masks values outside the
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


def raw_upper_bound(params: StockAccParams, *, radar_stale: bool, force_decel: bool, planner_accel: float,
                    net_bound: float = math.inf) -> float:
  """the upper bound on aReqRaw that the law's ramp sees. net_bound: finite or math.inf (the caller never passes NaN; NaN is no bound)"""
  bound = params.accel_max
  if radar_stale:
    bound = min(bound, 0.0)
  if force_decel:
    if not math.isfinite(planner_accel):
      raise NonFiniteOutput(f"planner request not finite: {planner_accel}")
    bound = min(bound, planner_accel)
  if net_bound < bound:  # False for inf and NaN: no bound
    bound = net_bound
  return max(bound, params.accel_min)


def shape_output(out: AccOutput, params: StockAccParams, *, long_active: bool, gas_pressed: bool) -> tuple[AccOutput, bool]:
  """Returns (output for the frame, reset the law's ramp state)."""
  if not out.finite():
    raise NonFiniteOutput(f"law output not finite: {out}")

  a_raw = _clip(out.a_req_raw, params.accel_min, params.accel_max)
  a_value = _clip(out.a_req_value, params.accel_min, params.accel_max)
  stop_req = out.stop_req

  reset_ramp = not long_active or gas_pressed
  if reset_ramp:
    a_raw = 0.0
    a_value = 0.0
    stop_req = False

  shaped = replace(out, a_req_raw=a_raw, a_req_value=a_value, stop_req=stop_req,
                   jerk_upper=_clip(out.jerk_upper, 0.0, params.jerk_max), jerk_lower=_clip(out.jerk_lower, 0.0, params.jerk_max),
                   comfort_upper=_clip(out.comfort_upper, 0.0, params.comfort_max),
                   comfort_lower=_clip(out.comfort_lower, 0.0, params.comfort_max))
  return shaped, reset_ramp
