"""
The shaping of the stock-like cruise: bounds the law's ramp sees, the start of the request after an accelerator release, and
the last step between the law and the cruise frame. The bounds and the last step always run while the mode runs.

raw_upper_bound(): upper bounds on aReqRaw, applied inside the law BEFORE its ramp, so aReqValue moves to the bounded
value at the jerk limits and the law's ramp state is always what is sent (no step when a bound starts or ends):
  - the car's limit accel_max (the law's own cap reaches 2.16 m/s^2 at low speed; the panda allows 2.0);
  - no positive request while the radar is stale (bound 0.0);
  - during a forced deceleration (CC.driverMonitoringEscalation): not above openpilot's own request (CC.actuators.accel);
A NaN or inf planner request while it is used raises NonFiniteOutput.

ReleaseStart (only with params.release_start, the tuned set; runs between the law and shape_output): after an accelerator release
the law's ramp starts again at 0. The car's own unit continues from the car's acceleration when its target is above 0. This step
adds an offset to aReqValue that does the same. The offset only shrinks, and it ends at once when the law asks for braking. The
law and its ramp state are not touched.

shape_output(), the last step, hard and unconditional, in this order:
  1. a NaN or inf in the law's output raises NonFiniteOutput: the caller latches a fault;
  2. both acceleration fields are clipped to the car's limits [accel_min, accel_max] (the panda checks the same range);
  3. with params.raw_to_value (the tuned set) aReqRaw is lowered to aReqValue when it is above it: the car speeds up toward
     aReqRaw, so our slower ramp in aReqValue alone does not reach the car. This never raises aReqRaw;
  4. not longActive, or gas pressed: both acceleration fields are exactly 0.0 (the panda demands it), StopReq is 0 and the
     law's ramp state is reset (the caller calls law.reset());
  5. the jerk fields are clipped to [0, 12.7] and the comfort fields to [0, 1.26]: the packer masks values outside the
     field instead of clipping them.
"""
import math
from dataclasses import replace

from opendbc.sunnypilot.car.hyundai.stock_acc.law import DT, AccOutput
from opendbc.sunnypilot.car.hyundai.stock_acc.params import StockAccParams


RELEASE_FILTER_S = 0.3  # s, low-pass of the car's acceleration while the accelerator is pressed (the value of the 12-21 release study)
RELEASE_MIN_V = 4.5  # m/s, the tuned set's launch speed (accel_launch_v): below it a launch from a stop keeps its own rule
RELEASE_FALL = 5.0  # m/s^3, fall of the raised request toward a lower target: the rate of the car's own unit in route 1be


class NonFiniteOutput(ValueError):
  pass


def _clip(value: float, lo: float, hi: float) -> float:
  # plain min/max: a value inside the range is returned unchanged (same float, no numpy type)
  return min(max(value, lo), hi)


def raw_upper_bound(params: StockAccParams, *, radar_stale: bool, force_decel: bool, planner_accel: float) -> float:
  """the upper bound on aReqRaw that the law's ramp sees"""
  bound = params.accel_max
  if radar_stale:
    bound = min(bound, 0.0)
  if force_decel:
    if not math.isfinite(planner_accel):
      raise NonFiniteOutput(f"planner request not finite: {planner_accel}")
    bound = min(bound, planner_accel)
  return max(bound, params.accel_min)


class ReleaseStart:
  """After an accelerator release aReqValue continues from the car's own acceleration instead of 0 (see the top of the file)."""

  def __init__(self) -> None:
    self.a_foot: float | None = None  # the car's acceleration under the driver's foot, filtered; None = no release to wait for
    self.pressed = False  # the accelerator was pressed in the previous step
    self.offset = 0.0  # m/s^2, added to the law's aReqValue

  def update(self, out: AccOutput, *, enabled: bool, long_active: bool, gas_pressed: bool, a_ego: float, v_ego: float) -> AccOutput:
    """Once per law step. Returns out itself while there is no offset."""
    raw, value = out.a_req_raw, out.a_req_value
    first_pressed = gas_pressed and not self.pressed
    self.pressed = gas_pressed

    if not enabled:
      self.a_foot = None  # an old press must not act on a later engagement
    elif gas_pressed:
      if not math.isfinite(a_ego):
        self.a_foot = None
      elif first_pressed or self.a_foot is None:
        self.a_foot = a_ego
      else:
        self.a_foot += (a_ego - self.a_foot) * DT / (RELEASE_FILTER_S + DT)
    elif long_active and self.a_foot is not None:
      # the first step of our own after the release (a_foot is held in the 1-3 steps before openpilot drives again)
      if raw > 0.0 and not out.stop_req and v_ego >= RELEASE_MIN_V:
        self.offset = max(min(self.a_foot, raw) - value, 0.0)
      self.a_foot = None

    if not enabled or not long_active or gas_pressed or out.stop_req or raw < 0.0:
      self.offset = 0.0
    if self.offset <= 0.0:
      return out
    gap = max(raw - value, 0.0)
    if self.offset > gap:
      self.offset = max(gap, self.offset - RELEASE_FALL * DT)
    if self.offset <= 0.0:
      return out
    return replace(out, a_req_value=round(value + self.offset, 2))


def shape_output(out: AccOutput, params: StockAccParams, *, long_active: bool, gas_pressed: bool) -> tuple[AccOutput, bool]:
  """Returns (output for the frame, reset the law's ramp state)."""
  if not out.finite():
    raise NonFiniteOutput(f"law output not finite: {out}")

  a_raw = _clip(out.a_req_raw, params.accel_min, params.accel_max)
  a_value = _clip(out.a_req_value, params.accel_min, params.accel_max)
  if params.raw_to_value:
    a_raw = min(a_raw, a_value)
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
