"""
Tuning of the control law for the tuned controller (controller 3): gradual acceleration, early gentle braking, soft stop, smoothness.
Every function returns the neutral value (inf, 0.0, the input) while its fields of StockAccParams are at their DEFAULT_PARAMS value
(off), so the copy's path of the law is unchanged.
"""
import math

from opendbc.sunnypilot.car.hyundai.stock_acc.params import StockAccParams

CAP_KNOTS_V = (0.0, 5.0, 15.0, 30.0)  # m/s, the speeds of StockAccParams.accel_cap


def _lin(x: float, xs, ys) -> float:
  if x <= xs[0]:
    return ys[0]
  for i in range(1, len(xs)):
    if x <= xs[i]:
      return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1])
  return ys[-1]


def accel_cap(p: StockAccParams, v: float) -> float:
  """upper bound on the (positive) request by speed; inf = off"""
  if not p.accel_cap:
    return math.inf
  return _lin(v, CAP_KNOTS_V, p.accel_cap)


def start_jerk(p: StockAccParams, areq: float) -> float:
  """Upper bound on the rise rate (m/s^3) of a request that is >= 0 and rising, by its level areq: j0 at or below a_lo, j1 at or above
  a_hi, linear between (accel_start_jerk). inf = off."""
  if not p.accel_start_jerk:
    return math.inf
  j0, a_lo, j1, a_hi = p.accel_start_jerk
  return _lin(areq, (a_lo, a_hi), (j0, j1))


LAUNCH_FADE_V = 1.0  # m/s: the exemption of a launch fades out over this much speed above accel_launch_v


def launch_weight(p: StockAccParams, v: float) -> float:
  """Exemption of a launch from a stop from accel_start_jerk: 1 up to accel_launch_v, falling linearly to 0 over LAUNCH_FADE_V of speed
  above it (the bound then returns without a step: it limits only the rise rate). 0 = off (accel_launch_v 0)."""
  if p.accel_launch_v <= 0.0:
    return 0.0
  return min(max((p.accel_launch_v + LAUNCH_FADE_V - v) / LAUNCH_FADE_V, 0.0), 1.0)


def anticipation(p: StockAccParams, d: float, rel: float, v: float, al: float, ref_lead: float) -> float:
  """Item 3. Request that closes the gap to the reference distance of the lead's own speed with a constant deceleration:
  need = c^2 / (2 s), c the closing speed (plus the lead's braking over ant_lead_accel_s), s = max(d - ref_lead, ant_dmin).
  No request below ant_start, fading in up to twice that need. Returns inf when off or not closing. The caller takes min(law, this)."""
  if p.ant_k <= 0.0:
    return math.inf
  c = -rel + max(-al, 0.0) * p.ant_lead_accel_s
  if c <= 0.0:
    return math.inf
  s = max(d - ref_lead, p.ant_dmin)
  need = c * c / (2.0 * s)
  if need <= p.ant_start:
    return math.inf
  w = min((need - p.ant_start) / p.ant_start, 1.0)  # fades in from ant_start to 2 x ant_start: no step at the start
  return max(-p.ant_k * need * w, p.ant_floor)


def soft_stop_floor(p: StockAccParams, d: float, rel: float, v: float, v_stopreq: float) -> float:
  """Item 4. Lower bound on the request (deepest braking allowed) while the car comes to a stop behind a standing target (target speed
  below stop_lead_v), below stop_soft_v: the deceleration may fall linearly from stop_hi_a at stop_soft_v to stop_end_a at the speed
  where StopReq is set (the release before the stop). It is lifted to stop_plan x the constant deceleration that stops at the
  stop_d_floor gap when that needs more (safety). -inf = off or not stopping."""
  if p.stop_end_a <= 0.0 or v >= p.stop_soft_v or v + rel > p.stop_lead_v:
    return -math.inf
  w = min(max((v - v_stopreq) / max(p.stop_soft_v - v_stopreq, 0.1), 0.0), 1.0)
  cap = p.stop_end_a + (p.stop_hi_a - p.stop_end_a) * w
  vc = max(-rel, 0.0)
  need = p.stop_plan * vc * vc / (2.0 * max(d - p.stop_d_floor - p.stop_lag_s * vc, 0.3))  # the room: the plant's lag eats stop_lag_s x vc
  return -max(cap, need)


def ref_shift(p: StockAccParams, v_lead: float) -> float:
  """Item 4. Extra reference distance behind a (nearly) standing lead: stop_ref_shift m for a lead at standstill, falling to 0 at the
  lead speed stop_shift_v. The car then brakes earlier and can release the brake before the stop without stopping closer."""
  if p.stop_ref_shift <= 0.0 or v_lead >= p.stop_shift_v:
    return 0.0
  return p.stop_ref_shift * (1.0 - max(v_lead, 0.0) / p.stop_shift_v)


DEADBAND_CLEAR = 0.5  # m/s^2: the dead band needs the distance control at least this far above the speed control (or no target)


REL_EASE_RAW = -0.3  # m/s^2: the law still asks for at least this much braking: the brake only eases
REL_TIME_FREE = 1.0  # s: a release with no braking asked for any more (raw >= 0, or no target) ends within this time (a design bound)


def release_rate(p: StockAccParams, areq: float, raw: float, target: bool) -> float:
  """Item 5, soft release. Upper bound on the rise rate of the request (m/s^3) while the brake is on, rounded to 0.1 like the jerk field
  it limits. areq is minus the deepest request of this brake (so a constant rate from that depth ends the release in the time below);
  inf = off or no brake. While a target is present and the law still asks for REL_EASE_RAW of braking or more (the brake only eases) the
  rate is at most max(rel_jerk, depth / rel_time). Otherwise (the lead is gone, or the law asks to accelerate) it is at most
  max(rel_jerk, depth / REL_TIME_FREE): the release of any depth ends within REL_TIME_FREE. The cap only slows the release: the brake
  stays on at least as hard as the law's ramp holds it."""
  if p.rel_jerk <= 0.0 or areq >= 0.0:
    return math.inf
  t = max(p.rel_time, REL_TIME_FREE) if target and raw < REL_EASE_RAW else REL_TIME_FREE
  return max(round(max(p.rel_jerk, -areq / t), 1), 0.1)  # never 0: the release always ends


def dead_band(p: StockAccParams, raw: float, a_speed: float, a_dist: float, target: bool) -> float:
  """Item 5, dead band of the speed control near the set speed, on the positive side only: a request of 0 to +deadband that the speed
  control gave (raw == a_speed) becomes 0 when there is no target, or when the distance control is at least DEADBAND_CLEAR above the
  speed control (a far lead that asks for nothing). Never with a target that the distance control follows or nearly follows, and a
  negative request (a brake) is never touched: braking is exactly the law's. The car is then not asked to speed up by the last half
  mile per hour below the set speed, and the request does not flip between +0.07 and -0.08 around it."""
  if p.deadband <= 0.0 or raw != a_speed or not 0.0 < raw < p.deadband:
    return raw
  if target and a_dist < a_speed + DEADBAND_CLEAR:
    return raw
  return 0.0
