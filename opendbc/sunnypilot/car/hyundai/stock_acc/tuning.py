"""
Tuning of the control law for the tuned controller (controller 3): gradual acceleration, early gentle braking, soft stop.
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
  need = p.stop_plan * vc * vc / (2.0 * max(d - p.stop_d_floor, 0.3))
  return -max(cap, need)


def ref_shift(p: StockAccParams, v_lead: float) -> float:
  """Item 4. Extra reference distance behind a (nearly) standing lead: stop_ref_shift m for a lead at standstill, falling to 0 at the
  lead speed stop_shift_v. The car then brakes earlier and can release the brake before the stop without stopping closer."""
  if p.stop_ref_shift <= 0.0 or v_lead >= p.stop_shift_v:
    return 0.0
  return p.stop_ref_shift * (1.0 - max(v_lead, 0.0) / p.stop_shift_v)
