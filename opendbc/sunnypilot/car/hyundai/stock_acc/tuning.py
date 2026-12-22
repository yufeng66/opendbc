"""
Tuning of the control law for the tuned controller (controller 4): gradual acceleration, early gentle braking, soft stop, smoothness.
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


def anticipation(p: StockAccParams, d: float, rel: float, v: float, ref_lead: float) -> float:
  """Item 3. Request that closes the gap to the reference distance of the lead's own speed with a constant deceleration:
  need = c^2 / (2 s), c the closing speed, s = max(d - ref_lead, ant_dmin).
  No request below ant_start, fading in up to twice that need. Returns inf when off or not closing. The caller takes min(law, this)."""
  if p.ant_k <= 0.0:
    return math.inf
  c = -rel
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


# ---- item 9: extra smoothness inside the tolerance band of a bar (law.py computes the edges; the rules are here) ----
# What the closed-loop and hard-brake runs found (untracked/stockacc_build/smooth_band): a limit on the RISE side (a cap on the positive request, a lower
# rate of rise / of a brake's release) costs no safety margin at all (the hard-stop scenes are bit-identical), because it can only keep the request lower
# than the law's: more braking, less acceleration. A limit on the FALL side delays the brake onset, and a delay of 0.1 m/s^2 for a fraction of a
# second already costs 0.4-0.6 m of the smallest gap at a 3 m/s^2 stop of the lead in the scenes that are on the edge. So the band itself has none (user
# decision of 12-20): nothing in band_weight / band_shape can lower a braking request or slow a fall of the request. Item 10 (brake_weight /
# brake_soften, below) is a separate, later decision of the same day, for bar 4 only (option "B"): it softens LIGHT braking and slows the fall of the
# request while it is light, with safety rules of its own (the network's and the anticipation's requests are never touched; nothing deeper than 1.5).
BAND_V_LO, BAND_V_HI = 7.0, 10.0          # m/s: no band below the lower speed, full above the upper one (fade between)
BAND_LEAD_V_LO, BAND_LEAD_V_HI = 2.0, 4.0  # m/s: no band behind a lead that is (nearly) standing: the stop logic owns that
BAND_AL_ON, BAND_AL_OFF = -0.4, -0.9       # m/s^2 lead acceleration: full band above the first, none below the second
BAND_Q_ON, BAND_Q_OFF = 0.4, 0.9           # closing need / braking floor: full band below the first, none above the second
BAND_Q_FLOOR = 0.5                         # m/s^2: the deceleration that the closing need is measured against
BAND_OTHER_LO, BAND_OTHER_HI = 0.03, 0.15  # m/s^2: a bound that asks for this much more braking than the law fades the band out


# ---- item 10: softer light braking at bar 4 (option "B" of untracked/stockacc_build/decel_band; numbers in decel_build/DESIGN.md) ----
BRK_BAR = 4                                # the only bar that item 10 acts on (the tune's entries for the other bars must be 0, and are not read)
BRK_LO, BRK_HI = 0.8, 1.5                  # m/s^2: the softening is in full up to the first braking level, fades out linearly to nothing at the second
BRK_JL_HI = 0.6                            # m/s^2: the fall-rate limit acts while the law's own request is lighter than this much braking
BRK_X, BRK_XF = 0.3, 0.25                  # the weight is full down to ref - BRK_X x (the lower half-width), then falls over BRK_XF x that half-width
BRK_Q_ON, BRK_Q_OFF = 2.0, 4.0             # closing need / braking floor (as BAND_Q_*, but the closing has to be much stronger to end the weight)
BRK_AL_ON, BRK_AL_OFF = -1.0, -2.0         # lead acceleration: full weight of the softening above the first, none below the second
BRK_JL_AL_ON, BRK_JL_AL_OFF = -1.5, -3.0   # the same for the weight of the fall-rate limit
BRK_ENTER_S = 2.0                          # s: the weights rise over this time and fall at once
BRK_WIRE_JL = 0.5                          # m/s^3: the lowest JerkLowerLimit sent while the fall-rate limit acts (the fall itself stays slower)
BRK_CATCH_JL = 4.0                         # m/s^3: how fast the sent request closes its lag behind the request without item 10 when a real need ends it
BRK_NEED_HOLD_S = 0.3                      # s: a need holds this long after its last true step (a flicker of the signs does not release and catch up again)


def band_value(t: tuple[float, ...], bar: int) -> float:
  """the entry of a per-bar tuple for bar 1-4; 0.0 = off (also for a tuple that is () or too short)"""
  return t[bar - 1] if t and 1 <= bar <= len(t) else 0.0


def band_on(p: StockAccParams, bar: int) -> bool:
  return any(band_value(t, bar) > 0.0 for t in (p.band_cap, p.band_ju))


def band_edges(r_lo: float, r_c: float, r_hi: float, bar: int) -> tuple[float, float]:
  """(lower, upper) edge in m of bar's band: the midpoints between this bar's reference distance r_c and the neighbours' r_lo (bar - 1) and
  r_hi (bar + 1). Bar 4 has no neighbour above: its upper edge mirrors the lower half-width; bar 1 the other way round (r_lo / r_hi may then be
  anything)."""
  lo = 0.5 * (r_lo + r_c) if bar > 1 else None
  hi = 0.5 * (r_c + r_hi) if bar < 4 else None
  if lo is None:
    lo = r_c - (hi - r_c)
  if hi is None:
    hi = r_c + (r_c - lo)
  return min(lo, r_c - 0.5), max(hi, r_c + 0.5)


def band_weight(p: StockAccParams, d: float, rel: float, v: float, al: float, urgency: float, lo: float, ref: float, hi: float,
                raw_law: float, other: float) -> float:
  """Target weight (0 to 1) of the band's limits for this step: 1 = the band acts in full. It is the lowest of the signs of a need for more:
  the distance (full inside [lo, hi], 0 band_fade x the half-width outside), the closing speed (the constant deceleration that stops the closing
  before the lower edge, against BAND_Q_FLOOR), the lead's acceleration, the ego and the lead speed, the urgency, and a bound that asks
  for more braking than the law's own request (other = the lower of the network's request and the anticipation's). Any input that is not a finite
  number (other may be +inf: no bound) gives 0.0: the band is off."""
  if not all(math.isfinite(x) for x in (d, rel, v, al, urgency, lo, ref, hi, raw_law)) or math.isnan(other) or other == -math.inf:
    return 0.0
  if d < lo:
    w = 1.0 - (lo - d) / max(p.band_fade * (ref - lo), 0.5)
  elif d > hi:
    w = 1.0 - (d - hi) / max(p.band_fade * (hi - ref), 0.5)
  else:
    w = 1.0
  c = max(-rel, 0.0)
  if c > 0.0:
    q = c * c / (2.0 * max(d - lo, 1.0)) / BAND_Q_FLOOR
    w = min(w, (BAND_Q_OFF - q) / (BAND_Q_OFF - BAND_Q_ON))
  w = min(w, (al - BAND_AL_OFF) / (BAND_AL_ON - BAND_AL_OFF))
  w = min(w, (v - BAND_V_LO) / (BAND_V_HI - BAND_V_LO))
  w = min(w, (v + rel - BAND_LEAD_V_LO) / (BAND_LEAD_V_HI - BAND_LEAD_V_LO))
  if urgency > 0.0:
    w = min(w, 1.0 - urgency / 0.05)
  if other < 0.0:
    w = min(w, 1.0 - (raw_law - other - BAND_OTHER_LO) / (BAND_OTHER_HI - BAND_OTHER_LO))
  return min(max(w, 0.0), 1.0)


def band_shape(p: StockAccParams, bar: int, w: float, raw: float) -> float:
  """The law's request inside the band, weight w: a positive request above band_cap is cut by w x the excess. Nothing else: a request at or below
  band_cap (a braking request included) is returned as it is, and the result is never above the request and never below band_cap."""
  cap = band_value(p.band_cap, bar)
  if cap > 0.0 and raw > cap:
    raw -= w * (raw - cap)
  return raw


def soft_on(p: StockAccParams, bar: int) -> bool:
  """item 10 is on for this bar: the master switch is on, the bar is 4 and one of its two values is set"""
  return p.decel_soft and bar == BRK_BAR and any(band_value(t, bar) > 0.0 for t in (p.brk_k, p.brk_jl))


def brake_weight(p: StockAccParams, d: float, rel: float, v: float, al: float, urgency: float, lo: float, ref: float, hi: float,
                 raw_law: float, other: float, al_on: float = BRK_AL_ON, al_off: float = BRK_AL_OFF) -> float:
  """Target weight (0 to 1) of item 10 for this step. The lowest of the signs of a need for more, as band_weight, with these differences: the
  distance term is full down to ref - BRK_X x the lower half-width (the car is a little closer than the reference) and falls over BRK_XF x that
  half-width below it; the closing and the lead's acceleration have to be stronger (BRK_Q_*, al_on / al_off: the softening's and the fall-rate limit's
  own thresholds); ANY urgency above 0 gives 0 (the band's weight only fades over urgency 0 to 0.05). A bound that asks for more braking than the law
  (other = the lower of the network's request and the anticipation's) fades the weight out as in band_weight. Any input that is not a finite number
  (other may be +inf: no bound) gives 0.0."""
  if not all(math.isfinite(x) for x in (d, rel, v, al, urgency, lo, ref, hi, raw_law)) or math.isnan(other) or other == -math.inf:
    return 0.0
  if urgency > 0.0:
    return 0.0
  hw = max(ref - lo, 0.5)
  d_full = ref - BRK_X * hw
  if d < d_full:
    w = 1.0 - (d_full - d) / max(BRK_XF * hw, 0.5)
  elif d > hi:
    w = 1.0 - (d - hi) / max(p.band_fade * (hi - ref), 0.5)
  else:
    w = 1.0
  c = max(-rel, 0.0)
  if c > 0.0:
    q = c * c / (2.0 * max(d - lo, 1.0)) / BAND_Q_FLOOR
    w = min(w, (BRK_Q_OFF - q) / (BRK_Q_OFF - BRK_Q_ON))
  w = min(w, (al - al_off) / (al_on - al_off))
  w = min(w, (v - BAND_V_LO) / (BAND_V_HI - BAND_V_LO))
  w = min(w, (v + rel - BAND_LEAD_V_LO) / (BAND_LEAD_V_HI - BAND_LEAD_V_LO))
  if other < 0.0:
    w = min(w, 1.0 - (raw_law - other - BAND_OTHER_LO) / (BAND_OTHER_HI - BAND_OTHER_LO))
  return min(max(w, 0.0), 1.0)


def brake_need(p: StockAccParams, bar: int, d: float, rel: float, al: float, urgency: float, lo: float, raw_law: float, other: float) -> bool:
  """A real need for braking has ended item 10 (the car then has to be where the law without it would be): the weights of every part of the item that
  is on are 0 by a sign of a need, not by the gap or the speed. The signs: any urgency, a closing speed of BRK_Q_OFF or more, a lead that brakes
  by al_off or more (BRK_AL_OFF for the softening, BRK_JL_AL_OFF for the fall-rate limit), a network request or an anticipation (other) that
  asks for BAND_OTHER_HI more braking than the law. A value that is not a finite number is a need (the weights are 0 then too)."""
  if not all(math.isfinite(x) for x in (d, rel, al, urgency, lo, raw_law)) or math.isnan(other) or other == -math.inf:
    return True
  if urgency > 0.0:
    return True
  closing = max(-rel, 0.0) > 0.0 and max(-rel, 0.0) ** 2 / (2.0 * max(d - lo, 1.0)) / BAND_Q_FLOOR >= BRK_Q_OFF
  bound = other < 0.0 and raw_law - other >= BAND_OTHER_HI
  soft = band_value(p.brk_k, bar) > 0.0
  fall = band_value(p.brk_jl, bar) > 0.0
  # the fall-rate limit acts only while the law's own request is lighter than BRK_JL_HI of braking (law.py): from there on it cannot act, whatever the
  # lead's acceleration says, and does not hold the need back (a lead that brakes hard has closed the softening's gate long before -3.0)
  fall_cannot_act = -raw_law >= BRK_JL_HI
  return (soft or fall) and (not soft or closing or bound or al <= BRK_AL_OFF) and (not fall or fall_cannot_act or closing or bound or al <= BRK_JL_AL_OFF)


def brake_soften(p: StockAccParams, bar: int, w: float, raw: float) -> float:
  """The law's own request with weight w: a braking request b = -raw lighter than BRK_HI becomes b (1 - brk_k w s(b)), s = 1 up to BRK_LO and linear to 0
  at BRK_HI. A request that is not braking, a braking of BRK_HI or more, a weight of 0 and a bar without brk_k are returned as they are; the result
  is never above 0, never deeper than the request, and monotone in it. The caller applies it to the law's request BEFORE the minimum with the network's
  bound and the anticipation, so those are never softened."""
  k = band_value(p.brk_k, bar) if p.decel_soft and bar == BRK_BAR else 0.0
  if raw >= 0.0 or w <= 0.0 or k <= 0.0:
    return raw
  b = -raw
  if b >= BRK_HI:
    return raw
  s = 1.0 if b <= BRK_LO else (BRK_HI - b) / (BRK_HI - BRK_LO)
  return -max(b * (1.0 - k * w * s), 0.0)


def fall_limit(p: StockAccParams, bar: int) -> float:
  """the rate of fall (m/s^3) that the weight of item 10 lowers jl toward: brk_jl at bar 4 while the master switch is on, else 0 (= none)"""
  return band_value(p.brk_jl, bar) if p.decel_soft and bar == BRK_BAR else 0.0


# ---- item 11: the ease of a hard brake before a stop (the study: untracked/c3x_logs_2026-12-21/analysis_smooth/design_C) ----
# m/s^2: a request this deep arms the item. The two harsh logged stops had -3.5, the deepest smooth logged stop had -2.84; stops that only just reached
# -2.5 near 4 m/s ended harder with the item (analysis_smooth/build_C/touch.txt)
HARD_EASE_ARM = 3.0
HARD_EASE_V = 8.0       # m/s: never armed at or above this speed (the study's bound: the ease of a full brake starts near 5 m/s)
HARD_EASE_LAG_S = 0.25  # s: the fitted delay plus lag of the car's brake response
HARD_EASE_PLAN = 1.3    # the deceleration kept, over the constant one that stops at the gap (the room for a car that answers late; the study's grid)
HARD_EASE_D_MIN = 4.5   # m: above stop_soft_v the brake keeps what a stop at this gap needs: it protects the tight stops
HARD_EASE_RATE = 1.2    # the highest rate of the ease, over the constant one that ends it at the StopReq speed (the study)


def hard_ease(p: StockAccParams, d: float, rel: float, v: float, areq: float, v_stopreq: float) -> tuple[float, float]:
  """Item 11, while armed (law.py): (depth, rate). depth (m/s^2, > 0): the brake may ease to a request of -depth. It is the constant deceleration that
  stops at the hard_ease_d gap, at least item 4's line (also used above stop_soft_v), at most what an ease at hard_ease_j can still take back before the
  StopReq speed; above stop_soft_v never less than a stop at HARD_EASE_D_MIN needs. rate (m/s^3, to 0.1 like the jerk field): the highest rate of
  rise of the request, hard_ease_j, or more where the speed left is too short for it."""
  vc = max(-rel, 0.0)

  def need(gap):
    return HARD_EASE_PLAN * vc * vc / (2.0 * max(d - gap - HARD_EASE_LAG_S * vc, 0.3))
  left = max(v + HARD_EASE_LAG_S * min(areq, 0.0) - v_stopreq, 0.0)  # the speed left for the ease once the car follows the request
  cap_j = math.sqrt(p.stop_end_a ** 2 + 2.0 * p.hard_ease_j * left)
  cap_0 = p.stop_end_a + (p.stop_hi_a - p.stop_end_a) * max(v - v_stopreq, 0.0) / (p.stop_soft_v - v_stopreq)
  depth = min(max(need(p.hard_ease_d), cap_0), cap_j)
  if v >= p.stop_soft_v:
    depth = max(depth, need(HARD_EASE_D_MIN))
  rate = max(p.hard_ease_j, HARD_EASE_RATE * (areq * areq - p.stop_end_a ** 2) / (2.0 * max(left, 0.2)))
  return depth, round(rate, 1)
