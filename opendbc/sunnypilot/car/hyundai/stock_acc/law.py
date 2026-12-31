"""
Control law of the stock-like cruise: the cruise frame's acceleration request, jerk limits, comfort bands, stop request,
target status and reference distance, as the car's own cruise unit (the ADRV) computes them.

StockAccel is a line-by-line port of the reference model of the stock-cruise control-law study, version 4
(class StockAccel there, identified from 52 stock-cruise routes; the study and its text files that are named below, such as
report.txt, are not in this repository; version 3: the raw-track input stage and the kinematic floor's threshold
NEED0; version 4: a continuous input stage and a least-squares lead acceleration; the
reference's switches back to version 3 are not in this port). Same arithmetic in the same order, in plain Python (no numpy
in the 50 Hz path):
  - _interp is numpy.interp for one value (same search, same formula, same end values);
  - _hat finds the cell with bisect_left, as numpy.searchsorted does;
  - the reference rounds aReqRaw and aReqValue with round(x, 2). When x came out of numpy arithmetic (a numpy scalar), numpy
    rounds as rint(x * 100) / 100, which differs from Python's round in rare ties. The port keeps track of that ("_np" flags) and
    rounds each value the way the reference does (on the study's 2.6 million frames no tie occurred).
The parity test (tests/test_stock_like_acc_law.py, TestLawParity) checks every output field on recorded inputs.
Not in the reference: version 5 (below), and (each off = the reference) raw_max (the mode's upper bound before the ramp),
hold_without_target and in StockLikeLaw the stand-ins for an unset set speed and for a gap level outside 1-4.

Version 5 (hard braking; user decision 12-18): in 124 hard-braking windows of the
52 stock routes version 4 began to brake at the same moment as the car's own cruise unit but reached a weaker peak (lead deceleration of
3 m/s^2 or more: -2.85 at the median, the unit -3.34; worst at gap level 1). The unit's request depends more strongly on its own
deceleration while it brakes hard than the table's single coefficient (c_axf) says. Version 5 adds, to the distance control's request,
HARD_GAIN * (ego acceleration - HARD_AXF0) while the filtered ego acceleration is below HARD_AXF0, weighted by how hard the distance
control already brakes (0 above HARD_GATE_LO, 1 below HARD_GATE_HI). It fires only in hard braking (7.7 h of engaged-with-target stock
data: the request differs by more than 0.05 m/s^2 in 0.5 % of the time, all of it inside the hard-braking windows).
The term is off while the ESP acceleration is not valid (ESP12 LONG_ACCEL_STAT / _DIAG set, or the value at or below AX_INVALID: the
first 0.4-0.5 s of 31 of the 52 routes read raw 0 = -10.23) and for HARD_AX_HOLD_S after it (a stuck -10.23 would turn the term on in
following: -2.86 m/s^2 against -0.94 of version 4). Only the term is gated: version 4's own path (c_axf * axf) is as it was.

The law, in short (the reference's own summary):
  1. Speed control: the cluster-speed error to the set speed, in steps of 0.5 mph, times a fixed gain per step
     (+0.07 m/s^2 per step below the set speed, -0.08 per step above it), capped by an acceleration limit that falls with speed.
  2. Distance control (only with a target): a lookup table of (gap error / speed, relative speed, speed) plus a lead-acceleration
     term and an ego-acceleration term; gap error = distance - reference distance of the gap policy (gap_policy()).
     Below it, a kinematic floor -K_KIN * (need - NEED0), need = closing^2 / (2 (d - S_KIN)), only where need > NEED0; it only
     matters beyond the measured range.
  3. aReqRaw = min(speed control, distance control), bounded to [A_MIN(v), A_MAX(v)]; the target counts as "followed" (status 2)
     while the distance control is the lower one.
  4. aReqValue moves toward aReqRaw at JerkUpperLimit (up) and JerkLowerLimit (down); both limits are scheduled on speed and on
     the sign / depth of aReqRaw.
  5. Stop and go: StopReq when the car is nearly stopped behind a target and the law asks to brake; aReqRaw = aReqValue = 0 while
     held; release when the law asks to move off (the lead pulls away) or on gas.
  The input stage: the law gets the raw radar track of the target (LONG_DIST, REL_SPEED); the stage delays
  them INPUT_DELAY frames and maps them onto the scale of the unit's own reported values, on which the tables were fitted:
  continuously through the centers of the reported steps (version 4).
  The lead-acceleration term uses the least-squares slope of the lead speed over the last 0.5 s (version 4).

StockLikeLaw adapts StockAccel to the mode (AccLaw interface): it runs once per sent cruise frame (50 Hz), engaged or not.
"""
import math
from abc import ABC, abstractmethod
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace

from opendbc.car.carlog import carlog
from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import Cruise, Ego
from opendbc.sunnypilot.car.hyundai.stock_acc.law_fit import FIT
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, IDENTITY_GAP_MIX, StockAccParams
from opendbc.sunnypilot.car.hyundai.stock_acc.target import STOCK_TARGET_PARAMS, Target
from opendbc.sunnypilot.car.hyundai.stock_acc import tuning as TN

# ===================== PARAMETERS (the reference's block) =====================
DT = 0.02                       # 50 Hz, the period of the ADRV's 0x420 frames
LAUNCH_STAND_V = 0.5            # m/s: a climb that begins below this speed is a launch from a stop (accel_launch_v)
LAUNCH_FALL = 0.02              # m/s^2: the request is falling (the launch ends) when the target is this far below it
NEED_HOLD_N = round(TN.BRK_NEED_HOLD_S / DT)  # steps
LAG_EPS = 0.005                 # m/s^2: item 10's lag (the sent request above or below the one it follows) smaller than this is none
LIFT_HYST = 0.1                 # m/s^2: a running lift-off holds while the need is below accel_liftoff_need - this (no flip-flop at the threshold)

# --- speed control (no target, or target farther than the speed control wants): measured in speed_law section of report.txt
SPEED_STEP_MPH = 0.5            # the unit's speed error is counted in steps of 0.5 mph of the cluster speed (CLU11 Vanz)
K_POS_STEP = 0.07               # m/s^2 per step below the set speed (profile A, 62 % of engaged time); profile B: 0.0625 below
K_POS_STEP_B = (0.0625, 0.055)  #   55 mph and 0.055 above (a hidden per-engagement state of the unit, not on the bus)
K_NEG_STEP = 0.08               # m/s^2 per step above the set speed (all routes)
SPEED_NEG_MIN = -0.70           # the speed control never asks below -0.70 (overspeed, no target)

# fitted tables: law_fit.py (FIT)

# --- gap policy scale per level (1.0 = the stock unit; the adjustable following time goes here later)
GAP_SCALE = {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}

# --- kinematic floor of the distance control (extrapolation beyond the data; see report.txt, limits)
K_KIN = 1.3                     # the stock request was at least 1.3-1.6 x the constant deceleration needed (p10) at need 0.3-1.8
S_KIN = 4.0                     # m, standstill margin of that need
# NEED0, m/s^2: the floor starts above this need. Version 2 had no threshold: then ANY closing speed (even the reported -0.09 m/s)
# capped the request at -0.0001, i.e. no acceleration toward a far target. The unit has no such rule (rawinput.txt, table 1);
# set NEED0 = 0.0 for the version-2 behavior.
NEED0 = 0.3
# --- hard braking (version 5): the ego-acceleration feedback of the distance control grows when the car brakes hard. Fitted on
#     the routes of one half and checked on the other.
HARD_AXF0 = -1.5                # m/s^2: the term starts below this (filtered) ego acceleration
HARD_GAIN = 0.5                 # extra request per m/s^2 below HARD_AXF0 (the table's own term is c_axf = 0.095 per m/s^2, all the time)
HARD_GATE_LO = -0.5             # the term is weighted by the distance control's own request: 0 above this value ...
HARD_GATE_HI = -1.5             # ... 1 below this one, linear in between
AX_INVALID = -10.0              # m/s^2: ESP12 LONG_ACCEL at or below this is the decode of raw 0 (-10.23), a value the sensor marks invalid
HARD_AX_HOLD_S = 1.0            # s: the v5 term stays off this long after the ESP acceleration is valid again (axf is a 0.3 s low-pass)
# --- braking floor
A_FLOOR_V = (0.0, 12.0, 20.0, 40.0)    # the unit's deepest aReqRaw in 9.5 h: -4.30 at 11.6 m/s; below -3.5 only 3.5 s in 12 runs, all at
A_FLOOR = (-4.3, -4.3, -3.55, -3.55)    #   6-12 m/s. Above 12 m/s nothing below -3.5 was seen: the -3.55 there is NOT measured
A_FLOOR_PANDA = -3.5            # the safety limit of the car code
# --- stop and go (stop_go section of report.txt)
V_STOPREQ = 0.85                # m/s: StopReq is set below this speed when the law asks to brake (onsets at 0.46-0.83 m/s)
RESTART_A = 0.05                # m/s^2: the hold ends when the law asks for more than this (lead pulled away)
STOP_D = 8.0                    # m: StopReq needs a target closer than this
# item 12 (unit_stop, not in the reference): the unit's own rule, fitted on its 38 complete stops of the logs (12-30). It sets StopReq when, on top of the
#   speed and the braking request above, its reported gap is at most 4.1 m and the car ahead is slower than 0.25 m/s: 35 of 38 within 0.2 s, 30 within 0.1 s.
UNIT_STOP_D = 4.15              # m, on the law's scale: the center of the reported 0.1 m step 4.1 is 4.1, so 4.15 is its upper edge
UNIT_STOP_LEAD_V = 0.25         # m/s
UNIT_STOP_STAND_V = 0.1         # m/s: the car stands farther back (another request than the law's stopped it): the hold is set as without the rule
# hold_watch (not in the reference): the limits of HoldWatch, from the logged holds (its docstring)
WATCH_STAND_V = UNIT_STOP_STAND_V  # m/s: at or above this speed the car is not at rest
WATCH_REST_V = 0.05             # m/s: a held car reads at most this after its halt (highest logged reading 0.048; at most 0.026 from 2 s later on)
WATCH_STAND_N = 15              # frames (0.3 s): after a failed hold the car must read at most WATCH_REST_V this long before StopReq comes back
WATCH_READ_N = 3                # frames (0.06 s): every rule needs this many readings in a row (one wrong reading must not end StopReq)
WATCH_RISE = 0.05               # m/s: the speed is this far above its lowest value since StopReq: the car rolls off
WATCH_RISE_NEAR = 0.2           # m/s: ... behind a car ahead, before the car has stood
WATCH_SLOW_N = 15               # frames (0.3 s): over this time ...
WATCH_SLOW_DV = 0.06            # m/s: ... the speed fell by less than this (0.2 m/s^2): the car does not slow
WATCH_SLOW_V = 0.15             # m/s: ... counted above this speed only (just before the halt every hold slows less)
WATCH_GRACE_N = 40              # frames (0.8 s): ... and not before this time after StopReq
WATCH_LONG_N = 150              # frames (3 s): the car still rolls this long after StopReq
WATCH_CREEP_V = 0.15            # m/s: the car creeps between WATCH_REST_V and this speed (WATCH_SLOW_V, where the other rules begin) ...
WATCH_CREEP_N = 50              # frames (1 s): ... this long without a break ...
WATCH_CREEP_FROM_N = 125        # frames (2.5 s): ... counted from this time after StopReq on
WATCH_GAP = 3.0                 # m: the car ahead is closer than this (the radar's distance)
WATCH_TRAVEL = 1.5              # m: the car rolled this far after StopReq
WATCH_BRAKE = 0.5               # m/s^2: the least braking of the request after the watch ended StopReq
WATCH_JL = 2.0                  # m/s^3: the least lower jerk limit of that request
# copy_go (not in the reference): the limits of CopyGo
GO_MAX_D = 20.0                 # m: the car ahead is nearer than this (the radar's distance)
GO_MOVED_V = 0.3                # m/s: the car ahead moves off: it is faster than this ...
GO_MOVED_D = 0.5                # m: ... or the gap is this much above its lowest value in this hold
GO_JUMP_D = 0.5                 # m: a gap that changes by more than this in one step belongs to another object. Fitted on 426 s of logged stop holds (12-30):
#                                 on one track a step is at most 0.15 m; the two jumps between tracks were 1.0 and 1.2 m
GO_LOST_N = round(STOCK_TARGET_PARAMS['RS_T'] / DT)  # frames (1.0 s, the selector's carry-over): no target for longer than this: the car of the hold is gone
GO_CONFIRM_N = 5                # frames (0.1 s): the law's own request is above RESTART_A this long before a go
GO_TIMEOUT_N = 50               # frames (1.0 s): the planner must have left its stopping state after this much time of a go
# --- input stage: turns the raw radar track of the target into the values the unit reports, which the law was
#     fitted on (relmap.txt / rawinput.txt). The unit's relative speed is the track's REL_SPEED cut toward zero to 0.1 m/s (code =
#     164 + trunc(10 x REL_SPEED); the opendbc scale 0.1025 / offset -16.8 then decodes it; the law's tables use that decoding);
#     its distance is close to LONG_DIST - 0.05 m cut down to 0.1 m; both 0.08 s after the radar cycle.
#     Emulation on 26 routes: relative-speed code exact 90 %, within one step 99.5 %; distance exact 52 %, within 0.1 m 85 %
#     (the unit seems to smooth the distance a little; 0.1 m does not matter to the law).
INPUT_DELAY = 4                 # frames (0.08 s) between the radar cycle and the unit's report
REL_CODE_ZERO = 164             # code of relative speed 0 in 0x389
REL_SCALE, REL_OFFSET = 0.1025, -16.8   # the decoding the law's tables were fitted with (opendbc)
DIST_OFFSET = 0.05              # m
# The unit's request does NOT step when its reported relative speed or distance steps (smooth.txt: at a single code flip of the
#   reported relative speed the unit's aReqRaw moves +0.010 at once and then keeps the slope it had before). So the unit's law
#   runs on finer values than it reports: the stage keeps the raw track continuous and maps it onto the scale the tables were
#   fitted on (the center of each reported step).
# --- inputs
TARGET_JUMP = 3.0               # m: a distance jump against rel*dt larger than this is a new target (resets the lead filter)
AL_WINDOW = 25                  # frames (0.5 s): lead acceleration = slope of the lead speed over this window
# lead acceleration = least-squares slope over the window's AL_WINDOW + 1 points (much less noise than the end-point difference
#   of version 3, smooth.txt)
AXF_TAU = 0.3                   # s: low-pass of the ego acceleration
# ===============================================================================

NO_TARGET_REF = 204.6  # m, the reference distance the unit sends without a target (0x421 ObjDist_Ref)


def _prep(fit):
  """tables as float lists (the reference: numpy arrays); G as nested lists [ix][ir][iv]"""
  def conv(v):
    return [conv(x) for x in v] if isinstance(v, list) else float(v)
  return {k: (conv(v) if isinstance(v, list) else v) for k, v in fit.items()}


_FIT = _prep(FIT)


def _interp(x, xp, fp):
  """numpy.interp(x, xp, fp) for one x, to the last bit (numpy/_core/src/multiarray/compiled_base.c, arr_interp)"""
  if x != x:
    return x
  if x < xp[0]:
    return fp[0]
  if x > xp[-1] or x == xp[-1]:
    return fp[-1]
  j = bisect_right(xp, x) - 1  # xp[j] <= x < xp[j + 1]
  if xp[j] == x:
    return fp[j]
  slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j])
  r = slope * (x - xp[j]) + fp[j]
  if r != r:
    r = slope * (x - xp[j + 1]) + fp[j + 1]
    if r != r and fp[j] == fp[j + 1]:
      r = fp[j]
  return r


def _hat(x, kn):
  """index and weight of x in the knot list kn (clamped)"""
  x = min(max(x, kn[0]), kn[-1])
  j = bisect_left(kn, x) - 1
  j = min(max(j, 0), len(kn) - 2)
  return j, (x - kn[j]) / (kn[j + 1] - kn[j])


def _urgent_jl(jl, raw, areq, urgency, jl_urgent):
  """item 8, urgent braking: the lower jerk limit of a request that falls below 0 (the table's jl, raised toward jl_urgent by the urgency u in
  (0, 1]: jl + u x (jl_urgent - jl), to 0.1 like the field). Unchanged for a request that does not fall below 0 and where the table is higher."""
  if raw < 0.0 and raw < areq and jl_urgent > jl:
    return round(jl + urgency * (jl_urgent - jl), 1)
  return jl


# min / max of two values that also return the "numpy scalar" flag of the value chosen (Python's min keeps the first value
# unless the second is smaller, max unless the second is larger)
def _min(a, a_np, b, b_np):
  return (b, b_np) if b < a else (a, a_np)


def _max(a, a_np, b, b_np):
  return (b, b_np) if b > a else (a, a_np)


def _round2(x, x_np):
  """round(x, 2) of the reference: numpy's rounding for a numpy scalar, Python's otherwise"""
  return round(x * 100.0) / 100.0 if x_np else round(x, 2)


def gap_policy(v, level, profile3='rise', fit=None):
  """reference (desired) distance in m for speed v (m/s) and gap level 1-4, as the unit sends it in 0x421 ObjDist_Ref.
  Level 3 has two profiles: 'flat' (about 1.98 s at every speed) while level 3 is still the level the car started with, and
  'rise' (1.6 s in town rising to 2.16 s at 28 m/s) once the driver has changed the gap level in this drive (StockAccel tracks it).
  GAP_SCALE multiplies the speed-dependent part.
  Level 4 (bar 4) rests on 0.17 h of the car's own data, up to 20 m/s (ref4_vmax): 2.7 s at 25 mph rising to 3.0 s at 45 mph; above that the
  table holds the time gap at 3.0 s (not measured there). openpilot sends bar 4 in the stock-like cruise only (distance_bar.py in selfdrived)."""
  f = fit or _FIT
  key = 'ref%d' % level if level != 3 else ('ref3' if profile3 == 'rise' else 'ref3flat')
  kn = f['ref_v']
  tab = f[key]
  s0 = tab[0]
  ref = _interp(v, kn, tab)
  return s0 + GAP_SCALE.get(level, 1.0) * (ref - s0)


def gap_policy_mix(v, weights, profile3='rise', fit=None):
  """reference distance of a mixed gap level: the weights (over the stock levels 1-4) times gap_policy of each stock level"""
  return sum(w * gap_policy(v, j + 1, profile3, fit) for j, w in enumerate(weights) if w)


def _speed_law(vclu_mph, vset_mph, v, profile, f):
  e = vset_mph - vclu_mph
  if e > 0:
    n = float(math.ceil(e / SPEED_STEP_MPH - 1e-9))
    k = K_POS_STEP if profile == 'A' else (K_POS_STEP_B[0] if vset_mph < 55 else K_POS_STEP_B[1])
    return _min(k * n, True, _interp(v, f['amax_v'], f['amax']), False)
  n = float(math.floor(-e / SPEED_STEP_MPH + 1e-9))
  return _max(-K_NEG_STEP * n, True, SPEED_NEG_MIN, False)


def speed_law(vclu_mph, vset_mph, v, profile='A', fit=None):
  """speed control: cluster-speed error to the set speed counted in 0.5 mph steps"""
  return _speed_law(vclu_mph, vset_mph, v, profile, fit or _FIT)[0]


def _distance_law(d, rel, v, ref, al, axf, f, hard=False):
  x = (d - ref) / max(v, 5.0)
  kx, kr, kv = f['g_x'], f['g_r'], f['g_v']
  G = f['G']                               # nested lists [ix][ir][iv]
  jx, wx = _hat(x, kx)
  jr, wr = _hat(rel, kr)
  jv, wv = _hat(v, kv)
  a = 0.0
  for dx, fx in ((0, 1 - wx), (1, wx)):
    for dr, fr in ((0, 1 - wr), (1, wr)):
      for dv, fv in ((0, 1 - wv), (1, wv)):
        w = fx * fr * fv
        if w:
          a += w * G[jx + dx][jr + dr][jv + dv]
  a += _interp(al, f['a_al'], f['A_al']) + f['c_axf'] * axf
  a_np = True  # the reference's table entries are numpy scalars
  c = max(-rel, 0.0)
  if c > 0:
    need = c * c / (2.0 * max(d - S_KIN, 0.5))
    if need > NEED0:
      a, a_np = _min(a, a_np, -K_KIN * (need - NEED0), False)
  if hard and axf < HARD_AXF0:
    # version 5: more request per m/s^2 of ego deceleration below HARD_AXF0, weighted by how hard the control already brakes
    w = (HARD_GATE_LO - a) / (HARD_GATE_LO - HARD_GATE_HI)
    if w > 0.0:
      a += min(w, 1.0) * HARD_GAIN * (axf - HARD_AXF0)
  return a, a_np


def distance_law(d, rel, v, ref, al, axf, fit=None, hard=False):
  """distance control: table G(x = gap error / max(v, 5), rel, v) + A(lead accel) + c * filtered ego accel, then the kinematic floor, then
  (hard = version 5) the hard-braking term"""
  return _distance_law(d, rel, v, ref, al, axf, fit or _FIT, hard)[0]


class HoldWatch:
  """hold_watch: does the car come to rest after StopReq, and does it stay there? The car's brake controller has to hold the car then: the law sends
  request 0. In route 0000024f it did not (4 stops with no car ahead: it rolled on at 0.5 m/s, or stood and crept off), and no later request got through.

  When the hold fails, update() returns True until the car stands (at most 0.05 m/s for 0.3 s). Meanwhile the law sends no StopReq and brakes: its
  request as without the hold (the law's own behind a target, the planner's bound in its stopping state), at least WATCH_BRAKE. At the standstill StopReq
  comes back and the watch starts again. The law's own rules for the end of a hold (gas, the car ahead or the planner moves off) act as without the watch.

  The hold has failed, with no car ahead within STOP_D, when one of these is true at or above WATCH_STAND_V:
    - the speed is more than 0.05 m/s above its lowest value since StopReq;
    - from 0.8 s after StopReq on, above 0.15 m/s: it fell by less than 0.06 m/s in the last 0.3 s;
    - the car still rolls 3 s after StopReq.
  Each rule needs three readings in a row (0.06 s). With and without a car ahead the hold has also failed when, from 2.5 s after StopReq on, the speed is
  between 0.05 and 0.15 m/s for 1 s without a break (a creep). After a first failure it is 1 s at any time after StopReq.
  Behind a car (within STOP_D), until the hold has failed once, a light hold is normal (the car's own unit: it slows by 0 to 0.2 m/s^2 for a
  second or more, once the speed rose from 0.19 to 0.30 m/s). There it has failed when
    - the car stood (0.05 m/s or less) and the speed is more than 0.05 m/s above the lowest value;
    - the speed is more than 0.2 m/s above the lowest value;
    - the first or second rule above is true and the gap is below 3 m;
    - the car rolled more than 1.5 m since StopReq.
  The data (12-30). 51 flags of our frames that held: slowest slowing after 0.8 s 0.36 m/s^2, rise 0.00, below 0.1 m/s after 2.0 s at most, travel at most
  1.01 m. The unit's 48 flags: rise at most 0.13 (0.01 after the halt), travel at most 1.11 m, smallest gap 3.1 m. Time without a break between 0.05 and
  0.15 m/s: ours at most 0.72 s, the unit's at most 0.86 s; from 2.5 s after StopReq on: ours 0, the unit's at most 0.60 s. (Above 0.05 m/s without the
  upper limit one slow hold of the unit has 1.40 s there.) The four that failed: 0.15 m/s^2 and less
  at 0.8 s (two), a rise of 0.11 and 0.78 after the halt (two)."""

  def __init__(self):
    self.reset()

  def reset(self) -> None:
    """a new hold"""
    self.again = False    # this hold failed before: behind a car the rules without one act too
    self._start()

  def _start(self) -> None:
    self.failed = False
    self.roll = self.up = self.up_near = self.slow = 0  # readings in a row: at or above WATCH_STAND_V; and with a rise, a rise of WATCH_RISE_NEAR, no slowing
    self.creep = 0        # frames in a row between WATCH_REST_V and WATCH_CREEP_V
    self.stand = 0        # frames in a row at rest, while the law brakes
    self.n = 0            # frames since StopReq
    self.travel = 0.0     # m since StopReq
    self.low = math.inf   # the lowest speed since StopReq
    self.hist = []        # the last WATCH_SLOW_N + 1 speeds

  def update(self, hold: bool, v: float, gap: float) -> bool:
    """Once per law step. hold: the law holds the car since the last step and nothing ends it (no gas, engaged). v: the speed. gap: the distance to the car
    ahead, inf = none. Returns True while the law must brake instead of StopReq."""
    if not hold:
      if self.n:
        self.reset()
      return False
    if self.failed:
      self.stand = self.stand + 1 if v <= WATCH_REST_V else 0
      if self.stand < WATCH_STAND_N:
        return True
      self._start()
    self.n += 1
    self.travel += v * DT
    self.hist.append(v)
    if len(self.hist) > WATCH_SLOW_N + 1:
      self.hist.pop(0)
    rise = v - self.low if self.n > 1 else 0.0
    stood = self.low <= WATCH_REST_V
    self.low = min(self.low, v)
    self.roll = self.roll + 1 if v >= WATCH_STAND_V else 0
    self.up = self.up + 1 if self.roll and rise > WATCH_RISE else 0
    self.up_near = self.up_near + 1 if self.roll and rise > WATCH_RISE_NEAR else 0
    self.slow = self.slow + 1 if v > WATCH_SLOW_V and self.hist[0] - v < WATCH_SLOW_DV else 0
    self.creep = self.creep + 1 if WATCH_REST_V < v <= WATCH_CREEP_V and (self.again or self.n > WATCH_CREEP_FROM_N) else 0
    creeps = self.creep >= WATCH_CREEP_N
    if self.roll < WATCH_READ_N and not creeps:
      return False
    rises = self.up >= WATCH_READ_N
    slow = self.n >= WATCH_GRACE_N and self.slow >= WATCH_READ_N
    if creeps:
      why = "creeps"
    elif gap >= STOP_D or self.again:
      why = "rises" if rises else "does not slow" if slow else "still rolls" if self.n >= WATCH_LONG_N else None
    elif (rises if stood else self.up_near >= WATCH_READ_N):
      why = "rises"
    elif gap < WATCH_GAP and (rises or slow):
      why = "gap"
    else:
      why = "travel" if self.travel > WATCH_TRAVEL else None
    if why is None:
      return False
    self.failed = self.again = True
    carlog.info({"event": "stock-like cruise hold watch", "why": why, "v": round(v, 2), "s_after_stopreq": round(self.n * DT, 2),
                 "travel": round(self.travel, 2), "gap": round(gap, 1) if gap < math.inf else None})
    return True


class CopyGo:
  """copy_go: the law may end a stop hold behind a car although the planner still reports a stop (user decision of 12-30). Without it the driving model
  alone decides the go: while it hesitates (it asks for less than 0.1 m/s^2), the car stands, although the law's own request is to follow.

  A go starts when the law holds the car behind a target (not a hold that the planner's stopping state set without one), the planner is in its stopping
  state, the target is nearer than GO_MAX_D, it moves off (GO_MOVED_V, or GO_MOVED_D once in this hold) and the law's own request was above RESTART_A, all
  for GO_CONFIRM_N frames. (The request alone is no sign of a go: behind a standing car it is above RESTART_A at every gap of more than about 4.5 m, so
  the car would start again right after most stops, and use up the time of the go before the car ahead moves.) During the go the planner's stopping
  state and its request do not count (update() returns True); every other bound stays. The planner sees the start in the sent request and leaves its
  stopping state (stock_acc_model_gate.py): then the go is over and its request is the bound again.
  GO_MOVED_D compares the gaps of one target only: the lowest gap and the growth start again after a step without a target, with another track id and
  when the gap jumps by more than GO_JUMP_D. When there was no target for more than GO_LOST_N frames of a hold, the car that it was set behind is gone:
  no go in this stop, whatever appears later.
  If the planner does not follow, the go ends after GO_TIMEOUT_N frames, the car is held again and there is no new go in this stop. The go also ends, with
  the hold, when one of its conditions ends (the target, the request, or allowed: no forced deceleration, no urgency, fresh inputs, a hold that did not
  fail), and when another target takes the place of the first one and does not move off (GO_MOVED_V). The time counts over all goes of a stop, so a target
  that comes and goes cannot make the car creep. The planner out of its stopping state or the accelerator clears the time and the lock."""

  def __init__(self):
    self.on = False
    self.locked = False  # the planner did not follow in this stop, or the car of the hold is gone
    self.confirm = 0     # frames in a row with every condition for a go
    self.n = 0           # frames of go in this stop
    self.low = math.inf  # the smallest gap in this hold
    self.moved = False   # the gap grew by GO_MOVED_D in this hold
    self.gap = math.inf  # the last step's gap and track id
    self.track_id = -1
    self.lost = 0        # frames in a row of this hold without a target
    self.start: dict = {}

  def reset(self, why: str = "reset") -> None:
    if self.on:
      self._end(why, math.nan)
    self.locked = False
    self.confirm = 0
    self.n = 0
    self.low = math.inf
    self.moved = False
    self.gap = math.inf
    self.lost = 0

  def _end(self, why: str, v: float) -> None:
    self.on = False
    carlog.info({"event": "stock-like cruise copy go", **self.start, "ended": why, "seconds": round(self.n * DT, 2), "v_ego": round(v, 2) if v == v else None})

  def update(self, *, engaged: bool, hold: bool, net_stop: bool, allowed: bool, gas: bool, gap: float, track_id: int, v_lead: float, v: float,
             req: float) -> bool:
    """Once per law step. hold: the law holds the car behind a target. gap: the distance to the target (inf = none), track_id: its track. req: the law's own
    request, without the planner's bound, of the step before. Returns True while the planner's stop does not count."""
    if gas or not net_stop or not engaged:
      self.reset("accelerator" if gas else "planner follows" if engaged else "disengaged")
      return False
    same = track_id == self.track_id and abs(gap - self.gap) <= GO_JUMP_D  # (False without a target now or in the step before)
    self.gap, self.track_id = gap, track_id
    if not same:
      self.low, self.moved = math.inf, False
    self.lost = self.lost + 1 if (hold or self.on) and gap == math.inf else 0
    want = allowed and gap < GO_MAX_D and req > RESTART_A
    if self.on:
      if want and self.n < GO_TIMEOUT_N and (same or v_lead > GO_MOVED_V):
        self.n += 1
        return True
      self.locked = self.n >= GO_TIMEOUT_N
      self._end("planner did not follow" if want and self.locked else "another target" if want else "not allowed" if not allowed else
                "target" if not gap < GO_MAX_D else "request", v)
      self.confirm = 0
      return False
    self.locked = self.locked or self.lost > GO_LOST_N
    if hold:
      self.low = min(self.low, gap)
      self.moved = self.moved or self.low + GO_MOVED_D <= gap < math.inf
    else:
      self.low, self.moved = math.inf, False
    self.confirm = self.confirm + 1 if want and hold and not self.locked and (self.moved or v_lead > GO_MOVED_V) else 0
    if self.confirm < GO_CONFIRM_N:
      return False
    self.on = True
    self.n += 1
    self.start = {"gap": round(gap, 1), "v_lead": round(v_lead, 2), "request": round(req, 2)}
    return True


class StockAccel:
  """Call update() once per 50 Hz frame. Returns a dict with every field of 0x420 plus stopreq, status and ref."""

  def __init__(self, speed_profile='A', gap3_profile='auto', hold_without_target=False, gap_mix=None, tune=None):
    """create once per drive (ignition cycle): the level-3 profile depends on whether the gap level was changed in this drive.
    gap3_profile: 'auto' (that rule), or 'rise' / 'flat' to force one.
    d / rel passed to update() are the raw radar track of the target (LONG_DIST, REL_SPEED of the latest radar cycle, held
      between cycles); the input stage turns them into the unit's reported values.
    hold_without_target (not in the reference; False = the reference): the stop hold also stays while there is no target; it
      ends on gas, or when a target is present and the law asks to move off (StockAccParams.hold_without_target).
    gap_mix (not in the reference; None = the reference): 4 rows of weights over the stock levels 1-4; the reference distance of
      level i is the weighted sum of the stock levels' reference distances (StockAccParams.gap_mix)."""
    self.f = _FIT
    self.hold_without_target = hold_without_target
    self.speed_profile = speed_profile
    self.gap3_profile = gap3_profile
    self.gap_mix = gap_mix
    self.tune = tune  # StockAccParams of the tuned controller (tuning.py), None = the reference
    self.ax_bad_left = 0                      # version 5: frames left that the term stays off after an invalid ESP acceleration (kept over reset())
    self.gap_changed = False                  # the driver changed the gap level in this drive (kept over reset())
    self.prev_gap = 0
    self.reset()

  def reset(self):
    self.areq = 0.0
    self.areq_np = False
    self.axf = 0.0
    self.vl_hist = []
    self.prev_d = None
    self.stopreq = False
    self.net_hold = False                     # item 6: the stop hold was set by the planner's stopping state (net_stop), not by a target
    self.engaged_prev = False
    self.rbuf = []                            # input stage: the last INPUT_DELAY + 1 raw (d, rel) of the current target
    self.jr = 0.0                             # tuning: jerk of the rising ramp (S curve)
    self.lift = False                         # tuning: the lift-off (accel_liftoff_s) is in force at this step
    self.lift_rate = 0.0                      # tuning: its fall rate, m/s^3
    self.lift_n = 0                           # tuning: frames in a row that the lift-off's need has held (before it starts)
    self.lift_need = math.inf                 # tuning: the law's own demand of the last step (min of its request, the net bound, the mode's bound)
    self.rising_prev = False                  # tuning: the last step was a rise of the request (raw above it)
    self.launch = False                       # tuning: this climb began at a standstill (accel_launch_v): exempt from accel_start_jerk
    self.ant_active = False                   # tuning: the anticipation is the lower request
    self.rel_peak = 0.0                       # tuning: the deepest request of the brake that is on (0 when the request is not negative)
    self.band_w = 0.0                         # tuning item 9: the weight of the tolerance band's limits (0 = off, 1 = in full)
    self.brk_w = 0.0                          # tuning item 10: the weight of the softer light braking (0 = off, 1 = in full)
    self.brkjl_w = 0.0                        # tuning item 10: the weight of the lower rate of fall while the braking is light
    self.brk_soft = False                     # tuning item 10: it acts at this step (a weight above 0)
    self.brk_need = False                     # tuning item 10: a real need for braking ends it (urgency, a closing or braking lead, a binding bound)
    self.brk_fall = False                     # tuning item 10: its lower rate of fall acted on the lower jerk limit of this step
    self.hard_armed = False                   # tuning item 11: a hard brake behind a standing target is on (the ease before the stop acts)
    self.near_stop = False                    # item 12: the copy would hold already, the unit's rule still waits for a smaller gap
    self.req = 0.0                            # copy_go: the request that the rules of the stop hold saw in the last step

  def _input_stage(self, target, d, rel):
    """raw track -> the unit's (d, rel) on the scale of the fitted tables: delay INPUT_DELAY frames, then continuous through the
    centers of the unit's reported steps"""
    if not target:
      self.rbuf = []
      return d, rel
    if self.rbuf and abs(d - self.rbuf[-1][0]) > TARGET_JUMP + abs(rel) * DT * 3:
      self.rbuf = []                          # another object: start again (no older values of it)
    self.rbuf.append((d, rel))
    if len(self.rbuf) > INPUT_DELAY + 1:
      self.rbuf.pop(0)
    d0, r0 = self.rbuf[0]
    # continuous code through the centers of the reported steps: code 164 is centered on 0, code 164 + n (n >= 1) on 0.1 n + 0.05
    if abs(r0) < 0.15:
      c = r0 * (10.0 / 1.5)
    elif r0 > 0:
      c = r0 * 10.0 - 0.5
    else:
      c = r0 * 10.0 + 0.5
    rel_u = (REL_CODE_ZERO + c) * REL_SCALE + REL_OFFSET
    d_u = d0 - DIST_OFFSET - 0.05  # the center of the reported 0.1 m step
    return d_u, rel_u

  # ---- schedules of the jerk limits and comfort bands (fitted tables, speed in m/s)
  def _jerks(self, raw, v, followed):
    f = self.f
    if raw >= 0:
      ju = _interp(v, f['jk_v'], f['ju_pos_f'] if followed else f['ju_pos_n'])
    else:
      ju = _interp(v, f['jk_v'], f['ju_neg'])
    if raw > 0:
      jl = _interp(v, f['jk_v'], f['jl_pos'])
    else:
      jl = _interp(raw, f['jl_neg_raw'], f['jl_neg'])
    return round(ju, 1), round(jl, 1)

  def update(self, engaged, v, vclu_mph, ax, vset_mph, gap_level, target, d, rel, gas=False, raw_max=math.inf, ax_valid=True, net_stop=False,
             net_max=math.inf, urgency=0.0, no_hold=False):
    """engaged: cruise active (ACCMode 1 or 2); v: mean rear wheel speed m/s; vclu_mph: CLU11 Vanz; ax: ESP12 LONG_ACCEL m/s^2;
    vset_mph: set speed; gap_level 1-4; target: a target is present; d (m), rel (m/s, lead minus ego): the target - the
    raw radar track's LONG_DIST and REL_SPEED of the latest radar cycle (call at 50 Hz, hold the cycle's values between cycles);
    gas: driver presses the accelerator.
    raw_max (not in the reference; inf = the reference): an upper bound on aReqRaw that the ramp sees, set by the mode
    (shaping.raw_upper_bound: the car's limit, no positive request while the radar is stale, openpilot's request during a
    forced deceleration), so aReqValue moves to the bounded value at the jerk limits.
    ax_valid (not in the reference; True = the reference): the ESP12 acceleration is valid (LONG_ACCEL_STAT / _DIAG clear); False, or ax at
    or below AX_INVALID, switches the version 5 term off until HARD_AX_HOLD_S after the value is valid again. The rest of the law is not
    touched (ax goes into the filter as before).
    net_max (not in the reference; inf = the reference): item 6's bound, openpilot's request. It is a
    minimum with the law's request BEFORE item 4's soft-stop floor (the result is max(min(request, net_max), floor), still not above the
    request without the bound, max(request, floor)), so the soft stop's ease before a hold is kept; raw_max is applied after the floor.
    net_stop (not in the reference; False = the reference): the planner is in its stopping state (item 6, StockAccParams.net_stop_hold).
    With no target, below the StopReq speed and a request below 0 it sets the stop hold; that hold ends on gas, or when net_stop is False
    and the request is above RESTART_A. A hold set by a target ends by the target rule as before.
    urgency (not in the reference; 0 = the reference): item 8, urgent braking (StockAccParams.urgent, Stock+Model): 0 to 1, from the planner. While it
    is above 0 and the request falls below 0, the lower jerk limit is the table's raised toward urgent_jl by it. Not used without tn.urgent.
    no_hold (not in the reference; False = the reference): the car's hold failed (HoldWatch). The stop hold stays as the law's state and ends by the
    same rules, but no StopReq is sent and the request brakes: raw, at most -WATCH_BRAKE."""
    f = self.f
    d, rel = self._input_stage(target, d, rel)
    self.axf += (ax - self.axf) * (DT / AXF_TAU)
    if ax_valid and ax > AX_INVALID:
      if self.ax_bad_left:
        self.ax_bad_left -= 1
    else:
      self.ax_bad_left = int(round(HARD_AX_HOLD_S / DT))
    # lead acceleration: slope of the lead speed over the last AL_WINDOW frames of the same target
    if target:
      if self.prev_d is None or abs(d - self.prev_d - rel * DT) > TARGET_JUMP:
        self.vl_hist = []
      self.vl_hist.append(v + rel)
      if len(self.vl_hist) > AL_WINDOW + 1:
        self.vl_hist.pop(0)
      self.prev_d = d
    else:
      self.vl_hist = []
      self.prev_d = None
    al = 0.0
    if len(self.vl_hist) == AL_WINDOW + 1:
      mid = AL_WINDOW / 2.0
      num = 0.0
      den = 0.0
      for j in range(AL_WINDOW + 1):
        num += (j - mid) * self.vl_hist[j]
        den += (j - mid) * (j - mid)
      al = num / (den * DT)

    if gap_level and self.prev_gap and gap_level != self.prev_gap:
      self.gap_changed = True
    if gap_level:
      self.prev_gap = gap_level
    p3 = self.gap3_profile if self.gap3_profile != 'auto' else ('rise' if self.gap_changed else 'flat')
    if not target:
      ref = NO_TARGET_REF
    elif self.gap_mix is None or not 1 <= gap_level <= 4:
      ref = gap_policy(v, gap_level, p3, f)
    else:
      ref = gap_policy_mix(v, self.gap_mix[int(gap_level) - 1], p3, f)
    tn = self.tune
    if tn is not None and target and tn.stop_ref_shift > 0.0:
      ref += TN.ref_shift(tn, v + rel)
    a_s, s_np = _speed_law(vclu_mph, vset_mph, v, self.speed_profile, f)
    a_d, d_np = _distance_law(d, rel, v, ref, al, self.axf, f, not self.ax_bad_left) if target else (9.9, False)
    followed = target and a_d < a_s
    raw, raw_np = _min(a_s, s_np, a_d, d_np)
    floor = _interp(v, A_FLOOR_V, A_FLOOR)
    floor = max(floor, A_FLOOR_PANDA)
    raw, raw_np = _max(raw, raw_np, floor, False)
    raw, raw_np = _min(raw, raw_np, _interp(v, f['amax_v'], f['amax']), False)
    self.ant_active = False
    soft_stop = False  # item 4's floor is in force: the car comes to a stop behind a standing target
    a_ant = math.inf
    if tn is not None:
      cap = TN.accel_cap(tn, v) if not followed else math.inf  # the cap acts in speed control only: no target, or the speed law is the lower
      if cap < raw:
        raw, raw_np = cap, False
      raw_law0 = raw  # the law's own request before the band's limits
      band_bar = int(gap_level) if 1 <= gap_level <= 4 else 0
      bw = 0.0
      wbk = 0.0
      wjl = 0.0
      soft_bar = TN.soft_on(tn, band_bar)  # item 10 (bar 4 only)
      need = False
      if target and band_bar and (TN.band_on(tn, band_bar) or soft_bar) and len(self.vl_hist) == AL_WINDOW + 1 and self.engaged_prev:
        # item 9: inside the tolerance band of the bar (closer to this bar's reference distance than to the neighbours') the law's small positive
        # requests are limited in size (here) and in rate of rise (at the ramp below). The weight bw is 1 in the band, 0 on any sign of a need for more.
        # Only the rise side: the band does not act on the braking side directly (it only lowers a positive request, to band_cap > 0 at the least, and
        # lowers the rate of rise; the lift-off's need below, which looks at negative values, is the same with or without it). Through the ramp state it
        # leaves behind (a slowed release keeps the request below 0 a little longer, so rel_peak stays) a LATER release of a brake can differ slightly
        # from the law without the band.
        def ref_of(j):
          return gap_policy(v, j, p3, f) if self.gap_mix is None else gap_policy_mix(v, self.gap_mix[j - 1], p3, f)
        lo_e, hi_e = TN.band_edges(ref_of(band_bar - 1) if band_bar > 1 else 0.0, ref, ref_of(band_bar + 1) if band_bar < 4 else 0.0, band_bar)
        other = net_max
        if tn.ant_k > 0.0 and len(self.vl_hist) * DT >= tn.ant_hold_s:
          other = min(other, TN.anticipation(tn, d, rel, gap_policy(max(v + rel, 0.0), gap_level, p3, f) if self.gap_mix is None else
                                             gap_policy_mix(max(v + rel, 0.0), self.gap_mix[band_bar - 1], p3, f)))
        if TN.band_on(tn, band_bar):
          bw = TN.band_weight(tn, d, rel, v, al, urgency, lo_e, ref, hi_e, raw_law0, other)
        if soft_bar:
          need = TN.brake_need(tn, band_bar, d, rel, al, urgency, lo_e, raw_law0, other)
          if TN.band_value(tn.brk_k, band_bar) > 0.0:
            wbk = TN.brake_weight(tn, d, rel, v, al, urgency, lo_e, ref, hi_e, raw_law0, other)
          if TN.fall_limit(tn, band_bar) > 0.0:
            wjl = TN.brake_weight(tn, d, rel, v, al, urgency, lo_e, ref, hi_e, raw_law0, other, TN.BRK_JL_AL_ON, TN.BRK_JL_AL_OFF)
      # the weight rises slowly (band_enter_s) and falls at once
      self.band_w = min(bw, self.band_w + DT / tn.band_enter_s)
      self.brk_w = min(wbk, self.brk_w + DT / TN.BRK_ENTER_S)
      self.brkjl_w = min(wjl, self.brkjl_w + DT / TN.BRK_ENTER_S)
      if self.band_w > 0.0:
        shaped = TN.band_shape(tn, band_bar, self.band_w, raw)
        if shaped != raw:
          raw, raw_np = shaped, False
      raw_pre_soft = raw
      if self.brk_w > 0.0:  # item 10: the law's own light braking is softer. Before the anticipation and the network's bound: they are never softened
        shaped = TN.brake_soften(tn, band_bar, self.brk_w, raw)
        if shaped != raw:
          raw, raw_np = shaped, False
      raw_law = raw  # the law's own request, before the anticipation
      if target and tn.ant_k > 0.0 and len(self.vl_hist) * DT >= tn.ant_hold_s:  # the same target for ant_hold_s (at most AL_WINDOW frames)
        if self.gap_mix is None or not 1 <= gap_level <= 4:
          ref_lead = gap_policy(max(v + rel, 0.0), gap_level, p3, f)
        else:
          ref_lead = gap_policy_mix(max(v + rel, 0.0), self.gap_mix[int(gap_level) - 1], p3, f)
        a_ant = TN.anticipation(tn, d, rel, ref_lead)
        if a_ant < raw:
          raw, raw_np = a_ant, False
          self.ant_active = True
      # item 10's real need (the law without it is the one to follow): urgency, the gates of a closing or braking lead (above), a network bound or an
      # anticipation that is not above the softened law's request
      self.brk_soft = self.brk_w > 0.0 or self.brkjl_w > 0.0  # item 10 acts at this step (the weights, not the switch and the bar alone)
      self.brk_need = soft_bar and (need or (urgency > 0.0 and tn.urgent) or net_max <= raw_law or a_ant <= raw_law)
      lift_need = min(raw_pre_soft, net_max, raw_max)  # the law's own demand (net bound and the mode's bound included), without the anticipation
      # (and without item 10's softening: a real need to brake is counted in full)
      # item 11: the ease of a hard brake before a stop. Armed by a request of -HARD_EASE_ARM or deeper behind a standing target at low speed, until the
      # target is gone or moves, the stop hold, gas (or no engagement, reset)
      hard = (tn.hard_ease_j > 0.0 and tn.stop_end_a > 0.0 and target and v + rel <= tn.stop_lead_v and v < TN.HARD_EASE_V and self.engaged_prev
              and not self.stopreq and not gas and (self.hard_armed or self.areq <= -TN.HARD_EASE_ARM))
      self.hard_armed = hard
      if hard:
        he, he_rate = TN.hard_ease(tn, d, rel, v, self.areq, V_STOPREQ)
        if v >= tn.stop_soft_v and raw < -he:  # only the law's own request (and the anticipation): the planner's bound comes after it, not eased
          raw, raw_np = -he, False
      if net_max < raw:
        raw, raw_np = net_max, False
      if target and tn.stop_end_a > 0.0:
        fl = TN.soft_stop_floor(tn, d, rel, v, V_STOPREQ)
        if hard and fl > -math.inf:
          fl = min(fl, -he)  # item 11 below stop_soft_v: never above item 4's floor
        soft_stop = fl > -math.inf
        if raw < fl:
          raw, raw_np = fl, False
      if tn.unit_stop and target and v < tn.stop_soft_v and v + rel <= tn.stop_lead_v:
        soft_stop = True  # item 12: no floor (item 4 is off), but the release before the stop is at the law's own rate here too (item 5 does not act)
    raw, raw_np = _min(raw, raw_np, raw_max, False)  # the mode's bound (not in the reference)
    # item 10: the law's own (softened) request is the lowest of all, strictly: the network's bound, the anticipation, the mode's bound and the soft stop
    # are not the request that is sent. The fall-rate limit below acts only then; NaN gives False
    own_binds = tn is not None and raw == raw_law and net_max > raw_law and a_ant > raw_law and raw_max > raw_law
    if self.ant_active and raw < a_ant:
      self.ant_active = False  # a bound or the soft stop below the anticipation: its request is not the anticipation's

    out = dict(status=(2 if followed else 1) if target else 0, ref=ref, a_speed=a_s, a_dist=a_d, al=al)
    if not engaged:
      self.areq = 0.0
      self.areq_np = False
      self.stopreq = False
      self.net_hold = False
      self.jr = 0.0
      self.lift = False
      self.lift_n = 0
      self.rising_prev = False
      self.launch = False
      self.band_w = 0.0
      self.brk_w = 0.0
      self.brkjl_w = 0.0
      self.brk_need = False
      self.brk_fall = False
      self.hard_armed = False
      self.near_stop = False
      self.req = 0.0
      out.update(aReqRaw=0.0, aReqValue=0.0, JerkUpperLimit=f['ju_off'], JerkLowerLimit=1.0, ComfortBandUpper=0.0,
                 ComfortBandLower=0.0, stopreq=0)
      self.engaged_prev = False
      return out
    if not self.engaged_prev:
      self.areq = 0.0
      self.areq_np = False  # the unit starts its ramp from 0 at engagement
      self.rel_peak = 0.0
    self.engaged_prev = True

    # stop and go
    self.req = raw
    if gas or (target and raw > RESTART_A) or v > V_STOPREQ:
      self.near_stop = False  # (as the hold below ends; above the StopReq speed there is no hold to wait for)
    if self.stopreq:
      # a hold set by the planner's stopping state ends when the planner leaves it and the request is above RESTART_A (item 6; a target
      # alone does not end it); otherwise, hold_without_target (not in the reference): without a target only gas ends the hold
      if self.net_hold:
        if gas or (raw > RESTART_A and not net_stop):
          self.stopreq = False
          self.net_hold = False
      elif gas or (raw > RESTART_A and (target or not self.hold_without_target)):
        self.stopreq = False
    elif target and v < V_STOPREQ and raw < 0 and d < STOP_D:
      # item 12: the unit waits until the gap is small and the car ahead is nearly still. A car that stands already, or that the planner is stopping here
      # (net_stop: its request then ramps down as long as the car is not held), is held at any gap below STOP_D
      self.stopreq = (tn is None or not tn.unit_stop or v < UNIT_STOP_STAND_V or net_stop or (d < UNIT_STOP_D and v + rel < UNIT_STOP_LEAD_V))
      self.near_stop = not self.stopreq and not gas
    elif self.near_stop and not target:
      self.stopreq = True  # item 12: the target is lost in the last metres. The copy holds here since the start of near_stop: no move-off without a target
      self.near_stop = False
    elif net_stop and not target and v < V_STOPREQ and raw < 0:
      self.stopreq = True
      self.net_hold = True
    hold = self.stopreq and not no_hold  # what is sent; self.stopreq is the law's state
    brake = self.stopreq and no_hold
    if self.stopreq:
      raw = 0.0 if hold else min(raw, -WATCH_BRAKE)
      raw_np = False
      self.ant_active = False
      self.hard_armed = False

    ju, jl = self._jerks(raw, v, followed)
    urg = urgency > 0.0 and tn is not None and tn.urgent  # item 8
    if urg:
      jl = _urgent_jl(jl, raw, self.areq, urgency, tn.urgent_jl)
    if brake:
      jl = max(jl, WATCH_JL)
    lift_was = self.lift
    self.lift = False
    self.lift_need = math.inf
    if tn is not None:
      if self.ant_active:
        ju, jl = self._jerks(raw_law, v, followed)  # the jerk tables of the law's own request: they differ at the sign of raw
        if urg:
          jl = _urgent_jl(jl, raw_law, self.areq, urgency, tn.urgent_jl)
      if self.ant_active and raw > -1.2 and raw_pre_soft >= self.areq:  # only while the law alone would not be falling: never slower than the law
        jl = min(jl, tn.ant_jerk)
      if jl > tn.jerk_lower_max:
        jl = tn.jerk_lower_max  # item 7: no lower jerk limit above the cap, so no fall above it either
      jl_tab = jl  # the lower jerk limit before the lift-off (which can override item 3's ant_jerk: its need counts the law's, the net and the mode's bounds)
      self.lift_need = lift_need
      lift_ok = (tn.accel_liftoff_s > 0.0 and tn.accel_liftoff_need > 0.0 and self.areq > 0.0 and raw < self.areq and not gas
                 and lift_need < -(tn.accel_liftoff_need - LIFT_HYST if lift_was else tn.accel_liftoff_need))  # a running lift-off holds to the lower level
      self.lift_n = self.lift_n + 1 if lift_ok and not lift_was else 0
      if lift_ok and (lift_was or self.lift_n >= tn.accel_liftoff_n):
        # accel_liftoff: a real need to brake (it held for accel_liftoff_n frames) while the request is still positive: the request falls to 0
        # within accel_liftoff_s, like a lift-off
        if not lift_was:
          # set by the level where the lift-off starts, held until it ends. Item 7: the fall is capped too (a high level then takes longer than
          # accel_liftoff_s)
          self.lift_rate = round(min(self.areq / tn.accel_liftoff_s, tn.jerk_lower_max), 1)
        jl = max(jl, self.lift_rate)
        self.lift = True
      ju_tab = ju  # the jerk table's value, before the scale and the release rate
      if raw > self.areq and self.areq >= 0.0:
        ju = round(ju * tn.accel_ju_scale, 2)
      if raw > self.areq and self.areq < 0.0 and not soft_stop:  # item 5: soft release (not in item 4's release before a stop)
        ju = min(ju, TN.release_rate(tn, -max(self.rel_peak, -self.areq), raw, target))
      if hard and raw > self.areq and self.areq < 0.0:
        ju = min(ju, he_rate)  # item 11: the rate of the ease, in the ramp and in the JerkUpperLimit sent
      self.brk_fall = False
      if self.brkjl_w > 0.0 and own_binds and not self.lift and not self.stopreq and not urg and self.areq <= 0.0:
        # item 10: a lower rate of fall while the law's own request is light braking. Not while the network's bound, the anticipation, the mode's bound
        # or the soft stop is the request, not while the request is still above 0 (a lift-off, or the way down to 0: the table's rate), not in a stop
        # hold or urgent braking
        bjl = TN.fall_limit(tn, band_bar)
        if 0.0 < bjl < jl and raw > -TN.BRK_JL_HI:
          jl = round(jl + self.brkjl_w * (bjl - jl), 2)
          self.brk_fall = True
      if self.band_w > 0.0:  # item 9: the band's lower rate of rise (also of a brake's release: it keeps the brake on a little longer)
        bju = TN.band_value(tn.band_ju, band_bar)
        if bju > 0.0 and bju < ju:
          ju = round(ju + self.band_w * (bju - ju), 2)
    if gas:
      self.areq = 0.0
      self.jr = 0.0
      self.lift = False
      self.lift_n = 0
      self.rising_prev = False
      self.launch = False
      self.band_w = 0.0
      self.brk_w = 0.0
      self.brkjl_w = 0.0
      self.areq_np = False  # under a driver override the unit sends no request (ACCMode 2)
    elif raw > self.areq:
      step = ju
      if tn is not None and tn.accel_snap > 0.0:
        if tn.accel_launch_v > 0.0 and not self.rising_prev and v < LAUNCH_STAND_V:
          self.launch = True  # a climb that begins at a standstill: a launch from a stop
        if self.areq < 0.0:
          self.jr = ju  # releasing the brake: the law's own rate; it carries over through 0 and is cut to the bound there (below)
        else:
          self.jr = min(self.jr, ju_tab)  # the rate carried from a release or an earlier table value never exceeds the table's own value now
          sj = TN.start_jerk(tn, self.areq)  # accel_start_jerk: the bound by the level of the request (inf = off)
          snap = tn.accel_snap
          w_ex = TN.launch_weight(tn, v) if self.launch else 0.0  # 1 below the launch speed, 0 above it + 1 m/s: the launch's exemption
          if self.launch and w_ex <= 0.0:
            self.launch = False  # above the launch speed + the fade: the exemption is over (a later fall below that speed is a new climb)
          if w_ex > 0.0:
            if sj < math.inf:
              sj += w_ex * max(ju - sj, 0.0)  # the bound fades from the table's own limit (no extra bound) to accel_start_jerk
            snap += w_ex * (tn.accel_launch_snap - snap) if tn.accel_launch_snap > 0.0 else 0.0
          self.jr = min(self.jr, sj)  # the bound holds at every step: the rate carried from a brake release is cut to it at the crossing of 0, and a
          # bound that falls with the level (accel_start_jerk with j1 < j0) takes the rate down with it
          jlim = min(ju, math.sqrt(2.0 * snap * (raw - self.areq)), sj)
          self.jr = min(self.jr + snap * DT, jlim) if self.jr <= jlim else max(jlim, self.jr - snap * DT)
        step = self.jr
      self.rising_prev = True
      self.areq, self.areq_np = _min(raw, raw_np, self.areq + step * DT, self.areq_np)
    else:
      self.jr = 0.0
      self.rising_prev = False
      if raw < self.areq - LAUNCH_FALL:
        self.launch = False  # a falling request ends the launch's exemption (a later climb at speed gets the full rule)
      lo, lo_np = _max(raw, raw_np, self.areq - jl * DT, self.areq_np)
      if self.lift:  # the lift-off acts above 0 only: below 0 the table's rate (jl before the lift-off) holds
        b, b_np = _max(raw, raw_np, self.areq - jl_tab * DT, self.areq_np)
        if lo < min(b, 0.0):
          lo, lo_np = min(b, 0.0), b_np
      self.areq, self.areq_np = lo, lo_np
    if hold:
      self.areq = 0.0
      self.areq_np = False
    if self.areq < 0.0:
      pk = -self.areq
      if tn is not None and self.ant_active:
        pk = min(pk, max(-raw_law, 0.0))  # while the anticipation brakes, the peak grows only as far as the law's own request asks
      self.rel_peak = max(self.rel_peak, pk)
      if tn is not None and self.ant_active and raw_law >= 0.0:
        self.rel_peak = 0.0  # the law alone would be off the brake: its own peak is over (the anticipation holds the request slightly below 0)
    else:
      self.rel_peak = 0.0
    cbl = _interp(v, f['jk_v'], f['cbl_f']) if followed else 0.0
    if self.brk_fall:
      jl = max(jl, TN.BRK_WIRE_JL)  # the car's own lowest JerkLowerLimit is sent; the request's own fall (the internal jl above) is slower
    out.update(aReqRaw=_round2(raw, raw_np), aReqValue=_round2(self.areq, self.areq_np), JerkUpperLimit=ju, JerkLowerLimit=jl,
               ComfortBandUpper=0.0, ComfortBandLower=round(cbl / 0.02) * 0.02, stopreq=int(hold))
    return out


# ===================== the mode's interface =====================

@dataclass(frozen=True, slots=True)
class AccOutput:
  a_req_raw: float = 0.0  # m/s^2, the target value (aReqRaw)
  a_req_value: float = 0.0  # m/s^2, the ramped value (aReqValue)
  jerk_upper: float = 0.0  # m/s^3 (JerkUpperLimit)
  jerk_lower: float = 0.0  # m/s^3 (JerkLowerLimit)
  comfort_upper: float = 0.0  # m/s^2 (ComfortBandUpper)
  comfort_lower: float = 0.0  # m/s^2 (ComfortBandLower)
  stop_req: bool = False  # StopReq
  status: int = 0  # target status (SCC14 ObjStatus): 0 no target, 1 target seen, 2 target followed
  ref_distance: float = NO_TARGET_REF  # m, the reference distance of the gap policy (SCC12 ACC_ObjDist_Ref)

  def finite(self) -> bool:
    return all(math.isfinite(v) for v in (self.a_req_raw, self.a_req_value, self.jerk_upper, self.jerk_lower,
                                          self.comfort_upper, self.comfort_lower, self.ref_distance))


class AccLaw(ABC):
  @abstractmethod
  def update(self, t: float, target: Target, ego: Ego, cruise: Cruise, raw_upper: float = math.inf, net_stop: bool = False,
             net_bound: float = math.inf, urgency: float = 0.0) -> AccOutput:
    """t: CAN time in s. Called once per sent cruise frame (50 Hz), engaged or not. raw_upper: upper bound on aReqRaw before
    the law's ramp (shaping.raw_upper_bound). net_stop: the planner is in its stopping state and item 6's stop hold is on. net_bound:
    item 6's bound (the planner's request), applied before the soft stop's floor. urgency: item 8 (urgent braking), 0 to 1."""

  no_hold = False  # the law brakes in place of StopReq, because the car's hold failed (StockLikeLaw with hold_watch)

  def reset(self) -> None:
    """Clear the ramp state. Called whenever the shaping step forced the request to zero (not longActive, or gas pressed)."""


# the output while the main switch is off (the unit's frames then: no request, no target, JerkLowerLimit 1.0)
MAIN_OFF_OUTPUT = AccOutput(a_req_raw=0.0, a_req_value=0.0, jerk_upper=FIT['ju_off'], jerk_lower=1.0, comfort_upper=0.0,
                            comfort_lower=0.0, stop_req=False, status=0, ref_distance=NO_TARGET_REF)


class StockLikeLaw(AccLaw):
  """StockAccel on the mode's inputs. Create one per card start: the level-3 profile follows the gap-level changes of the drive.

  Inputs, as the study read them (bus 1 of the blended Palisade; CarState fields from carstate.py, see Ego / Cruise):
    engaged   Cruise.enabled: openpilot engaged with its longitudinal control, = ACCMode 1 or 2 of the sent SCC12 (2 = gas
              override), as the study's engaged = ACCMode > 0; the gas override itself is the gas input
    v         Ego.v_wheels_rear: mean of WHL_SPD11 WHL_SPD_RL / RR (km/h, 0.03125) / 3.6
    vclu_mph  Ego.v_cluster_mph: CLU11 CF_Clu_Vanz (0.5) + CF_Clu_VanzDecimal (0.125), mph
    ax        Ego.a_long_esp: ESP12 LONG_ACCEL (0.01, -10.23), m/s^2
    vset_mph  Cruise.set_speed_mph: the VSetDis value the car controller sends (integer, in the cluster's unit), in mph. While
              openpilot's set speed is unset (Cruise.set_speed_valid False: 255 km/h, the first frames of an engagement) the
              current cluster speed is the set speed (not in the reference: the unit never sends an unset set speed)
    gap_level Cruise.gap: hudControl.leadDistanceBars (the car controller sends it as the SCC12 TauGapSet, bar + 5 as the car's own cruise does,
              and the bar also in the gap field of the radar's 0x398 frame). A level outside 1-4 (not expected: openpilot sends 1-4 in this
              mode) is replaced by the last valid level of this law, or level 3 before any (not in the reference; such a level does not count as a change of the
              gap level)
    gas       Ego.gas_pressed: carState.gasPressed = EMS16 CF_Ems_AclAct on this car
    target    the target of the mode (present, raw LONG_DIST and REL_SPEED of the track at the latest radar cycle, held
              between cycles): the model's input stage delays them and maps them onto the unit's reported scale
  The study's driving of the model: while the main switch is off the model is not updated (reset once if it was engaged);
  the frame then carries MAIN_OFF_OUTPUT.
  StockAccParams.hold_without_target (on by default) keeps the stop hold while there is no target (StockAccel); off, the hold
  ends as in the reference."""

  DEFAULT_GAP = 3  # the gap level used before any valid level arrived

  def __init__(self, params: StockAccParams = DEFAULT_PARAMS):
    if params.speed_profile not in ('A', 'B') or params.gap3_profile not in ('auto', 'rise', 'flat'):
      raise ValueError(f"unknown law profile: {params.speed_profile!r} / {params.gap3_profile!r}")
    if len(params.gap_mix) != 4 or any(len(r) != 4 or min(r) < 0.0 or abs(sum(r) - 1.0) > 0.01 for r in params.gap_mix):
      raise ValueError(f"gap_mix is not 4 rows of 4 weights that sum to 1: {params.gap_mix!r}")
    if params != DEFAULT_PARAMS and params.jerk_lower_max <= 0.0:
      raise ValueError("jerk_lower_max must be above 0 in a tuned set: at 0 the request could not fall")

    def build(params):
      return StockAccel(speed_profile=params.speed_profile, gap3_profile=params.gap3_profile,
                        hold_without_target=params.hold_without_target,
                        gap_mix=None if params.gap_mix == IDENTITY_GAP_MIX else params.gap_mix,  # identity: the copy's own path
                        tune=None if params == DEFAULT_PARAMS else params)
    if params.unit_stop:
      # item 12: the end of a stop is the copied law's own: no ease before the stop (item 4, and item 11 that needs it), no added reference distance
      params = replace(params, stop_end_a=0.0, stop_ref_shift=0.0, hard_ease_j=0.0)
    self.model = build(params)
    # item 6 (net_mode on): a second model of the same law that gets the same inputs and none of the network's bound (and no network
    # stop hold): the tuned law without item 6. The law's ramp has jerk limits that depend on the sign of its own request, so a request
    # that a bound lowered can rise or fall at another rate than the unbounded one, and for some frames end up above it. The output is
    # the lower of the two ramps' values: never above the tuned law without the bound, and the minimum of two jerk-limited ramps is
    # jerk-limited (no step when the lower one changes sides)
    self.shadow = build(params) if params.net_mode else None
    # item 10 (softer light braking at bar 4): a twin of the pair (main + shadow) WITHOUT it, fed the same inputs. The softened ramp of the pair above
    # carries a state that is lighter than the law's own, so a real need that ends item 10 (urgency, a binding network bound or anticipation, a
    # closing or braking lead) or its end (another bar, a gate of the gap or the speed) would find the request lighter than the law without it.
    # _follow() makes the sent request catch up with the twin's.
    self.twin = self.twin_shadow = None
    self.params = params
    self.watch = HoldWatch() if params.hold_watch else None  # one watch for all models: they brake and hold again in the same step
    self.no_hold = False
    self.go = CopyGo() if params.copy_go and params.net_mode else None
    if params.decel_soft and any(x > 0.0 for x in params.brk_k + params.brk_jl):
      twin_params = replace(params, decel_soft=False)
      self.twin = build(twin_params)
      self.twin_shadow = build(twin_params) if params.net_mode else None
    self.y_prev: float | None = None  # the request sent at the last step (None: not engaged, or a stop hold)
    self.need_hold = 0                # steps left of the hold of a need (TN.BRK_NEED_HOLD_S after its last true step)
    self.b_prev = self.u_prev = 0.0   # the last step's request of the pair with item 10 and of the twin
    self.last: dict | None = None  # the model's latest output (with a_speed, a_dist, al), None while the main switch is off
    self.last_gap = 0  # the last valid gap level (1-4) the law got, 0 = none yet

  def update(self, t: float, target: Target, ego: Ego, cruise: Cruise, raw_upper: float = math.inf, net_stop: bool = False,
             net_bound: float = math.inf, urgency: float = 0.0, go_allowed: bool = False) -> AccOutput:
    """net_bound: item 6's bound (math.inf = none); the second model gets raw_upper only. urgency: item 8 (0 to 1); both models get it (the
    second one falls toward its own, higher request at the same raised rate, so the lower of the two ramps is the first one's). go_allowed: copy_go,
    False during a forced deceleration and while the inputs are stale or faulted (the caller)"""
    m = self.model
    sh = self.shadow
    tw = self.twin
    if not cruise.main_on:
      for x in (m, sh, tw, self.twin_shadow):
        if x is not None and x.engaged_prev:
          x.reset()
      self.y_prev = None
      self.need_hold = 0
      self.last = None
      self._watch_reset()
      return MAIN_OFF_OUTPUT
    gap = cruise.gap
    default_gap = False
    if 1 <= gap <= 4:
      self.last_gap = gap
    elif self.last_gap:
      gap = self.last_gap
    else:
      gap = self.DEFAULT_GAP
      default_gap = True
    vset_mph = cruise.set_speed_mph if cruise.set_speed_valid else ego.v_cluster_mph
    if self.watch is not None:
      models = [x for x in (m, sh, tw, self.twin_shadow) if x is not None]
      was = self.no_hold
      sent = was or (self.last is not None and bool(self.last['stopreq']))  # StopReq in the last frame, or the watch brakes instead of it
      self.no_hold = self.watch.update(sent and cruise.enabled and not ego.gas_pressed and any(x.stopreq for x in models), ego.v_wheels_rear,
                                       target.d_rel if target.present else math.inf)
      if self.no_hold and not was:
        for x in models:  # StopReq was sent with request 0: every ramp starts from there (a model without a hold of its own can be elsewhere)
          x.areq = 0.0
          x.areq_np = False
          x.rel_peak = 0.0
    if self.go is not None:
      was = self.go.on
      if self.go.update(engaged=cruise.enabled, hold=m.stopreq and not m.net_hold, net_stop=net_stop,
                        allowed=go_allowed and not urgency > 0.0 and not self.no_hold, gas=ego.gas_pressed,
                        gap=target.d_rel if target.present else math.inf, track_id=target.track_id,
                        v_lead=ego.v_wheels_rear + target.v_rel, v=ego.v_wheels_rear, req=sh.req):
        net_stop, net_bound = False, math.inf
      elif was and net_stop and not ego.gas_pressed and ego.v_wheels_rear < V_STOPREQ:
        for x in (m, tw):  # the go ended and the planner still stops the car: the hold is back as it was, at any distance and without a target too
          if x is not None:
            x.stopreq = True
    o = self._pair(m, sh, target, ego, cruise, vset_mph, gap, raw_upper, net_stop, net_bound, urgency)
    if tw is not None:
      ou = self._pair(tw, self.twin_shadow, target, ego, cruise, vset_mph, gap, raw_upper, net_stop, net_bound, urgency)
      o = self._follow(o, ou, ego, cruise)
    if default_gap:
      for x in (m, sh, tw, self.twin_shadow):
        if x is not None:
          x.prev_gap = 0  # the stand-in level is not a level of the drive: the next valid level is no change
    self.last = o
    return AccOutput(a_req_raw=o['aReqRaw'], a_req_value=o['aReqValue'], jerk_upper=o['JerkUpperLimit'], jerk_lower=o['JerkLowerLimit'],
                     comfort_upper=o['ComfortBandUpper'], comfort_lower=o['ComfortBandLower'], stop_req=bool(o['stopreq']),
                     status=o['status'], ref_distance=o['ref'])

  def _pair(self, m, sh, target, ego, cruise, vset_mph, gap, raw_upper, net_stop, net_bound, urgency) -> dict:
    """one model (with the network's bound) and its second model (without it, if net_mode): the output of the pair"""
    was_net_hold = m.net_hold
    o = m.update(engaged=cruise.enabled, v=ego.v_wheels_rear, vclu_mph=ego.v_cluster_mph, ax=ego.a_long_esp,
                 vset_mph=vset_mph, gap_level=gap, target=target.present, d=target.d_rel, rel=target.v_rel,
                 gas=ego.gas_pressed, raw_max=raw_upper, ax_valid=ego.a_long_esp_valid, net_stop=net_stop,
                 net_max=net_bound, urgency=urgency, no_hold=self.no_hold)
    if sh is not None:
      if was_net_hold and not m.stopreq:
        # The network hold ended in this step (the planner left stopping and the request is above RESTART_A, or gas). The second model's
        # hold, if it has one, is a target hold that was set while the network held (a car pulled up within 8 m and left): with no
        # target it would last until gas and keep the car stopped at the green light. It ends too. This is the one place where the
        # output can be above the tuned law alone (which keeps that hold); a target that is still there and keeps the request below
        # RESTART_A keeps the main model's hold, so no release toward it.
        sh.stopreq = False
      # item 11: both models ease at its rate (the frame carries the larger JerkUpperLimit of the two: else the table's 5.0 of the second one)
      sh.hard_armed = sh.hard_armed or m.hard_armed
      s = sh.update(engaged=cruise.enabled, v=ego.v_wheels_rear, vclu_mph=ego.v_cluster_mph, ax=ego.a_long_esp,
                    vset_mph=vset_mph, gap_level=gap, target=target.present, d=target.d_rel, rel=target.v_rel,
                    gas=ego.gas_pressed, raw_max=raw_upper, ax_valid=ego.a_long_esp_valid, urgency=urgency, no_hold=self.no_hold)
      o = self._lower_of(o, s)
    return o

  def _follow(self, o: dict, ou: dict, ego: Ego, cruise: Cruise) -> dict:
    """item 10: the request sent. o: the pair with item 10, ou: the twin's (the same law without it). The pair's request while item 10 is on for this
    bar and nothing needs more braking; where a real need ends item 10 (urgency, a binding network bound or anticipation, a closing or braking lead:
    brk_need) the request of the twin, and where it ends for another reason (the bar is not 4, a gate of the gap or the speed) the twin's too. The
    sent request is above its target (the lag) for a while after item 10 ends: it falls toward the target, at most BRK_CATCH_JL (4.0, the cap of every
    lower jerk limit) on a need, at most the table's lower jerk limit (the twin's) otherwise, and the JerkLowerLimit sent says so; a request that is below
    its target (a need ended and the pair's request is lighter) rises toward it at the upper jerk limit. With no lag the sent request is the pair's (item
    10 on) or the twin's (off), as it is: bit for bit. A need holds for TN.BRK_NEED_HOLD_S after its last true step (item 10 stays off meanwhile: a sign
    that flickers around its threshold does not release the request and catch it up again). The JerkUpperLimit sent always covers a rise (the larger of
    the two limits, as the rise is allowed). A stop hold, gas and no engagement clear it and the hold."""
    m, sh = self.model, self.shadow
    soft = m.brk_soft
    need = m.brk_need or (sh is not None and sh.brk_need)
    # the need holds for BRK_NEED_HOLD_S after its last true step: B stays off meanwhile (a sign that flickers around its threshold would otherwise
    # end the need and start it again, with a catch-up step each time)
    if need:
      self.need_hold = NEED_HOLD_N
    elif self.need_hold > 0:
      self.need_hold -= 1
      need = True
    b, u = o['aReqValue'], ou['aReqValue']
    b0, u0 = self.b_prev, self.u_prev
    self.b_prev, self.u_prev = b, u
    base = o if soft else ou  # the whole output of the frame, but the request: the pair's while item 10 is on, else the twin's
    if need:
      base = ou if u <= b else o  # (the lower request of the two, with its own target and jerk fields)
    if o['stopreq'] or ou['stopreq'] or ego.gas_pressed or not cruise.enabled:
      self.y_prev = None
      self.need_hold = 0
      return base
    if need:
      x, x0 = min(b, u), min(b0, u0)
    elif soft:
      x, x0 = b, b0
    else:
      x, x0 = u, u0
    y0 = self.y_prev
    lag = 0.0 if y0 is None else y0 - x0
    rate = 0.0
    rose = False
    if lag > LAG_EPS:  # sent above the target: it falls toward it
      rate = max(TN.BRK_CATCH_JL if need else 0.0, o['JerkLowerLimit'], ou['JerkLowerLimit'])
      yv = max(x, y0 - rate * DT)
    elif lag < -LAG_EPS:  # sent below the target: it rises toward it at the upper jerk limit
      yv = min(x, y0 + max(o['JerkUpperLimit'], ou['JerkUpperLimit']) * DT)
      rose = True
    else:
      yv = x
    self.y_prev = yv  # (not rounded: a rise of less than 0.005 a frame would never move a rounded value)
    y = round(yv, 2)
    if y == base['aReqValue'] and rate == 0.0 and not rose:  # (a rise or a fall is told: the JerkUpperLimit / JerkLowerLimit sent cover it)
      return base
    out = dict(base)
    out.update(aReqValue=y, JerkLowerLimit=max(o['JerkLowerLimit'], ou['JerkLowerLimit'], rate), JerkUpperLimit=max(o['JerkUpperLimit'], ou['JerkUpperLimit']))
    if need:
      out['aReqRaw'] = min(o['aReqRaw'], ou['aReqRaw'])
    return out

  @staticmethod
  def _lower_of(o: dict, s: dict) -> dict:
    """o: the output of the model with the network's bound, s: of the second model (the tuned law without it). A stop hold of o is the
    output as it is (StopReq, request 0: the car's hold at a stop). Otherwise the request is the lower of the two ramps' values; the jerk
    limit fields are the larger of the two (either ramp may have made the step), the rest is o's. A hold of s alone (a target hold) is
    kept, except where update() ended it because the network's hold ended (the one exception to never weaker than the tuned law alone)."""
    if o['stopreq']:
      return o
    if s['stopreq']:
      return s
    if s['aReqValue'] >= o['aReqValue'] and s['JerkUpperLimit'] <= o['JerkUpperLimit'] and s['JerkLowerLimit'] <= o['JerkLowerLimit']:
      return o
    out = dict(o)
    out.update(aReqValue=min(o['aReqValue'], s['aReqValue']), JerkUpperLimit=max(o['JerkUpperLimit'], s['JerkUpperLimit']),
               JerkLowerLimit=max(o['JerkLowerLimit'], s['JerkLowerLimit']))
    return out

  def _watch_reset(self) -> None:
    if self.go is not None:
      self.go.reset()
    self.no_hold = False
    if self.watch is not None:
      self.watch.reset()

  def reset(self) -> None:
    self._watch_reset()
    # the ramp only: the model's filters and the gap-change memory stay (the reference zeroes the ramp itself on gas and when
    # not engaged; this covers the frames where openpilot is engaged but its longitudinal control is not active)
    self.y_prev = None
    self.need_hold = 0
    for m in (self.model, self.twin):
      if m is None:
        continue
      m.areq = 0.0
      m.jr = 0.0
      m.lift = False
      m.lift_n = 0
      m.rising_prev = False
      m.launch = False
      m.areq_np = False
      m.rel_peak = 0.0
      m.band_w = 0.0
      m.brk_w = 0.0
      m.brkjl_w = 0.0
      m.hard_armed = False
      m.near_stop = False
      m.stopreq = False  # the stop hold ends too (longitudinal control not active, or gas)
      m.net_hold = False
    for m in (self.shadow, self.twin_shadow):
      if m is None:
        continue
      m.areq = 0.0
      m.jr = 0.0
      m.lift = False
      m.lift_n = 0
      m.rising_prev = False
      m.launch = False
      m.areq_np = False
      m.rel_peak = 0.0
      m.band_w = 0.0
      m.brk_w = 0.0
      m.brkjl_w = 0.0
      m.hard_armed = False
      m.near_stop = False
      m.stopreq = False
