"""
Item 9 of the tuned controller: extra smoothness inside the tolerance band of bars 3 and 4 (controller 4's following distances), on the rise side only.
The band limits the positive request (band_cap) and its rate of rise (band_ju, which also slows the release of a brake). Nothing in it can make a
braking request smaller or slow the fall of the request (user decision of 12-20). Design and numbers: untracked/stockacc_build/smooth_band/DESIGN.md.

The closed loop is the sim of the tuned controller's tests (stock_acc_sim.py). Every test here was proven by a mutation of the code (see DESIGN.md).
"""
import dataclasses
import math
import unittest
from unittest import mock

import numpy as np

from opendbc.sunnypilot.car.hyundai.tests import stock_acc_sim as S
from opendbc.sunnypilot.car.hyundai.stock_acc import tuning as TN
from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import Cruise, Ego
from opendbc.sunnypilot.car.hyundai.stock_acc.law import StockAccel, StockLikeLaw, gap_policy, gap_policy_mix
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNABLE, TUNED_PARAMS, apply_live_tune
from opendbc.sunnypilot.car.hyundai.stock_acc.shaping import raw_upper_bound, shape_output
from opendbc.sunnypilot.car.hyundai.stock_acc.target import NO_TARGET, Target, TargetSource

M = S.MPH
DT = S.DT


def tune(**kw):
  # item 10 (softer light braking at bar 4, test_stock_acc_decel.py) is off here: these tests are about the band alone
  return dataclasses.replace(TUNED_PARAMS, **{"decel_soft": False, **kw})


OFF = tune(band_cap=(), band_ju=())
BAND = tune()


def edges(v, bar):
  r = [gap_policy_mix(v, TUNED_PARAMS.gap_mix[j - 1], 'flat') for j in (1, 2, 3, 4)]
  return TN.band_edges(r[bar - 2], r[bar - 1], r[bar] if bar < 4 else 0.0, bar), r[bar - 1]


class TestParams(unittest.TestCase):
  def test_defaults(self):
    self.assertEqual((DEFAULT_PARAMS.band_cap, DEFAULT_PARAMS.band_ju), ((), ()))  # the copy (controller 2) has no band
    self.assertEqual(TUNED_PARAMS.band_cap, (0.0, 0.0, 0.35, 0.30))
    self.assertEqual(TUNED_PARAMS.band_ju, (0.0, 0.0, 0.25, 0.20))
    self.assertEqual((TUNED_PARAMS.band_fade, TUNED_PARAMS.band_enter_s), (0.25, 2.0))

  def test_there_is_no_limit_on_the_braking_side(self):
    names = {f.name for f in dataclasses.fields(DEFAULT_PARAMS)}
    for k in ("band_floor", "band_jl", "band_knee"):
      self.assertNotIn(k, names)
      self.assertNotIn(k, TUNABLE)
    self.assertFalse(hasattr(TN, "BAND_G0"))

  def test_live_tune_accepts_good_values(self):
    ok = apply_live_tune(TUNED_PARAMS, '{"band_cap": [0, 0, 0.3, 0.25], "band_ju": [0, 0, 0.2, 0.2], "band_fade": 0.5, "band_enter_s": 3}')
    self.assertEqual(ok.band_cap, (0.0, 0.0, 0.3, 0.25))
    self.assertEqual(ok.band_ju, (0.0, 0.0, 0.2, 0.2))
    self.assertEqual((ok.band_fade, ok.band_enter_s), (0.5, 3.0))
    low = apply_live_tune(TUNED_PARAMS, '{"band_ju": [0, 0, 0.15, 0.15]}')  # the lowest rate of rise that the tune accepts
    self.assertEqual(low.band_ju, (0.0, 0.0, 0.15, 0.15))
    two = apply_live_tune(TUNED_PARAMS, '{"band_cap": [0, 0.4, 0.35, 0.3]}')  # bar 2 can be tuned too (off in the tuned set)
    self.assertEqual(two.band_cap, (0.0, 0.4, 0.35, 0.3))
    off = apply_live_tune(TUNED_PARAMS, '{"band_cap": [], "band_ju": []}')
    self.assertEqual((off.band_cap, off.band_ju), ((), ()))

  def test_live_tune_refuses_bad_values_and_keeps_the_default(self):
    bad = ('{"band_cap": [0.3, 0, 0.3, 0.25]}',  # bar 1 has no band
           '{"band_cap": [0, 0, 0.3]}', '{"band_cap": [0, 0, 5, 0.25]}', '{"band_cap": [0, 0, 0.05, 0.25]}', '{"band_cap": [0, 0, true, 0.25]}',
           '{"band_cap": "x"}', '{"band_cap": [0, 0, NaN, 0]}', '{"band_cap": 0.3}', '{"band_cap": [0, 0, null, 0]}',
           '{"band_ju": [0, 0, 0.05, 0.2]}', '{"band_ju": [0, 0, 0.1, 0.2]}', '{"band_ju": [0, 0, 0.25, 0.14]}', '{"band_ju": [0, 0, 0.25, 2.0]}',
           '{"band_fade": 0.01}', '{"band_fade": 5}', '{"band_enter_s": 99}', '{"band_enter_s": 0.1}', '{"band_enter_s": 0}')
    for text in bad:
      with self.subTest(text):
        got = apply_live_tune(TUNED_PARAMS, text)
        for k in ("band_cap", "band_ju", "band_fade", "band_enter_s"):
          self.assertEqual(getattr(got, k), getattr(TUNED_PARAMS, k), k)

  def test_a_bad_key_does_not_spoil_the_good_ones(self):
    got = apply_live_tune(TUNED_PARAMS, '{"band_cap": [0, 0, 5, 0.25], "band_ju": [0, 0, 0.2, 0.2]}')
    self.assertEqual(got.band_cap, TUNED_PARAMS.band_cap)
    self.assertEqual(got.band_ju, (0.0, 0.0, 0.2, 0.2))


class TestWeight(unittest.TestCase):
  def setUp(self):
    self.v = 29.0
    (self.lo, self.hi), self.ref = edges(self.v, 3)

  def w(self, d=None, rel=0.0, al=0.0, urg=0.0, raw=0.0, other=math.inf, v=None):
    return TN.band_weight(BAND, self.ref if d is None else d, rel, self.v if v is None else v, al, urg, self.lo, self.ref, self.hi, raw, other)

  def test_inside_the_band_in_full(self):
    for d in (self.ref, self.lo + .1, self.hi - .1):
      self.assertEqual(self.w(d), 1.0)

  def test_outside_the_band_it_fades_over_band_fade_of_the_half_width(self):
    half = self.ref - self.lo
    self.assertAlmostEqual(self.w(self.lo - 0.125 * half), 0.5, 2)
    self.assertEqual(self.w(self.lo - 0.3 * half), 0.0)
    self.assertAlmostEqual(self.w(self.hi + 0.125 * (self.hi - self.ref)), 0.5, 2)
    self.assertEqual(self.w(self.hi + 0.3 * (self.hi - self.ref)), 0.0)

  def test_every_sign_of_a_need_for_more_ends_the_band(self):
    self.assertEqual(self.w(rel=-3.0), 0.0)  # closing fast: the braking that stops it before the lower edge is above 0.9 m/s^2
    self.assertEqual(self.w(rel=-0.3), 1.0)
    self.assertEqual(self.w(al=-1.0), 0.0)  # the lead brakes
    self.assertEqual(self.w(al=-0.2), 1.0)
    self.assertEqual(self.w(urg=0.05), 0.0)  # urgent braking
    self.assertEqual(self.w(urg=0.0), 1.0)
    self.assertEqual(self.w(v=6.0), 0.0)  # a slow ego
    self.assertEqual(self.w(rel=-27.5), 0.0)  # a nearly standing lead
    self.assertEqual(self.w(raw=0.0, other=-0.3), 0.0)  # a bound (network, anticipation) asks for 0.3 more braking
    self.assertEqual(self.w(raw=-0.2, other=-0.21), 1.0)  # ... asks for 0.01 more: no exit
    self.assertEqual(self.w(raw=0.3, other=0.1), 1.0)  # a positive bound is not a request for braking

  def test_a_value_that_is_not_a_finite_number_switches_the_band_off(self):
    nan, inf = math.nan, math.inf
    ok = dict(d=self.ref, rel=0.0, v=self.v, al=0.0, urg=0.0, lo=self.lo, ref=self.ref, hi=self.hi, raw=0.0, other=inf)

    def weight(**kw):
      a = dict(ok, **kw)
      return TN.band_weight(BAND, a['d'], a['rel'], a['v'], a['al'], a['urg'], a['lo'], a['ref'], a['hi'], a['raw'], a['other'])
    self.assertEqual(weight(), 1.0)  # other = +inf is "no bound", not a bad value
    for name in ('d', 'rel', 'v', 'al', 'urg', 'lo', 'ref', 'hi', 'raw'):
      for bad in (nan, inf, -inf):
        self.assertEqual(weight(**{name: bad}), 0.0, (name, bad))
    for bad in (nan, -inf):
      self.assertEqual(weight(other=bad), 0.0, ('other', bad))

  def test_a_slow_lead_ends_the_band_on_its_own(self):
    """the lead's speed term alone (edges very far away, so that the closing term and the distance term do not act): 3 m/s is half way from 2 to 4"""
    def w(rel):
      return TN.band_weight(BAND, self.ref, rel, 12.0, 0.0, 0.0, self.ref - 1e5, self.ref, self.ref + 1e5, 0.0, math.inf)
    self.assertAlmostEqual(w(-9.0), 0.5, 3)
    self.assertEqual(w(-10.5), 0.0)
    self.assertEqual(w(-7.0), 1.0)

  def test_bar_4_has_no_neighbour_above_its_upper_edge_mirrors_the_lower_half_width(self):
    (lo, hi), ref = edges(self.v, 4)
    self.assertAlmostEqual(hi - ref, ref - lo, 6)

  def test_the_edges_are_the_midpoints_between_the_references(self):
    r = [gap_policy_mix(self.v, TUNED_PARAMS.gap_mix[j - 1], 'flat') for j in (1, 2, 3, 4)]
    self.assertAlmostEqual(self.lo, 0.5 * (r[1] + r[2]), 6)
    self.assertAlmostEqual(self.hi, 0.5 * (r[2] + r[3]), 6)
    self.assertAlmostEqual(self.ref, r[2], 6)


class TestShape(unittest.TestCase):
  def test_the_cap_cuts_a_positive_request_by_the_weight(self):
    self.assertEqual(TN.band_shape(BAND, 3, 1.0, 0.8), 0.35)
    self.assertEqual(TN.band_shape(BAND, 3, 0.0, 0.8), 0.8)
    self.assertAlmostEqual(TN.band_shape(BAND, 3, 0.5, 0.8), 0.575)
    self.assertAlmostEqual(TN.band_shape(BAND, 4, 1.0, 0.8), 0.30)
    self.assertEqual(TN.band_shape(BAND, 3, 1.0, 0.2), 0.2)  # under the cap: untouched
    self.assertEqual(TN.band_shape(BAND, 2, 1.0, 0.8), 0.8)  # bars 1 and 2 have no band
    self.assertEqual(TN.band_shape(BAND, 1, 1.0, 0.8), 0.8)

  def test_no_braking_request_is_ever_changed(self):
    for bar in (1, 2, 3, 4):
      for w in (0.0, 0.3, 1.0):
        for r in np.linspace(-4.0, 0.0, 161):
          self.assertEqual(TN.band_shape(BAND, bar, w, float(r)), float(r))

  def test_the_shape_is_monotone_and_never_above_the_request(self):
    xs = np.linspace(-3, 1.5, 451)
    for bar in (3, 4):
      for w in (0.2, 1.0):
        ys = [TN.band_shape(BAND, bar, w, float(x)) for x in xs]
        self.assertTrue(all(b >= a - 1e-12 for a, b in zip(ys, ys[1:], strict=False)))  # a harder request from the law never gives a softer one
        self.assertTrue(all(y <= x + 1e-12 for x, y in zip(xs, ys, strict=True)))  # never more acceleration than the law asks for

  def test_band_on_follows_the_tuples(self):
    self.assertTrue(TN.band_on(BAND, 3) and TN.band_on(BAND, 4))
    self.assertFalse(TN.band_on(BAND, 2) or TN.band_on(BAND, 1) or TN.band_on(BAND, 0) or TN.band_on(BAND, 5))
    self.assertFalse(TN.band_on(OFF, 3))
    self.assertTrue(TN.band_on(tune(band_cap=(), band_ju=(0, 0, 0.2, 0)), 3))
    self.assertTrue(TN.band_on(tune(band_cap=(0, 0, 0.3, 0), band_ju=()), 3))
    self.assertFalse(TN.band_on(tune(band_cap=(0, 0, 0.3, 0), band_ju=()), 4))


def lead_following(bar, v0, wobble=0.0, period=6.0):
  """a lead at the bar's reference distance, at constant speed or with a slow speed wobble (a gentle lead)"""
  _, ref = edges(v0, bar)
  if wobble == 0.0:
    return lambda t: (ref + v0 * t, v0)
  w = 2 * math.pi / period
  return lambda t: (ref + v0 * t - wobble / w * (math.cos(w * t) - 1.0), v0 + wobble * math.sin(w * t))


class Rec(StockLikeLaw):
  """records the band weight of the main model"""
  ws: list = []

  def update(self, *a, **k):
    o = super().update(*a, **k)
    Rec.ws.append(self.model.band_w)
    return o


def run_with_weights(params, lead, T, v0, gap):
  Rec.ws = []
  with mock.patch.object(S, "StockLikeLaw", Rec):
    r = S.run(params, lead, T, v0, gap=gap, set_mph=75.0)
  r['w'] = np.array(Rec.ws)
  return r


class TestLoop(unittest.TestCase):
  def run_steady(self, params, T=30.0, bar=3, mph=65, wobble=0.0):
    v0 = mph * M
    return S.run(params, lead_following(bar, v0, wobble), T, v0, gap=bar, set_mph=75.0)

  def test_off_by_zeros_is_off_by_empty(self):
    a = self.run_steady(OFF, wobble=0.5)
    b = self.run_steady(tune(band_cap=(0, 0, 0, 0), band_ju=(0, 0, 0, 0)), wobble=0.5)
    self.assertTrue(np.array_equal(a['areq'], b['areq']))

  def test_bars_1_and_2_are_untouched(self):
    for bar in (1, 2):
      a = self.run_steady(OFF, bar=bar, wobble=0.5)
      b = self.run_steady(BAND, bar=bar, wobble=0.5)
      self.assertTrue(np.array_equal(a['areq'], b['areq']), bar)

  def test_the_band_acts_on_a_gentle_lead_in_bars_3_and_4(self):
    for bar in (3, 4):
      a = S.run(OFF, lead_following(bar, 29.0, 1.2, 5.0), 120.0, 29.0, gap=bar, set_mph=75.0)
      b = S.run(BAND, lead_following(bar, 29.0, 1.2, 5.0), 120.0, 29.0, gap=bar, set_mph=75.0)
      self.assertFalse(np.array_equal(a['areq'], b['areq']), bar)
      self.assertLess(b['areq'].max(), a['areq'].max() - 0.05, bar)  # a lower highest request

  def test_the_rate_of_rise_limit_alone_lowers_the_rise_of_the_request(self):
    """band_ju without band_cap: the steepest rise of the request over half a second is lower than without the band (the same lead, bar 3 and 4)"""
    ju_only = tune(band_cap=())
    for bar in (3, 4):
      lead = lead_following(bar, 29.0, 1.2, 5.0)
      k = int(0.5 / DT)
      slopes = []
      for params in (OFF, ju_only):
        a = S.run(params, lead, 120.0, 29.0, gap=bar, set_mph=75.0)['areq']
        slopes.append(((a[k:] - a[:-k]) / 0.5).max())
      self.assertLess(slopes[1], slopes[0] - 0.05, (bar, slopes))

  def test_the_cap_alone_lowers_the_highest_request(self):
    cap_only = tune(band_ju=())
    for bar in (3, 4):
      lead = lead_following(bar, 29.0, 1.2, 5.0)
      a = S.run(OFF, lead, 120.0, 29.0, gap=bar, set_mph=75.0)['areq']
      b = S.run(cap_only, lead, 120.0, 29.0, gap=bar, set_mph=75.0)['areq']
      self.assertLess(b.max(), a.max(), bar)
      self.assertLessEqual(b.max(), BAND.band_cap[bar - 1] + 0.1)

  def test_the_weight_rises_with_band_enter_s_and_not_before_the_target_history_is_full(self):
    r = run_with_weights(BAND, lead_following(3, 29.0), 6.0, 29.0, 3)
    ws = r['w']
    self.assertEqual(ws[:int(0.5 / DT)].max(), 0.0)  # no weight before the history of the target is full (0.5 s)
    self.assertAlmostEqual(ws[-1], 1.0, 6)
    self.assertLessEqual(np.diff(ws).max(), DT / BAND.band_enter_s + 1e-9)  # rises at 1 / band_enter_s per second
    r = run_with_weights(tune(band_enter_s=4.0), lead_following(3, 29.0), 6.0, 29.0, 3)
    self.assertLess(r['w'][int(3.0 / DT)], 1.0)
    self.assertLessEqual(np.diff(r['w']).max(), DT / 4.0 + 1e-9)

  def test_the_weight_is_zero_outside_the_band_and_at_low_speed(self):
    v0 = 29.0
    _, ref = edges(v0, 3)
    r = run_with_weights(BAND, lambda t: (ref * 1.6 + v0 * t, v0), 8.0, v0, 3)  # far behind: the car closes up, then it is outside the band
    self.assertEqual(r['w'][:int(1.0 / DT)].max(), 0.0)
    r = run_with_weights(BAND, lead_following(3, 6.0), 8.0, 6.0, 3)  # 6 m/s: below the band's speed
    self.assertEqual(r['w'].max(), 0.0)

  def test_no_step_in_the_request(self):
    """over a lead that speeds up and slows: the request never moves faster than the limits (no step at the entry or the exit of the band)"""
    r = S.run(BAND, lead_following(3, 29.0, 0.9, 6.0), 120.0, 29.0, gap=3)
    da = np.abs(np.diff(r['areq'])) / DT
    self.assertLess(da.max(), 4.0 + 1e-6)

  def test_a_hard_stop_is_identical_to_the_law_without_the_band(self):
    for bar in (3, 4):
      for mph, adec in ((45, 3.0), (65, 3.0), (65, 1.5)):
        v0 = mph * M
        lead = S.scene_stop(v0, adec)
        a = S.run(OFF, lead, 30.0, v0, gap=bar, set_mph=mph + 10)
        b = S.run(BAND, lead, 30.0, v0, gap=bar, set_mph=mph + 10)
        self.assertTrue(np.array_equal(a['areq'], b['areq']), (bar, mph, adec))  # the rise-side limits never act on a hard stop
        self.assertTrue(np.array_equal(a['x'], b['x']))


def drive_both(lead, T, v0, bar, urgency=None, net=None):
  """one plant (the one of the law without the band), two laws (controller 4: urgent braking on) fed with the same inputs: (the law without the
  band, the law with it). net(t) = the planner's request as the law's net bound (math.inf = none), urgency(t) = the planner's urgency 0 to 1. Returns the
  outputs of both per step and the band's weight"""
  laws = [StockLikeLaw(dataclasses.replace(OFF, urgent=True)), StockLikeLaw(dataclasses.replace(BAND, urgent=True))]
  cr = Cruise(enabled=True, gap=bar, main_on=True, set_speed_mph=75.0)
  n = int(T / DT)
  x, v, a = 0.0, v0, 0.0
  buf = [0.0] * S.DELAY
  nxt, tgt = 0.0, NO_TARGET
  outs = ([], [])
  ws = []
  for i in range(n):
    t = i * DT
    if t + 1e-9 >= nxt:
      nxt += 0.05
      xl, vl = lead(t)
      tgt = Target(True, TargetSource.RADAR, 1, xl - x, vl - v)
    ego = Ego(v_ego=v, v_wheels_rear=v, v_cluster_mph=v / M * 1.022, a_long_esp=a)
    ub = raw_upper_bound(OFF, radar_stale=False, force_decel=False, planner_accel=0.0)
    nb = math.inf if net is None else max(net(t), OFF.accel_min)
    ug = 0.0 if urgency is None else urgency(t)
    for k, law in enumerate(laws):
      o = law.update(1000.0 + t, tgt, ego, cr, ub, net_bound=nb, urgency=ug)
      o, _ = shape_output(o, OFF, long_active=True, gas_pressed=False)
      outs[k].append(o)
    ws.append(laws[1].model.band_w)
    buf.append(outs[0][-1].a_req_value)
    a += (S.GAIN * buf.pop(0) - a) * DT / S.TAU
    v = max(v + a * DT, 0.0)
    x += v * DT
  return outs[0], outs[1], np.array(ws)


def NET_SCENE(t):
  return -0.6 if 30.0 < t < 34.0 else math.inf


def URG_NET(t):
  return -1.8 if 30.0 < t < 31.0 else math.inf


def URG_SCENE(t):
  return 1.0 if 30.0 < t < 31.0 else 0.0


class TestTheBandNeverGivesLessBraking(unittest.TestCase):
  """the user's decision of 12-20: no additional limit on braking. The law with the band and the law without it get the same inputs (the plant follows
  the law without the band). In these scripted scenes a braking request of the law with the band is never less deep and the fall of the request is
  never slower. (Not a general law: the band does not act on the braking side directly, but through the ramp state that a slowed release leaves
  behind a LATER release can differ slightly, review MEDIUM 1: see TestSlowedRelease.)"""

  def scenes(self):
    v0 = 29.0
    for bar in (3, 4):
      _, ref = edges(v0, bar)
      yield f'gentle wobble bar {bar}', bar, lead_following(bar, v0, 0.6, 7.0), v0, 120.0, None
      yield f'stronger wobble bar {bar}', bar, lead_following(bar, v0, 1.2, 5.0), v0, 120.0, None
      yield f'hard stop bar {bar}', bar, S.scene_stop(v0, 3.0, t_brake=15.0), v0, 40.0, None
      yield f'mild stop bar {bar}', bar, S.scene_stop(v0, 0.8, t_brake=15.0), v0, 60.0, None

      def pull(t, ref=ref):
        return ref + v0 * t + (0.25 * (t - 10) ** 2 if t > 10 else 0.0), v0 + (0.5 * (t - 10) if t > 10 else 0.0)
      yield f'pull-away bar {bar}', bar, pull, v0, 50.0, None
      yield f'cut-in bar {bar}', bar, (lambda t, ref=ref: (ref * (0.45 if t > 20 else 1.0) + v0 * t, v0)), v0, 60.0, None
      # a request of the network that comes and goes over the band's run: a bound that asks for braking
      yield f'network bound bar {bar}', bar, lead_following(bar, v0, 0.6, 7.0), v0, 80.0, NET_SCENE
      yield f'urgency bar {bar}', bar, lead_following(bar, v0, 0.6, 7.0), v0, 80.0, URG_NET, URG_SCENE

  def test_every_scene(self):
    for name, bar, lead, v0, T, net, *urg in self.scenes():
      with self.subTest(name):
        off, on, ws = drive_both(lead, T, v0, bar, net=net, urgency=urg[0] if urg else None)
        a0 = np.array([o.a_req_value for o in off])
        a1 = np.array([o.a_req_value for o in on])
        # never more request than without the band; the only excess is one step of the request's rounding (0.01) in a positive request
        self.assertLessEqual((a1 - a0).max(), 0.0101)
        brake = a0 < 0.0
        self.assertLessEqual((a1 - a0)[brake].max() if brake.any() else 0.0, 1e-9)  # a braking request is never smaller
        self.assertLessEqual(a1[a1 < 0.0].max() if (a1 < 0.0).any() else -1.0, a0[a1 < 0.0].max() + 1e-9 if (a1 < 0.0).any() else 0.0)
        self.assertTrue(np.array_equal(np.array([o.jerk_lower for o in off]), np.array([o.jerk_lower for o in on])))  # the fall's limit is the same
        k = int(np.argmax(ws > 0.0)) if (ws > 0.0).any() else len(ws)
        self.assertTrue(np.array_equal(a0[:k], a1[:k]))  # until the weight is first above 0 the two laws are the same

  def test_the_network_and_urgency_scenes_are_real(self):
    """the planner's request and urgency really reach the laws: the two scenes differ from the gentle wobble they are made of (a deeper brake, and
    a fall at the urgent rate), and the band's weight goes to 0 at the urgency"""
    scenes = {name: (bar, lead, v0, T, net, urg) for name, bar, lead, v0, T, net, *urg in self.scenes() for urg in [urg[0] if urg else None]}
    runs = {}
    for name in ('gentle wobble bar 3', 'network bound bar 3', 'urgency bar 3'):
      bar, lead, v0, T, net, urg = scenes[name]
      off, on, ws = drive_both(lead, T, v0, bar, net=net, urgency=urg)
      runs[name] = (np.array([o.a_req_value for o in off]), np.array([o.a_req_value for o in on]), ws)
    gentle, network, urgent = runs['gentle wobble bar 3'], runs['network bound bar 3'], runs['urgency bar 3']
    self.assertLess(network[0].min(), gentle[0].min() - 0.3)
    self.assertLess(urgent[0].min(), gentle[0].min() - 0.5)
    self.assertLess(np.diff(urgent[0]).min(), np.diff(gentle[0]).min() - 0.05)  # the urgent rate of fall
    k = int(30.5 / DT)
    self.assertEqual(urgent[2][k], 0.0)  # the band is off while the urgency is on ...
    self.assertGreater(urgent[2][k - int(5.0 / DT)], 0.5)  # ... and was on before
    self.assertEqual(network[2][int(32.0 / DT)], 0.0)  # ... and for a network request that brakes more than the law

  def test_the_band_does_act_in_these_scenes(self):
    """the check above has teeth: in the gentle scenes the two laws differ and the band's weight is on"""
    for bar in (3, 4):
      off, on, ws = drive_both(lead_following(bar, 29.0, 1.2, 5.0), 120.0, 29.0, bar)
      a0 = np.array([o.a_req_value for o in off])
      a1 = np.array([o.a_req_value for o in on])
      self.assertGreater(ws.max(), 0.99)
      self.assertGreater((a0 - a1).max(), 0.05)

  def test_a_falling_request_falls_as_fast_as_without_the_band(self):
    """the largest drop of the request in one step is the same or larger with the band, over the scenes with a brake"""
    for name, bar, lead, v0, T, net, *urg in self.scenes():
      with self.subTest(name):
        off, on, _ = drive_both(lead, T, v0, bar, net=net, urgency=urg[0] if urg else None)
        a0 = np.array([o.a_req_value for o in off])
        a1 = np.array([o.a_req_value for o in on])
        self.assertGreaterEqual(np.diff(a1).min(), np.diff(a0).min() - 1e-9)


class TestSlowedRelease(unittest.TestCase):
  """Review MEDIUM 1, ACCEPTED for now and documented here. band_ju also slows the release of a brake. When the unbanded law has reached 0 and the
  banded one has not, the banded law does not reset rel_peak (the deepest request of the brake that is on), so a LATER brake's release can start at
  the faster rate of the old, deeper peak: for about a second the banded request is above the unbanded one (less braking) in that release phase.
  The reviewer's fuzz: 62 of 6000 scenes, at most 0.31 m/s^2 for about 0.5 s; 0 frames in 340k real frames of controller 4; the onset of a brake is
  never later. Scene: a steady lead in the band, the planner's request -1.44 for 1.75 s (a brake), then +0.13 (a release, 2.78 s), then -0.53 for
  1.53 s (a second, shallower brake), then none (its release). If the deficit is seen on a drive, option (b): in law.py give band_ju only to a request
  that is not below 0 (`and self.areq >= 0.0` on the ju limit); then this scene has no deficit and the lower bound of the first test goes."""
  T1, D1, B1, GAP, D2, B2 = 23.0, 1.75, -1.44, 2.78, 1.53, -0.53
  T2 = T1 + D1 + GAP

  def net(self, t):
    if self.T1 < t < self.T1 + self.D1:
      return self.B1
    if self.T1 + self.D1 <= t < self.T2:
      return 0.13
    if self.T2 < t < self.T2 + self.D2:
      return self.B2
    return math.inf

  def run_scene(self):
    off, on, ws = drive_both(lead_following(3, 29.0, 0.47, 6.58), 50.0, 29.0, 3, net=self.net)
    return np.array([o.a_req_value for o in off]), np.array([o.a_req_value for o in on]), ws

  def test_the_deficit_is_in_the_release_of_the_second_brake_and_is_bounded(self):
    a0, a1, _ = self.run_scene()
    deficit = np.maximum(-a0, 0.0) - np.maximum(-a1, 0.0)  # > 0: the banded law brakes less
    self.assertGreater(deficit.max(), 0.1)  # it is there (option (b) would remove it)
    self.assertLessEqual(deficit.max(), 0.35)  # what the fuzz found at most (0.31)
    frames = np.flatnonzero(deficit > 0.011) * DT
    t_end = self.T2 + self.D2
    self.assertGreaterEqual(frames.min(), t_end - 0.1)  # only in the release of the second brake ...
    self.assertLessEqual(frames.max(), t_end + 2.5)  # ... and for about a second

  def test_the_onset_of_the_new_brake_is_not_later_and_the_planner_bound_holds(self):
    a0, a1, _ = self.run_scene()
    i = int(self.T2 / DT)
    for thr in (-0.1, -0.3, -0.5):
      k0, k1 = np.flatnonzero(a0[i:] <= thr)[0], np.flatnonzero(a1[i:] <= thr)[0]
      self.assertLessEqual(k1, k0, thr)  # the banded request crosses the level at the same time or earlier
    j, j2 = int((self.T2 + 1.0) / DT), int((self.T2 + self.D2) / DT)
    self.assertLessEqual(a1[j:j2].max(), self.B2 + 0.011)  # the request never rises above the planner's bound while that holds
    self.assertGreaterEqual(a1.min(), a0.min() - 0.011)  # the deepest request is the same: the band does not brake harder
    self.assertLessEqual(a1.min(), a0.min() + 0.011)


class Stepper:
  """the law with a steady ego and a steady target (open loop), stepped at 50 Hz; w is the band's weight of the main model"""
  def __init__(self, params=BAND, bar=3, v=29.0):
    self.law = StockLikeLaw(params)
    self.v, self.bar, self.t = v, bar, 0.0
    self.w = []

  def run(self, n, d, rel=0.0, gas=False, enabled=True, main_on=True, net=math.inf, urgency=0.0, bar=None):
    cr = Cruise(enabled=enabled, gap=bar or self.bar, main_on=main_on, set_speed_mph=75.0)
    for _ in range(n):
      ego = Ego(v_ego=self.v, v_wheels_rear=self.v, v_cluster_mph=self.v / M * 1.022, a_long_esp=0.0, gas_pressed=gas)
      o = self.law.update(1000.0 + self.t, Target(True, TargetSource.RADAR, 1, d, rel), ego, cr, raw_upper_bound(BAND, radar_stale=False, force_decel=False,
                          planner_accel=0.0), net_bound=net, urgency=urgency)
      self.t += DT
      self.w.append(self.law.model.band_w)
    return o


class TestBandInTheLaw(unittest.TestCase):
  def test_the_weight_is_1_inside_the_band_and_0_outside_for_bars_3_and_4(self):
    for bar in (3, 4):
      (lo, hi), ref = edges(29.0, bar)
      half_lo, half_hi = ref - lo, hi - ref
      for d, want in ((ref, 1.0), (lo + 0.3, 1.0), (hi - 0.3, 1.0), (lo - 0.4 * half_lo, 0.0), (hi + 0.4 * half_hi, 0.0)):
        st = Stepper(bar=bar)
        st.run(int(4.0 / DT), d)
        self.assertEqual(st.w[-1], want, (bar, d, lo, hi))

  def test_the_edges_are_those_of_the_tuned_mix_not_of_the_cars_level(self):
    """bar 3's band lower edge is the midpoint to bar 2's mixed reference; at the car's own levels it would be elsewhere"""
    v = 29.0
    (lo, hi), ref = edges(v, 3)
    own = [gap_policy(v, j, 'flat') for j in (1, 2, 3, 4)]
    self.assertGreater(abs(0.5 * (own[1] + own[2]) - lo), 0.8)  # the test point below is inside by the cars' levels and outside by the mix
    d = lo - 0.35 * (ref - lo)
    self.assertEqual(self.weight(3, d), 0.0)
    d = hi + 0.35 * (hi - ref)
    self.assertEqual(self.weight(3, d), 0.0)
    self.assertEqual(self.weight(3, lo + 0.2), 1.0)

  def weight(self, bar, d, **kw):
    st = Stepper(bar=bar)
    st.run(int(4.0 / DT), d, **kw)
    return st.w[-1]

  def test_the_weight_goes_to_0_at_once_on_a_sign_of_a_need_for_more(self):
    _, ref = edges(29.0, 3)
    for name, kw in (('urgency', dict(urgency=0.05)), ('a network request that brakes more', dict(net=-0.5)), ('gas', dict(gas=True)),
                     ('not engaged', dict(enabled=False)), ('main switch off', dict(main_on=False)), ('bar 2', dict(bar=2)),
                     ('closing fast', dict(rel=-4.0))):
      st = Stepper(bar=3)
      st.run(int(4.0 / DT), ref)
      self.assertEqual(st.w[-1], 1.0, name)
      st.run(1 if 'closing' not in name else 12, ref, **kw)  # (the track goes through the input stage's delay of a few frames)
      self.assertEqual(st.w[-1], 0.0, name)

  def test_after_a_gas_override_the_weight_comes_back_slowly(self):
    _, ref = edges(29.0, 3)
    st = Stepper(bar=3)
    st.run(int(4.0 / DT), ref)
    st.run(5, ref, gas=True)
    self.assertEqual(st.w[-1], 0.0)
    st.run(int(1.0 / DT), ref)
    self.assertAlmostEqual(st.w[-1], 0.5, 2)  # up again at 1 / band_enter_s per second
    st.run(int(3.0 / DT), ref)
    self.assertEqual(st.w[-1], 1.0)

  def test_the_anticipation_ends_the_band_a_little_before_the_closing_term_does(self):
    """a closing speed at which the anticipation (item 3) asks for more braking than the law by a margin: the weight is lower with it than without it
    (found by a random scan of steady closings: 17.2 m/s, bar 3, 36.9 m behind, closing at 1.95 m/s)"""
    st = Stepper(bar=3, v=17.2)
    st.run(200, 36.9, rel=-1.95)
    no_ant = Stepper(params=tune(ant_k=0.0), bar=3, v=17.2)
    no_ant.run(200, 36.9, rel=-1.95)
    self.assertLess(st.w[-1], no_ant.w[-1] - 0.1)
    self.assertLess(st.w[-1], 1.0)

  def test_a_new_start_begins_at_0(self):
    _, ref = edges(29.0, 3)
    st = Stepper(bar=3)
    st.run(int(4.0 / DT), ref)
    st.run(3, ref, enabled=False)
    st.run(1, ref)  # engaged again
    self.assertEqual(st.w[-1], 0.0)
    st.run(int(0.6 / DT), ref)
    self.assertLess(st.w[-1], 0.5)

  def test_the_reset_of_the_law_clears_the_weight_of_both_models(self):
    _, ref = edges(29.0, 3)
    st = Stepper(bar=3)
    st.run(int(4.0 / DT), ref)
    self.assertEqual((st.law.model.band_w, st.law.shadow.band_w), (1.0, 1.0))
    st.law.reset()
    self.assertEqual((st.law.model.band_w, st.law.shadow.band_w), (0.0, 0.0))


class TestAnticipationReference(unittest.TestCase):
  """the anticipation (item 3) closes the gap to the reference distance of the LEAD's own speed. In the tuned set that reference is the bar's mix of the
  car's levels (gap_policy_mix with the tuned rows), not the car's own level (gap_policy): the two differ at bars 2, 3 and 4. Pinned here (review
  item L10 of the bar-4 work); the band's own anticipation bound uses the same reference."""

  def calls(self, bar):
    v0 = 29.0
    _, ref = edges(v0, bar)
    seen = []
    v_ego = []
    real, real_update = TN.anticipation, StockAccel.update

    def update(self, **kw):
      v_ego.append(kw['v'])
      return real_update(self, **kw)

    def spy(p, d, rel, ref_lead):
      seen.append((v_ego[-1], rel, ref_lead))
      return real(p, d, rel, ref_lead)
    with mock.patch.object(TN, "anticipation", spy), mock.patch.object(StockAccel, "update", update):
      S.run(TUNED_PARAMS, lambda t: (ref * 1.4 + v0 * t - 1.5 * t, v0 - 1.5), 8.0, v0, gap=bar, set_mph=75.0)
    return seen

  def test_the_reference_of_the_lead_is_the_tuned_mix(self):
    for bar in (1, 2, 3, 4):
      seen = self.calls(bar)
      self.assertGreater(len(seen), 100, bar)
      differs = 0
      for v, rel, ref_lead in seen:
        vl = max(v + rel, 0.0)
        self.assertEqual(ref_lead, gap_policy_mix(vl, TUNED_PARAMS.gap_mix[bar - 1], 'flat'), bar)
        differs += ref_lead != gap_policy(vl, bar, 'flat')
      if bar > 1:
        self.assertGreater(differs, 100, bar)  # the pin has teeth: the car's own level would give another distance
      else:
        self.assertEqual(differs, 0)  # bar 1 is the car's level 1


if __name__ == '__main__':
  unittest.main()
