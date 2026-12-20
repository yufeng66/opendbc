"""
Item 10 of the tuned controllers: softer LIGHT braking at bar 4 (option "B", user decision of 12-20). Two parts, both for bar 4 only:
  - a braking request lighter than 1.5 m/s^2 is lowered by up to brk_k = 30 % (in full up to 0.8, fading out to nothing at 1.5);
  - while the law's own request is lighter than 0.6 m/s^2 of braking, the rate of fall of the request is lowered toward brk_jl = 0.30 m/s^3.
Both follow one weight that is 1 while the car sits close to the bar's reference distance and nothing asks for more braking, and 0 at once on any sign
of a need. The safety rules of the orchestrator (R1 to R4) are tested here, each proven by a mutation (untracked/stockacc_build/decel_build/DESIGN.md):
  R1 the network's and the anticipation's own requests are never softened and never slowed
  R2 any urgency, any non-finite input, bars 1-3, the copy, braking deeper than 1.5, the kill switch: the law is as without the item
  R3 the live tune keys, validated
  R4 the band (item 9) and its tests are unchanged (test_stock_acc_band.py runs with the item off)
"""
import contextlib
import dataclasses
import math
import unittest
from unittest import mock

import numpy as np

from opendbc.car.carlog import carlog
from opendbc.sunnypilot.car.hyundai.stock_acc import tuning as TN
from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import Cruise, Ego
from opendbc.sunnypilot.car.hyundai.stock_acc.law import StockLikeLaw
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNABLE, TUNED_PARAMS, apply_live_tune
from opendbc.sunnypilot.car.hyundai.stock_acc.shaping import raw_upper_bound, shape_output
from opendbc.sunnypilot.car.hyundai.stock_acc.target import NO_TARGET, Target, TargetSource
from opendbc.sunnypilot.car.hyundai.tests import stock_acc_sim as S
from opendbc.sunnypilot.car.hyundai.tests.test_stock_acc_band import edges, lead_following
from opendbc.sunnypilot.car.hyundai.tests.test_stock_acc_tuned import make_car

M = S.MPH
DT = S.DT
C4 = dataclasses.replace(TUNED_PARAMS, net_mode=2, urgent=True)  # controller 4 as it runs (item 10 on)
OFF = dataclasses.replace(C4, decel_soft=False)                   # the same without item 10
V = 29.0                                                          # 65 mph
(LO, HI), REF = edges(V, 4)
HW = REF - LO


class Rig:
  """the law with a steady ego and a given target (open loop), 50 Hz. log: (raw, areq, jerk_lower, brk_w, brkjl_w, lift) of every step"""
  def __init__(self, params=C4, bar=4, v=V):
    self.law = StockLikeLaw(params)
    self.v, self.bar, self.t = v, bar, 0.0
    self.log = []
    self.main = []  # the main model's request after the step

  def run(self, n, d, rel=0.0, net=math.inf, urgency=0.0, gas=False, enabled=True, moving=False, raw_max=None):
    cr = Cruise(enabled=enabled, long_active=enabled, set_speed=75.0 * M, gap=self.bar, main_on=True, set_speed_mph=75.0)
    o = None
    for _ in range(n):
      ego = Ego(v_ego=self.v, v_wheels_rear=self.v, v_cluster_mph=self.v / M * 1.022, a_long_esp=0.0, gas_pressed=gas)
      o = self.law.update(1000.0 + self.t, Target(True, TargetSource.RADAR, 1, d, rel), ego, cr,
                          raw_upper_bound(OFF, radar_stale=False, force_decel=False, planner_accel=0.0) if raw_max is None else raw_max,
                          net_bound=net, urgency=urgency)
      self.t += DT
      m = self.law.model
      self.log.append((o.a_req_raw, o.a_req_value, o.jerk_lower, m.brk_w, m.brkjl_w, m.lift))
      self.main.append(m.areq)
      if moving:
        d += rel * DT  # the gap follows the closing speed (no jump of the track)
    return o


def col(rig, k, start=0):
  return np.array([x[k] for x in rig.log[start:]])


def drive_pair(lead, T, v0, bar, params=(OFF, C4), urgency=None, net=None):
  """closed loop: one plant (the one of the first law), the laws fed with the same inputs. Returns per law: (areq, jerk_lower, raw) arrays"""
  laws = [StockLikeLaw(p) for p in params]
  cr = Cruise(enabled=True, long_active=True, set_speed=75.0 * M, gap=bar, main_on=True, set_speed_mph=75.0)
  n = int(T / DT)
  x, v, a = 0.0, v0, 0.0
  buf = [0.0] * S.DELAY
  nxt, tgt = 0.0, NO_TARGET
  outs = [[] for _ in laws]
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
    buf.append(outs[0][-1].a_req_value)
    a += (S.GAIN * buf.pop(0) - a) * DT / S.TAU
    v = max(v + a * DT, 0.0)
    x += v * DT
  return [(np.array([o.a_req_value for o in os]), np.array([o.jerk_lower for o in os]), np.array([o.a_req_raw for o in os])) for os in outs]


def same(a, b):
  return all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


class TestParams(unittest.TestCase):
  def test_defaults(self):
    self.assertEqual((DEFAULT_PARAMS.decel_soft, DEFAULT_PARAMS.brk_k, DEFAULT_PARAMS.brk_jl), (False, (), ()))  # the copy (controller 2)
    self.assertEqual((TUNED_PARAMS.decel_soft, TUNED_PARAMS.brk_k, TUNED_PARAMS.brk_jl), (True, (0.0, 0.0, 0.0, 0.3), (0.0, 0.0, 0.0, 0.3)))
    self.assertEqual((TN.BRK_BAR, TN.BRK_LO, TN.BRK_HI, TN.BRK_JL_HI), (4, 0.8, 1.5, 0.6))
    self.assertEqual((TN.BRK_X, TN.BRK_XF, TN.BRK_Q_ON, TN.BRK_Q_OFF, TN.BRK_AL_ON, TN.BRK_AL_OFF), (0.3, 0.25, 2.0, 4.0, -1.0, -2.0))
    self.assertEqual((TN.BRK_JL_AL_ON, TN.BRK_JL_AL_OFF, TN.BRK_ENTER_S), (-1.5, -3.0, 2.0))

  def test_live_tune_accepts_good_values(self):
    ok = apply_live_tune(TUNED_PARAMS, '{"brk_k": [0, 0, 0, 0.5], "brk_jl": [0, 0, 0, 1.0]}')
    self.assertEqual((ok.brk_k, ok.brk_jl), ((0.0, 0.0, 0.0, 0.5), (0.0, 0.0, 0.0, 1.0)))
    low = apply_live_tune(TUNED_PARAMS, '{"brk_k": [0, 0, 0, 0.05], "brk_jl": [0, 0, 0, 0.2]}')
    self.assertEqual((low.brk_k, low.brk_jl), ((0.0, 0.0, 0.0, 0.05), (0.0, 0.0, 0.0, 0.2)))
    zero = apply_live_tune(TUNED_PARAMS, '{"brk_k": [0, 0, 0, 0], "brk_jl": [0, 0, 0, 0]}')
    self.assertEqual((zero.brk_k, zero.brk_jl), ((0.0,) * 4, (0.0,) * 4))
    off = apply_live_tune(TUNED_PARAMS, '{"brk_k": [], "brk_jl": []}')
    self.assertEqual((off.brk_k, off.brk_jl), ((), ()))

  def test_live_tune_refuses_bad_values_keeps_the_default_and_logs_the_key(self):
    bad = {"brk_k": ('[0, 0, 0.3, 0.3]', '[0.1, 0, 0, 0.3]', '[0, 0.2, 0, 0.3]', '[0.3, 0.3, 0.3, 0.3]',  # bars 1-3 must be 0 (bar 3 cannot take it)
                     '[0, 0, 0, 0.51]', '[0, 0, 0, 2]', '[0, 0, 0, -0.1]', '[0, 0, 0]', '[0, 0, 0, 0, 0]', '[0, 0, 0, true]', '[0, 0, 0, null]',
                     '[0, 0, 0, "0.3"]', '"x"', '0.3', '{"4": 0.3}'),
           "brk_jl": ('[0, 0, 0.3, 0.3]', '[0.3, 0, 0, 0.3]', '[0, 0.3, 0, 0.3]', '[0, 0, 0, 0.19]', '[0, 0, 0, 0.1]', '[0, 0, 0, 1.01]', '[0, 0, 0, 5]',
                      '[0, 0, 0, -0.3]', '[0, 0, 0]', '[0, 0, 0, true]', '[0, 0, 0, null]', '0.3', '"x"'),
           "decel_soft": ('0', '1', '"false"', 'null', '[]', '"off"')}
    for key, texts in bad.items():
      for text in texts:
        with self.subTest(key=key, value=text), mock.patch.object(carlog, "error") as err:
          got = apply_live_tune(TUNED_PARAMS, '{"%s": %s}' % (key, text))
          self.assertEqual((got.decel_soft, got.brk_k, got.brk_jl), (TUNED_PARAMS.decel_soft, TUNED_PARAMS.brk_k, TUNED_PARAMS.brk_jl))
          self.assertEqual(err.call_count, 1)  # one error line that names the key
          self.assertEqual(err.call_args.args[0]["key"], key)

  def test_nan_and_infinity_are_refused_by_the_json_reader(self):
    for text in ('{"brk_k": [0, 0, 0, NaN]}', '{"brk_jl": [0, 0, 0, Infinity]}', '{"brk_k": [0, 0, 0, -Infinity], "decel_soft": false}'):
      with self.subTest(text), mock.patch.object(carlog, "error") as err:
        self.assertEqual(apply_live_tune(TUNED_PARAMS, text), TUNED_PARAMS)  # the whole tune is ignored
        self.assertEqual(err.call_args.args[0]["key"], "<json>")

  def test_a_bad_key_does_not_spoil_the_good_ones(self):
    with mock.patch.object(carlog, "error"):
      got = apply_live_tune(TUNED_PARAMS, '{"brk_k": [0, 0, 0.3, 0.3], "brk_jl": [0, 0, 0, 0.5]}')
    self.assertEqual(got.brk_k, TUNED_PARAMS.brk_k)
    self.assertEqual(got.brk_jl, (0.0, 0.0, 0.0, 0.5))

  def test_the_kill_switch(self):
    self.assertFalse(apply_live_tune(TUNED_PARAMS, '{"decel_soft": false}').decel_soft)
    self.assertTrue(apply_live_tune(TUNED_PARAMS, '{"decel_soft": true}').decel_soft)
    self.assertTrue(apply_live_tune(TUNED_PARAMS, '{"net_mode": 2}').decel_soft)  # on unless the tune says false
    for key in ("decel_soft", "brk_k", "brk_jl"):
      self.assertIn(key, TUNABLE)
      self.assertIn(key, {f.name for f in dataclasses.fields(TUNED_PARAMS)})

  def test_the_cards_set(self):
    """controller 4 and 3 start with the item on, the kill switch turns it off, controller 2 never has it (and never reads the tune)"""
    for mode in ("2", "3"):
      p = make_car(mode).CC.stock_acc.params
      self.assertEqual((p.decel_soft, p.brk_k, p.brk_jl), (True, (0.0, 0.0, 0.0, 0.3), (0.0, 0.0, 0.0, 0.3)), mode)
      self.assertFalse(make_car(mode, tune='{"decel_soft": false}').CC.stock_acc.params.decel_soft, mode)
      self.assertEqual(make_car(mode, tune='{"brk_k": [0, 0, 0, 0.2]}').CC.stock_acc.params.brk_k, (0.0, 0.0, 0.0, 0.2), mode)
    copy = make_car("1", tune='{"decel_soft": true, "brk_k": [0, 0, 0, 0.5]}').CC.stock_acc.params
    self.assertEqual((copy.decel_soft, copy.brk_k, copy.brk_jl), (False, (), ()))


class TestWeight(unittest.TestCase):
  def w(self, d=REF, rel=0.0, al=0.0, urg=0.0, raw=0.0, other=math.inf, v=V, al_on=TN.BRK_AL_ON, al_off=TN.BRK_AL_OFF):
    return TN.brake_weight(TUNED_PARAMS, d, rel, v, al, urg, LO, REF, HI, raw, other, al_on, al_off)

  def test_inside_in_full_down_to_0_3_half_widths_below_the_reference(self):
    for d in (REF + 0.1, REF, REF - 0.2 * HW, REF - 0.3 * HW, HI - 0.1, HI):
      self.assertEqual(self.w(d), 1.0, d)

  def test_the_gap_term_below_it_falls_over_a_quarter_of_the_half_width(self):
    self.assertAlmostEqual(self.w(REF - 0.3 * HW - 0.125 * HW), 0.5, 6)
    self.assertEqual(self.w(REF - 0.3 * HW - 0.25 * HW), 0.0)
    self.assertEqual(self.w(LO - 1.0), 0.0)

  def test_above_the_upper_edge_it_fades_as_the_band_does(self):
    self.assertAlmostEqual(self.w(HI + 0.125 * (HI - REF)), 0.5, 6)
    self.assertEqual(self.w(HI + 0.3 * (HI - REF)), 0.0)

  def test_closing_needs_twice_the_bands_closing_to_end_the_weight(self):
    """the weight is 1 up to a closing need of 2.0 (against 0.4 in the band), 0.5 at 3.0, 0 from 4.0"""
    def rel_for(q):  # d = REF: the braking floor term q = c^2 / (2 (d - lo)) / 0.5
      return -math.sqrt(q * 0.5 * 2.0 * (REF - LO))
    self.assertEqual(self.w(rel=rel_for(1.9)), 1.0)
    self.assertAlmostEqual(self.w(rel=rel_for(3.0)), 0.5, 6)
    self.assertEqual(self.w(rel=rel_for(4.1)), 0.0)
    self.assertLess(TN.band_weight(TUNED_PARAMS, REF, rel_for(3.0), V, 0.0, 0.0, LO, REF, HI, 0.0, math.inf), 0.01)  # the band's own weight is 0 there

  def test_the_leads_braking_ends_the_softening_between_1_and_2_and_the_fall_limit_between_1_5_and_3(self):
    self.assertEqual(self.w(al=-0.9), 1.0)
    self.assertAlmostEqual(self.w(al=-1.5), 0.5, 6)
    self.assertEqual(self.w(al=-2.0), 0.0)
    jl = dict(al_on=TN.BRK_JL_AL_ON, al_off=TN.BRK_JL_AL_OFF)
    self.assertEqual(self.w(al=-1.4, **jl), 1.0)
    self.assertAlmostEqual(self.w(al=-2.25, **jl), 0.5, 6)
    self.assertEqual(self.w(al=-3.0, **jl), 0.0)

  def test_any_urgency_gives_zero(self):
    """the band's weight only fades over urgency 0 to 0.05; here 0.001 is already off"""
    self.assertEqual(self.w(urg=0.0), 1.0)
    for u in (1e-9, 0.001, 0.01, 0.05, 0.5, 1.0):
      self.assertEqual(self.w(urg=u), 0.0, u)
    self.assertGreater(TN.band_weight(TUNED_PARAMS, REF, 0.0, V, 0.0, 0.001, LO, REF, HI, 0.0, math.inf), 0.9)

  def test_slow_ego_and_slow_lead_end_it(self):
    self.assertEqual(self.w(v=6.9), 0.0)
    self.assertAlmostEqual(self.w(v=8.5), 0.5, 6)
    self.assertEqual(self.w(v=10.0), 1.0)
    sl = TN.brake_weight(TUNED_PARAMS, REF, -9.0, 12.0, 0.0, 0.0, REF - 1e5, REF, REF + 1e5, 0.0, math.inf)  # lead at 3 m/s: half way from 2 to 4
    self.assertAlmostEqual(sl, 0.5, 3)
    self.assertEqual(TN.brake_weight(TUNED_PARAMS, REF, -10.5, 12.0, 0.0, 0.0, REF - 1e5, REF, REF + 1e5, 0.0, math.inf), 0.0)

  def test_a_bound_that_brakes_more_than_the_law_fades_it_out(self):
    self.assertEqual(self.w(raw=-0.2, other=-0.21), 1.0)
    self.assertAlmostEqual(self.w(raw=-0.2, other=-0.3), 1.0 - (0.1 - 0.03) / 0.12, 6)
    self.assertEqual(self.w(raw=-0.2, other=-0.4), 0.0)
    self.assertEqual(self.w(raw=-0.2, other=0.2), 1.0)  # a positive bound is not a request for braking
    self.assertEqual(self.w(raw=-0.2, other=math.inf), 1.0)

  def test_a_value_that_is_not_a_finite_number_gives_zero(self):
    nan, inf = math.nan, math.inf
    ok = dict(d=REF, rel=0.0, v=V, al=0.0, urg=0.0, lo=LO, ref=REF, hi=HI, raw=0.0, other=inf)

    def weight(**kw):
      a = dict(ok, **kw)
      return TN.brake_weight(TUNED_PARAMS, a['d'], a['rel'], a['v'], a['al'], a['urg'], a['lo'], a['ref'], a['hi'], a['raw'], a['other'])
    self.assertEqual(weight(), 1.0)
    for name in ('d', 'rel', 'v', 'al', 'urg', 'lo', 'ref', 'hi', 'raw'):
      for bad in (nan, inf, -inf):
        self.assertEqual(weight(**{name: bad}), 0.0, (name, bad))
    for bad in (nan, -inf):
      self.assertEqual(weight(other=bad), 0.0, ('other', bad))


class TestSoften(unittest.TestCase):
  def f(self, raw, w=1.0, bar=4, params=TUNED_PARAMS):
    return TN.brake_soften(params, bar, w, raw)

  def test_values(self):
    self.assertAlmostEqual(self.f(-0.5), -0.35, 9)        # 30 % off
    self.assertAlmostEqual(self.f(-0.8), -0.56, 9)        # in full up to 0.8
    self.assertAlmostEqual(self.f(-1.15), -1.15 * 0.85, 9)  # s = 0.5 half way: 15 % off
    self.assertAlmostEqual(self.f(-1.4), -1.4 * (1 - 0.3 * (0.1 / 0.7)), 9)
    self.assertAlmostEqual(self.f(-0.5, w=0.5), -0.425, 9)  # half the weight, half the softening
    self.assertEqual(self.f(-0.5, w=0.0), -0.5)

  def test_nothing_from_1_5_on_and_nothing_for_a_request_that_is_not_braking(self):
    for r in (-1.5, -1.51, -2.0, -3.5, -12.0):
      self.assertEqual(self.f(r), r)
    for r in (0.0, 0.01, 0.5, 2.0):
      self.assertEqual(self.f(r), r)

  def test_bars_1_to_3_and_the_kill_switch_are_untouched_even_with_a_value_in_the_tuple(self):
    hand = dataclasses.replace(TUNED_PARAMS, brk_k=(0.3, 0.3, 0.3, 0.3))
    for bar in (0, 1, 2, 3, 5):
      for r in np.linspace(-2.0, 0.5, 51):
        self.assertEqual(TN.brake_soften(hand, bar, 1.0, float(r)), float(r))
    off = dataclasses.replace(TUNED_PARAMS, decel_soft=False)
    self.assertEqual(TN.brake_soften(off, 4, 1.0, -0.5), -0.5)
    self.assertEqual(TN.brake_soften(DEFAULT_PARAMS, 4, 1.0, -0.5), -0.5)
    self.assertEqual(TN.brake_soften(dataclasses.replace(TUNED_PARAMS, brk_k=()), 4, 1.0, -0.5), -0.5)

  def test_never_deeper_never_above_zero_monotone_and_at_most_30_percent(self):
    xs = np.linspace(-3.0, 0.0, 3001)
    for w in (0.2, 1.0):
      ys = np.array([self.f(float(x), w) for x in xs])
      self.assertTrue(np.all(ys >= xs - 1e-12))                      # never more braking than the law's
      self.assertTrue(np.all(ys <= 1e-12))                           # never above 0
      self.assertTrue(np.all(np.diff(ys) >= -1e-12))                 # a deeper request from the law is never a lighter one
      self.assertTrue(np.all(ys <= xs * (1.0 - 0.3 * w) + 1e-9))    # at most brk_k x w of the braking is taken off
      self.assertGreater(np.max(ys - xs), 0.3 * w * 0.79)           # (and the 30 % is really reached: 0.24 m/s^2 at 0.8 for w = 1)

  def test_the_fall_limit_and_the_switch_by_bar(self):
    self.assertEqual(TN.fall_limit(TUNED_PARAMS, 4), 0.3)
    for bar in (0, 1, 2, 3, 5):
      self.assertEqual(TN.fall_limit(TUNED_PARAMS, bar), 0.0)
      self.assertEqual(TN.fall_limit(dataclasses.replace(TUNED_PARAMS, brk_jl=(0.3,) * 4), bar), 0.0)
    self.assertEqual(TN.fall_limit(dataclasses.replace(TUNED_PARAMS, decel_soft=False), 4), 0.0)
    self.assertTrue(TN.soft_on(TUNED_PARAMS, 4))
    self.assertFalse(any(TN.soft_on(TUNED_PARAMS, b) for b in (0, 1, 2, 3, 5)))
    hand = dataclasses.replace(TUNED_PARAMS, brk_k=(0.3,) * 4, brk_jl=(0.3,) * 4)  # (not a tune: the tune cannot have it)
    self.assertFalse(any(TN.soft_on(hand, b) for b in (0, 1, 2, 3, 5)))
    self.assertFalse(TN.soft_on(dataclasses.replace(TUNED_PARAMS, decel_soft=False), 4))
    self.assertFalse(TN.soft_on(DEFAULT_PARAMS, 4))
    self.assertFalse(TN.soft_on(dataclasses.replace(TUNED_PARAMS, brk_k=(), brk_jl=()), 4))
    self.assertTrue(TN.soft_on(dataclasses.replace(TUNED_PARAMS, brk_k=(), brk_jl=(0, 0, 0, 0.3)), 4))
    self.assertTrue(TN.soft_on(dataclasses.replace(TUNED_PARAMS, brk_jl=(), brk_k=(0, 0, 0, 0.3)), 4))


class TestInTheLaw(unittest.TestCase):
  D = REF - 0.2 * HW  # a little closer than the reference: the law brakes lightly (about -0.39 at a closing speed of 0.6 m/s)
  REL = -0.6

  def test_the_weights_rise_over_2_s_after_the_history_is_full(self):
    r = Rig()
    r.run(int(6.0 / DT), self.D, self.REL)
    w = col(r, 3)
    self.assertEqual(w[:int(0.5 / DT)].max(), 0.0)  # no weight before the history of the target is full (0.5 s)
    self.assertEqual(w[-1], 1.0)
    self.assertEqual(col(r, 4)[-1], 1.0)
    self.assertLessEqual(np.diff(w).max(), DT / 2.0 + 1e-9)  # up at 1 / 2 s at the most
    self.assertLess(w[int(2.0 / DT)], 1.0)
    self.assertGreater(w[int(2.0 / DT)], 0.5)

  def zero_after(self, name, **kw):
    r = Rig()
    r.run(int(4.0 / DT), self.D, self.REL)
    self.assertEqual((r.log[-1][3], r.log[-1][4]), (1.0, 1.0), name)
    d, rel = kw.pop('d', self.D), kw.pop('rel', self.REL)
    r.run(kw.pop('n', 1), d, rel, **kw)
    self.assertEqual((r.log[-1][3], r.log[-1][4]), (0.0, 0.0), name)

  def test_the_weights_go_to_zero_at_once_on_a_sign_of_a_need(self):
    self.zero_after('urgency 0.001', urgency=0.001)
    self.zero_after('urgency 1', urgency=1.0)
    self.zero_after('gas', gas=True)
    self.zero_after('not engaged', enabled=False)
    self.zero_after('the network asks for much more braking', net=-0.9)
    self.zero_after('closing fast', rel=-5.5, n=12)  # (the track goes through the input stage's delay of a few frames)

  def test_a_new_start_and_the_reset_of_the_law_clear_the_weights_of_both_models(self):
    r = Rig()
    r.run(int(4.0 / DT), self.D, self.REL)
    self.assertEqual((r.law.model.brk_w, r.law.shadow.brk_w, r.law.model.brkjl_w, r.law.shadow.brkjl_w), (1.0,) * 4)
    r.law.reset()
    self.assertEqual((r.law.model.brk_w, r.law.shadow.brk_w, r.law.model.brkjl_w, r.law.shadow.brkjl_w), (0.0,) * 4)
    r.run(int(4.0 / DT), self.D, self.REL)
    r.run(3, self.D, self.REL, enabled=False)
    r.run(1, self.D, self.REL)  # engaged again
    self.assertEqual((r.law.model.brk_w, r.law.model.brkjl_w), (0.0, 0.0))
    r.run(int(0.6 / DT), self.D, self.REL)
    self.assertLess(r.law.model.brk_w, 0.5)

  def test_after_a_gas_override_the_weight_comes_back_slowly(self):
    r = Rig()
    r.run(int(4.0 / DT), self.D, self.REL)
    r.run(5, self.D, self.REL, gas=True)
    self.assertEqual(r.law.model.brk_w, 0.0)
    r.run(int(1.0 / DT), self.D, self.REL)
    self.assertAlmostEqual(r.law.model.brk_w, 0.5, 2)
    r.run(int(3.0 / DT), self.D, self.REL)
    self.assertEqual(r.law.model.brk_w, 1.0)

  def test_bar_3_the_kill_switch_and_the_copy_give_no_weight(self):
    no_values = dataclasses.replace(C4, brk_k=(), brk_jl=())
    for name, params, bar in (('bar 3', C4, 3), ('bar 2', C4, 2), ('bar 1', C4, 1), ('kill switch', OFF, 4), ('no values', no_values, 4)):
      (lo, _), ref = edges(V, bar) if bar > 1 else ((0.0, 0.0), 40.0)
      r = Rig(params, bar=bar)
      r.run(int(5.0 / DT), ref - 0.2 * (ref - lo), self.REL)
      self.assertEqual((col(r, 3).max(), col(r, 4).max()), (0.0, 0.0), name)
    r = Rig(DEFAULT_PARAMS)
    r.run(int(5.0 / DT), self.D, self.REL)  # the copy has no tuned model at all
    self.assertIsNone(r.law.shadow)

  def test_the_item_does_not_switch_the_band_on(self):
    """R4: the band's weight is the band's own: with the band's limits off for the bar, the item alone leaves the band's weight at 0; with the item off
    the band's weight is as it was"""
    only = Rig(dataclasses.replace(C4, band_cap=(), band_ju=()))
    only.run(int(5.0 / DT), self.D, self.REL)
    self.assertEqual((only.law.model.band_w, only.law.shadow.band_w), (0.0, 0.0))
    self.assertEqual(only.law.model.brk_w, 1.0)
    band = Rig(OFF)
    band.run(int(5.0 / DT), self.D, self.REL)
    self.assertEqual(band.law.model.band_w, 1.0)

  def test_in_a_steady_scene_the_request_is_30_percent_softer(self):
    on, off = Rig(C4), Rig(OFF)
    for r in (on, off):
      r.run(int(6.0 / DT), self.D, self.REL)
    self.assertAlmostEqual(off.log[-1][0], -0.39, 2)
    self.assertAlmostEqual(on.log[-1][0], -0.27, 2)

  def test_a_lead_that_brakes_hard_ends_the_softening_before_the_fall_limit(self):
    """lead acceleration -1.5 m/s^2: the softening's weight is about half (from -1.0 to -2.0), the fall limit's still in full (-1.5 to -3.0)"""
    r = Rig()
    r.run(300, REF, 0.0)
    d, rel = REF, 0.0
    for _ in range(60):
      rel += -1.5 * DT
      d += rel * DT
      r.run(1, d, rel)
    self.assertLess(r.log[-1][3], 0.6)
    self.assertGreater(r.log[-1][4], 0.9)

  def fall(self, soft, d=None, rel=-0.6):
    """the steepest fall of the request over 0.5 s (m/s^3) when the lead's closing speed steps from 0 to rel and the law's own (softened) target is
    `soft` (the softening is replaced by a constant, so that the target level is exact; the weights are the real ones)"""
    d = self.D if d is None else d
    r = Rig(C4)
    r.run(300, d, 0.0)
    n0 = len(r.log)
    with mock.patch.object(TN, "brake_soften", return_value=soft):
      r.run(100, d, rel)
    a = col(r, 1, n0 - 1)
    return float(((a[25:] - a[:-25]) / 0.5).min())

  def test_the_request_falls_at_most_0_3_while_the_target_is_light(self):
    on, off = Rig(C4), Rig(OFF)
    res = []
    for r in (on, off):
      r.run(int(6.0 / DT), REF, 0.0)
      n0 = len(r.log)
      r.run(100, self.D, -0.6)
      a = col(r, 1, n0 - 1)
      res.append((float(((a[25:] - a[:-25]) / 0.5).min()), r.log[-1][0]))
    self.assertAlmostEqual(res[0][1], -0.27, 2)  # a light target (softened)
    self.assertGreater(res[0][0], -0.36)         # 0.30 m/s^3 (the request moves in steps of 0.01)
    self.assertLess(res[1][0], -0.8)             # 1.0 m/s^3 without

  def test_the_limit_ends_exactly_at_0_6_of_braking(self):
    self.assertGreater(self.fall(-0.30), -0.36)
    self.assertGreater(self.fall(-0.59), -0.36)
    for soft in (-0.61, -0.7, -0.9, -1.1, -1.3):
      self.assertLess(self.fall(soft), -0.9, soft)

  def test_a_part_of_the_weight_is_a_part_of_the_limit(self):
    """the gap term at 0.425 half-widths below the reference gives the weight 0.46: the fall is between the limited and the free one"""
    part = self.fall(-0.59, REF - 0.425 * HW)
    self.assertGreater(part, -0.75)
    self.assertLess(part, -0.4)

  def test_deeper_braking_than_1_5_is_never_changed_and_the_softening_has_teeth(self):
    """over closed-loop scenes (a gentle wobble, a hard stop, a cut-in, a stop from 45 mph) every call of the softening returns a request that is
    not deeper than it got, not above 0, equal to it from 1.5 on, and the request it got is the law's own (not the network's)"""
    calls = []
    real = TN.brake_soften

    def spy(p, bar, w, raw):
      out = real(p, bar, w, raw)
      calls.append((bar, w, raw, out))
      return out
    ref4 = edges(V, 4)[1]
    scenes = [(lead_following(4, V, 0.6, 7.0), 60.0, V), (S.scene_stop(V, 3.0, t_brake=15.0), 40.0, V), (S.scene_stop(V, 1.2, t_brake=15.0), 40.0, V),
              (lambda t: (ref4 * (0.55 if t > 20 else 1.0) + V * t, V), 60.0, V), (S.scene_stop(20.0, 2.0, t_brake=10.0), 40.0, 20.0)]
    with mock.patch.object(TN, "brake_soften", spy):
      for lead, T, v0 in scenes:
        drive_pair(lead, T, v0, 4, params=(C4,))
    self.assertGreater(len(calls), 1000)
    changed = [c for c in calls if c[3] != c[2]]
    self.assertGreater(len(changed), 100)
    self.assertTrue(any(c[2] < -1.5 for c in calls))
    for bar, w, raw, out in calls:
      self.assertEqual(bar, 4)
      self.assertTrue(0.0 < w <= 1.0)
      self.assertGreaterEqual(out, raw)
      if raw <= -1.5 or raw >= 0.0:
        self.assertEqual(out, raw)
      self.assertLessEqual(out, max(raw, 0.0))


class TestNetworkAndAnticipation(unittest.TestCase):
  """R1: the network's request and the anticipation are never softened and the fall limit never slows them. The scene: the law asks for -0.39 (-0.27
  softened); a network request of -0.33 is between the two (it asks for 0.06 more than the softened law and 0.06 less than the law, so the weight stays 1)"""
  D = TestInTheLaw.D
  REL = TestInTheLaw.REL
  NET = -0.33

  def scene(self, params=C4, net=NET, anticipation=None):
    r = Rig(params)
    r.run(int(6.0 / DT), self.D, self.REL)
    n0 = len(r.log)
    if anticipation is None:
      r.run(100, self.D, self.REL, net=net)
    else:
      with mock.patch.object(TN, "anticipation", return_value=anticipation):
        r.run(100, self.D, self.REL)
    return r, n0

  def check_the_bound_rules(self, r, n0, level):
    raw = col(r, 0, n0)
    areq = np.array(r.main[n0:])
    self.assertEqual(raw.max(), level)  # the request is exactly the bound: never softened (never lighter than it)
    self.assertEqual(raw[-1], level)
    self.assertEqual(col(r, 4, n0).min(), 1.0)  # the weights were in full: the scene is about the rules, not about the weights going to 0
    self.assertEqual(col(r, 3, n0).min(), 1.0)
    k = int(np.argmax(areq <= level + 1e-9))
    self.assertLessEqual(k, 5)  # the request reaches the bound within 5 steps from -0.27: 0.06 at 1 m/s^3 is 3 steps (at 0.3 m/s^3 it would be 10)

  def test_the_network_request_is_never_softened_and_never_slowed(self):
    r, n0 = self.scene()
    self.check_the_bound_rules(r, n0, self.NET)
    off, _ = self.scene(OFF)
    self.assertEqual(col(off, 0)[-1], -0.39)  # (without the item the law's own -0.39 is the lowest: the bound is then not binding)

  def test_the_anticipation_is_never_softened_and_never_slowed(self):
    r, n0 = self.scene(anticipation=self.NET)
    self.assertTrue(r.law.model.ant_active)
    raw = col(r, 0, n0)
    self.assertEqual(raw.max(), self.NET)
    self.assertEqual(col(r, 4, n0).min(), 1.0)
    areq = np.array(r.main[n0:])
    self.assertLessEqual(int(np.argmax(areq <= self.NET + 1e-9)), 7)  # the anticipation's own jerk (0.5) is in force: 0.06 is 6 steps (10 at 0.3 m/s^3)

  def test_the_law_alone_is_limited_in_the_same_scene(self):
    """the teeth of the two tests above: with no bound the same fall from the same state is limited to 0.3 m/s^3"""
    r = Rig(C4)
    r.run(int(6.0 / DT), self.D, self.REL)
    r.run(int(2.0 / DT), self.D, -0.9)  # the law asks for a little more: the fall of the request, light target, no bound
    self.assertEqual(col(r, 4)[-1], 1.0)
    a = col(r, 1, int(6.0 / DT) - 1)
    self.assertGreater(((a[25:] - a[:-25]) / 0.5).min(), -0.36)

  def test_the_limit_is_off_whenever_a_bound_is_the_lowest_but_on_when_it_is_not_binding(self):
    """a network request that does not bind (above the softened law) leaves the limit on"""
    r, n0 = self.scene(net=-0.20)
    self.assertEqual(col(r, 0, n0)[-1], -0.27)
    self.assertEqual(col(r, 4, n0).min(), 1.0)

  def test_the_mode_bound_and_the_soft_stop_are_not_the_laws_own_request_either(self):
    """the upper bound of the mode (raw_upper_bound: the driver-monitoring forced deceleration, ...) below the law: the request is the bound's"""
    r = Rig(C4)
    r.run(int(6.0 / DT), self.D, self.REL)
    n0 = len(r.log)
    law = r.law
    cr = Cruise(enabled=True, long_active=True, set_speed=75.0 * M, gap=4, main_on=True, set_speed_mph=75.0)
    for _ in range(100):
      ego = Ego(v_ego=V, v_wheels_rear=V, v_cluster_mph=V / M * 1.022, a_long_esp=0.0)
      o = law.update(1000.0 + r.t, Target(True, TargetSource.RADAR, 1, self.D, self.REL), ego, cr, -0.33)
      r.t += DT
      r.log.append((o.a_req_raw, o.a_req_value, o.jerk_lower, law.model.brk_w, law.model.brkjl_w, law.model.lift))
      r.main.append(law.model.areq)
    self.assertEqual(col(r, 0, n0).max(), -0.33)
    self.assertLessEqual(int(np.argmax(np.array(r.main[n0:]) <= -0.33 + 1e-9)), 5)


class TestEveryOtherBoundIsRespected(unittest.TestCase):
  """the fall limit is off whenever another request is as low as the law's own (a tie counts) or is the request that is sent. The softened target is
  replaced by -0.27 (exact), so that a bound of exactly -0.27 is a tie; the request falls from about -0.1 to it: 7 steps at 1 m/s^3, 22 at 0.3"""
  D = TestInTheLaw.D
  REL = TestInTheLaw.REL

  def steps_to(self, level, net=math.inf, raw_max=None, ant=None, floor=None):
    r = Rig(C4)
    r.run(300, self.D, 0.0)
    n0 = len(r.log)
    with contextlib.ExitStack() as st:
      st.enter_context(mock.patch.object(TN, "brake_soften", return_value=-0.27))
      if ant is not None:
        st.enter_context(mock.patch.object(TN, "anticipation", return_value=ant))
      if floor is not None:
        st.enter_context(mock.patch.object(TN, "soft_stop_floor", return_value=floor))
      r.run(60, self.D, self.REL, net=net, raw_max=raw_max)
    a = np.array(r.main[n0:])
    return int(np.argmax(a <= level + 1e-9)) if (a <= level + 1e-9).any() else 999

  def test_the_law_alone_is_limited(self):
    self.assertGreaterEqual(self.steps_to(-0.27), 18)
    self.assertGreaterEqual(self.steps_to(-0.27, net=-0.2), 18)  # a bound that does not bind

  def test_a_network_request_that_is_as_low_as_the_law(self):
    self.assertLessEqual(self.steps_to(-0.27, net=-0.27), 10)

  def test_an_anticipation_that_is_as_low_as_the_law(self):
    self.assertLessEqual(self.steps_to(-0.27, ant=-0.27), 10)

  def test_the_modes_bound_that_is_as_low_as_the_law(self):
    self.assertLessEqual(self.steps_to(-0.27, raw_max=-0.27), 10)

  def test_the_soft_stops_floor_above_the_law(self):
    self.assertLessEqual(self.steps_to(-0.2, floor=-0.2), 5)


class TestLiftOff(unittest.TestCase):
  """a lift-off (a real need to brake while the request is still above 0) keeps its rate, and its need is counted without the softening. The scene: the
  request is +0.12, the lead's closing speed steps to 0.8 m/s: the law's own demand goes down to -0.55 (-0.38 softened, the weight 1). Without the item
  the request has crossed 0 before the lift-off's 3 frames; with the item the request falls slower (0.3 m/s^3), is still above 0 and the lift-off
  starts for 2 frames"""
  def run_scene(self, params):
    # (the step of the closing speed reads as a lead that brakes: the softening's own lead-braking thresholds are moved out of the way, so that its
    # weight is 1 in the scene; the fall limit's weight is 0.5 there)
    with mock.patch.object(TN.brake_weight, '__defaults__', (-50.0, -60.0)):
      r = Rig(params)
      r.run(300, REF + 0.4 * HW, 0.0)
      r.run(100, REF + 0.4 * HW, -0.8, moving=True)
    return r

  def test_the_lift_off_keeps_its_rate_and_counts_the_laws_own_need(self):
    on = self.run_scene(C4)
    lift = col(on, 5)
    k = np.flatnonzero(lift)
    self.assertGreaterEqual(len(k), 2)                                # the need is the law's own (-0.55), not the softened one (-0.38 would never start it)
    self.assertTrue(np.all(col(on, 3)[k] == 1.0) and np.all(np.abs(col(on, 0)[k] + 0.38) < 0.011))  # (the target is the softened one)
    self.assertTrue(np.all(col(on, 4)[k] > 0.0))                      # the weight of the fall limit was on (teeth) ...
    self.assertTrue(np.all(col(on, 0)[k] > -0.6))                     # ... and the softened target was light ...
    self.assertTrue(np.all(col(on, 2)[k] == 1.0))                     # ... and still the lower jerk limit of the lift-off's frames is the table's 1.0

  def test_without_the_item_there_is_no_lift_off_in_this_scene(self):
    self.assertFalse(col(self.run_scene(OFF), 5).any())


class TestAsWithoutTheItem(unittest.TestCase):
  """R2: bars 1-3, the kill switch, any urgency: the request, its lower jerk limit and the raw request are bit-identical to the law without the item"""
  def lead(self):
    return lead_following(4, V, 0.6, 7.0)

  def test_bar_4_does_differ(self):
    off, on = drive_pair(self.lead(), 100.0, V, 4)
    self.assertFalse(same(off, on))
    self.assertGreater(np.abs(off[0] - on[0]).max(), 0.05)

  def test_bars_1_to_3(self):
    hand = dataclasses.replace(C4, brk_k=(0.3, 0.3, 0.3, 0.3), brk_jl=(0.3, 0.3, 0.3, 0.3))  # (not a value the tune can take: the code does not read it)
    for bar in (1, 2, 3):
      for lead, T in ((lead_following(bar, V, 0.6, 7.0), 100.0), (lead_following(bar, V, 1.2, 5.0), 80.0), (S.scene_stop(V, 1.2, t_brake=15.0), 40.0)):
        res = drive_pair(lead, T, V, bar, params=(OFF, C4, hand))
        self.assertTrue(same(res[0], res[1]), bar)
        self.assertTrue(same(res[0], res[2]), bar)

  def test_the_kill_switch(self):
    killed = dataclasses.replace(C4, decel_soft=False)
    nothing = dataclasses.replace(C4, brk_k=(), brk_jl=())
    res = drive_pair(self.lead(), 100.0, V, 4, params=(killed, nothing, C4))
    self.assertTrue(same(res[0], res[1]))
    self.assertFalse(same(res[0], res[2]))

  def test_each_half_alone(self):
    only_k = dataclasses.replace(C4, brk_jl=())
    only_jl = dataclasses.replace(C4, brk_k=())
    res = drive_pair(self.lead(), 100.0, V, 4, params=(OFF, only_k, only_jl, C4))
    for x in res[1:]:
      self.assertFalse(same(res[0], x))
    self.assertTrue(np.array_equal(res[2][2], res[0][2]))  # the fall limit alone does not change the law's own target (the raw request) ...
    self.assertGreater(np.abs(res[2][0] - res[0][0]).max(), 0.0)  # ... only the request's ramp toward it
    self.assertGreater(np.abs(res[1][2] - res[0][2]).max(), 0.05)  # the softening alone changes the target

  def test_any_urgency(self):
    for u in (0.001, 0.04, 1.0):
      res = drive_pair(self.lead(), 100.0, V, 4, urgency=lambda t, u=u: u)
      self.assertTrue(same(res[0], res[1]), u)

  def test_a_short_urgency_ends_the_softening_at_once(self):
    """urgency for 1 s: the two laws agree in that second (the weights are 0 then, and the request is the law's own; the state before it can differ)"""
    res = drive_pair(self.lead(), 60.0, V, 4, urgency=lambda t: 0.5 if 30.0 <= t < 31.0 else 0.0)
    i0, i1 = int(30.0 / DT), int(31.0 / DT)
    self.assertFalse(same(res[0], res[1]))
    self.assertTrue(np.array_equal(res[0][2][i0 + 5:i1], res[1][2][i0 + 5:i1]))  # the raw request (the law's own target)

  def test_a_value_that_is_not_a_number_does_not_break_the_law_and_switches_the_item_off(self):
    D, REL = TestInTheLaw.D, TestInTheLaw.REL
    for d, rel, net in ((math.nan, REL, math.inf), (D, math.nan, math.inf), (math.inf, 0.0, math.inf), (D, -math.inf, math.inf), (D, REL, -math.inf)):
      r = Rig()
      r.run(int(4.0 / DT), D, REL)
      self.assertEqual(r.law.model.brk_w, 1.0)
      r.run(12, d, rel, net=net)  # (the track goes through the input stage's delay of a few frames)
      self.assertEqual((r.law.model.brk_w, r.law.model.brkjl_w), (0.0, 0.0), (d, rel, net))

  def test_the_copy_and_the_freeze(self):
    """controller 2 (DEFAULT_PARAMS) has no tuned model: it cannot reach the code of the item (the freeze test pins its bytes)"""
    self.assertIsNone(StockLikeLaw(DEFAULT_PARAMS).model.tune)
    self.assertFalse(TN.soft_on(DEFAULT_PARAMS, 4))


if __name__ == '__main__':
  unittest.main()
