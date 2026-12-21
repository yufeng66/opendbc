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
      self.log.append((o.a_req_raw, o.a_req_value, o.jerk_lower, m.brk_w, m.brkjl_w, m.lift, m.lift_need))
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
  """R1, as the review (F1) made it strict: the network's request and the anticipation are never softened and the fall limit never slows them. Where
  one of them binds (is not above the softened law's request) the item steps aside completely: the sent request is the one of the law WITHOUT the item,
  a few frames later (the catch-up is tested in TestARealNeedEndsTheItem). The scene: the law asks for -0.39 (-0.27 softened); a network request of
  -0.33 is between the two"""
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

  def check_the_bound_rules(self, r, n0, off, level):
    raw, raw_off = col(r, 0, n0), col(off, 0, n0)
    self.assertEqual(raw.min(), raw_off.min())  # the target: the law without the item
    self.assertEqual(raw[-1], raw_off[-1])
    self.assertLessEqual(raw[10:].max(), level)  # never lighter than the bound
    a, a_off = col(r, 1, n0), col(off, 1, n0)
    self.assertLessEqual(np.abs(a[8:] - a_off[8:]).max(), 0.011)  # the request: the law without the item (rounding of 0.01)
    self.assertGreater((a - a_off).max(), 0.02)  # (the teeth: the item had put the request above it, and the catch-up was real work)

  def test_the_network_request_is_never_softened_and_never_slowed(self):
    for net in (-0.33, -0.45, -0.6, -1.0):
      r, n0 = self.scene(net=net)
      off, _ = self.scene(OFF, net=net)
      self.check_the_bound_rules(r, n0, off, max(net, -0.39))
    self.assertEqual(col(self.scene(OFF, net=-0.6)[0], 0)[-1], -0.6)  # (a network request below the law's is the request, as it was)

  def test_the_anticipation_is_never_softened_and_never_slowed(self):
    for ant in (-0.33, -0.5, -0.8):
      r, n0 = self.scene(anticipation=ant)
      off, _ = self.scene(OFF, anticipation=ant)
      self.assertTrue(r.law.model.ant_active)
      self.check_the_bound_rules(r, n0, off, max(ant, -0.39))

  def test_a_bound_that_is_exactly_the_softened_request_is_binding_too(self):
    """a tie counts: the softened request is replaced by -0.27 (exact) and the network request, or the anticipation, is -0.27: the item steps aside"""
    for kw in ({"net": -0.27}, {"anticipation": -0.27}):
      with mock.patch.object(TN, "brake_soften", return_value=-0.27):
        r, n0 = self.scene(**kw)
      off, _ = self.scene(OFF, **kw)
      self.assertEqual(r.law.model.brk_need, True, kw)
      a, a_off = col(r, 1, n0), col(off, 1, n0)
      self.assertLessEqual(np.abs(a[8:] - a_off[8:]).max(), 0.011, kw)
      self.assertLessEqual(col(r, 0, n0)[20:].max(), -0.27, kw)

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
      r.log.append((o.a_req_raw, o.a_req_value, o.jerk_lower, law.model.brk_w, law.model.brkjl_w, law.model.lift, law.model.lift_need))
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
  request is +0.25, the lead's closing speed steps to 1.0 m/s: the law's own demand goes down to -0.6 (-0.42 softened, the weight 1). The model of the
  item (not the request sent: a need ends the item there, see TestARealNeedEndsTheItem) starts the lift-off for 4 frames, as the model without it does"""
  def run_scene(self, params):
    # (the step of the closing speed reads as a lead that brakes: the softening's own lead-braking thresholds are moved out of the way, so that its
    # weight is 1 in the scene)
    with mock.patch.object(TN.brake_weight, '__defaults__', (-50.0, -60.0)):
      r = Rig(params)
      r.run(300, REF + 0.8 * HW, 0.0)
      r.run(60, REF + 0.8 * HW, -1.0, moving=True)
    return r

  def test_the_lift_off_keeps_its_rate_and_counts_the_laws_own_need(self):
    on, off = self.run_scene(C4), self.run_scene(OFF)
    k = np.flatnonzero(col(on, 5))
    self.assertGreaterEqual(len(k), 3)                                # the need is the law's own (-0.6), not the softened one (-0.42 would never start it)
    self.assertTrue(np.array_equal(k, np.flatnonzero(col(off, 5))))   # the frames of the lift-off of the model without the item
    self.assertTrue(np.all(col(on, 3)[k] == 1.0))                     # the weight of the softening was in full (teeth: the softened need is -0.42) ...
    self.assertTrue(np.all(col(on, 4)[k] > 0.0))                      # ... and the weight of the fall limit was on ...
    need = col(on, 6)[k]                                              # ... the need that the lift-off counts is the law's own (-0.57 to -0.60: below
    self.assertTrue(np.all(need < -0.5) and np.all(need * 0.7 > -0.5))  # the lift-off's -0.5, and above it with the 30 % softening)

  def test_the_fall_limit_does_not_act_while_the_request_is_above_0(self):
    """the way down to 0 has the table's rate (review F2): the model with the item crosses 0 in the same frame as the model without it"""
    on, off = self.run_scene(C4), self.run_scene(OFF)
    a_on, a_off = np.array(on.main)[300:], np.array(off.main)[300:]
    self.assertEqual(int(np.argmax(a_on <= 0.0)), int(np.argmax(a_off <= 0.0)))
    self.assertTrue(np.all(col(on, 4)[300:304] > 0.0))  # (the weight of the fall limit was on while the request was above 0)
    self.assertLess(a_on[-1], 0.0)

  def test_without_the_item_there_is_a_lift_off_in_this_scene_too(self):
    self.assertGreaterEqual(int(col(self.run_scene(OFF), 5).sum()), 3)


def need_scene(params, kind, n=60):
  """a settled plateau of the item (6 s: the law asks -0.39, -0.27 softened, the weights 1), then n frames of the scene `kind` ('bar' and 'gap' and
  'speed' end the item with no need: the bar is 3, the car is far above the band, the car is slow). Returns the rig and the index of the first frame"""
  D, REL = TestInTheLaw.D, TestInTheLaw.REL
  r = Rig(params)
  r.run(int(6.0 / DT), D, REL)
  n0 = len(r.log)
  if kind == 'urgency':
    r.run(n, D, -0.9, urgency=1.0)
  elif kind == 'network':
    r.run(n, D, REL, net=-0.6)
  elif kind == 'network between':  # between the softened and the unsoftened request of the law
    r.run(n, D, REL, net=-0.33)
  elif kind == 'anticipation':
    with mock.patch.object(TN, "anticipation", return_value=-0.6):
      r.run(n, D, REL)
  elif kind == 'closing':
    r.run(n, D, -9.0)
  elif kind in ('lead braking', 'hard lead'):  # a lead that brakes at 3 (or 2.5) m/s^2: the closing speed grows by 0.06 (0.05) a frame
    rel, d = REL, D
    for _ in range(n):
      rel -= (3.0 if kind == 'lead braking' else 2.5) * DT
      d += rel * DT
      r.run(1, d, rel)
  elif kind == 'bar':
    r.bar = 3
    r.run(n, D, REL)
  elif kind == 'gap':
    r.run(n, REF + 1.6 * HW, REL)
  elif kind == 'speed':
    r.v = 5.0
    r.run(n, D, REL)
  return r, n0


class TestARealNeedEndsTheItem(unittest.TestCase):
  """review F1: the ramp that the item leaves behind (the request is lighter than the law's own, or falls slower) must not delay a real need. The law has
  a twin without the item, fed the same inputs. Where a real need ends the item (urgency, a binding network bound or anticipation, a closing or braking
  lead whose gate closed) the request sent is the twin's, caught up at the urgent rate (TN.BRK_CATCH_JL, 4.0 m/s^3, never faster); where the item ends for
  another reason (bar 3, the gap, the speed) it is caught up at the table's rate. The JerkLowerLimit sent says the rate of the catch-up."""
  IMMEDIATE = ('urgency', 'network', 'network between', 'anticipation', 'closing')

  def pair(self, kind, n=60):
    on, n0 = need_scene(C4, kind, n)
    off, _ = need_scene(OFF, kind, n)
    return on, off, n0

  def test_the_request_is_the_laws_without_the_item_a_few_frames_after_a_need(self):
    for kind in self.IMMEDIATE:
      with self.subTest(kind=kind):
        on, off, n0 = self.pair(kind)
        lag = col(on, 1, n0) - col(off, 1, n0)
        self.assertGreater(lag[:3].max(), 0.02)          # the teeth: the item had put the request above it
        self.assertLessEqual(lag.max(), 0.13 if kind == 'closing' else 0.07)
        self.assertLessEqual(np.abs(lag[8:]).max(), 0.011)  # caught up (the values are rounded to 0.01)
        self.assertTrue(np.array_equal(col(on, 0, n0)[8:], col(off, 0, n0)[8:]))  # the target: the law's own
    on, off, n0 = self.pair('lead braking')  # (the weights fade over the lead's acceleration -1.0 to -3.0: the item ends when both are 0)
    lag = col(on, 1, n0) - col(off, 1, n0)
    self.assertLessEqual(lag.max(), 0.3)
    self.assertLessEqual(np.abs(lag[40:]).max(), 0.011)

  def test_a_hard_braking_lead_ends_the_item_when_the_fall_limit_cannot_act_anymore(self):
    """review MEDIUM 1: a lead that brakes at 2.5 m/s^2 closes the softening's gate (below -2.0) long before the fall limit's (-3.0), but the fall limit
    cannot act once the law's own request is deeper than 0.6: that is the end of the item, and of the lag (24 steps here; 74 without it)"""
    on, off, n0 = self.pair('hard lead', 120)
    lag = col(on, 1, n0) - col(off, 1, n0)
    self.assertLessEqual(lag.max(), 0.3)
    self.assertGreater(lag.max(), 0.2)                      # (the teeth: there was a lag)
    k = np.flatnonzero(lag > 0.011)
    self.assertLessEqual(int(k[-1]), 40)
    self.assertTrue(on.law.model.brk_need)

  def test_the_catch_up_is_never_faster_than_the_urgent_rate_nor_than_the_jerk_limit_sent(self):
    for kind in self.IMMEDIATE + ('lead braking', 'bar', 'gap', 'speed'):
      with self.subTest(kind=kind):
        on, _, n0 = self.pair(kind)
        a, jl = col(on, 1, n0 - 1), col(on, 2, n0)
        fall = (a[:-1] - a[1:]) / DT
        self.assertLessEqual(fall.max(), TN.BRK_CATCH_JL + 0.5)       # 0.5: the values are rounded to 0.01, 0.01 is 0.5 m/s^3
        self.assertLessEqual((fall - jl).max(), 0.5)                  # never more than the JerkLowerLimit that goes with it
    on, _, n0 = self.pair('urgency')
    self.assertEqual(col(on, 2, n0)[0], 4.0)                         # the jerk limit sent is the catch-up's own
    self.assertEqual(TN.BRK_CATCH_JL, 4.0)

  def test_a_need_that_ends_lets_the_request_rise_at_the_upper_jerk_limit_not_in_a_step(self):
    """the need is replaced by a switch: on for 10 frames (the request goes to the law's without the item), off again, with the item's weights still 1 (the
    request of the pair is 0.12 above): the sent request rises to it at the upper jerk limit"""
    D, REL = TestInTheLaw.D, TestInTheLaw.REL
    r = Rig(C4)
    r.run(int(6.0 / DT), D, REL)
    n0 = len(r.log)
    with mock.patch.object(TN, "brake_need", return_value=True):
      r.run(10, D, REL)
    self.assertLessEqual(col(r, 1, n0)[-1], -0.38)                     # the law's own, without the item
    n1 = len(r.log)
    r.run(60, D, REL)
    a = col(r, 1, n1 - 1)
    self.assertLessEqual(np.diff(a).max(), 0.011)                       # at most 0.01 a frame (the jerk limit is 0.2 to 1.0: 0.004 to 0.02)
    self.assertGreaterEqual(a[-1], -0.34)                                # and it does get there (the pair's request is -0.27 .. -0.30)

  def test_the_catch_up_is_a_ramp_not_a_step(self):
    on, off, n0 = self.pair('lead braking')
    a = col(on, 1, n0 - 1)
    self.assertLessEqual(np.abs(np.diff(a)).max(), TN.BRK_CATCH_JL * DT + 0.011)

  def test_the_item_that_ends_for_another_reason_converges_at_the_tables_rate(self):
    for kind in ('bar', 'gap', 'speed'):
      with self.subTest(kind=kind):
        on, off, n0 = self.pair(kind, 400)
        lag = col(on, 1, n0) - col(off, 1, n0)
        self.assertLessEqual(lag.max(), 0.13)
        self.assertGreaterEqual(lag.min(), -0.011)
        k = np.flatnonzero(np.abs(lag) > 0.0)
        self.assertLessEqual(int(k[-1]) if len(k) else 0, 6)           # at the latest 0.12 s here (the table's rate is 1 to 2 m/s^3 in these scenes)
        for j in (0, 1, 2):  # the request, its jerk limit and the target are bit-identical to the law without the item from then on
          self.assertTrue(np.array_equal(col(on, j, n0)[10:], col(off, j, n0)[10:]), (kind, j))

  def test_the_ramp_of_the_item_alone_would_not_converge_so_soon(self):
    """the teeth of the test above: the pair of models with the item (without the twin) is still 0.1 above the law without it after 1 s in the 'gap' scene"""
    on, _ = need_scene(C4, 'gap', 50)
    off, _ = need_scene(OFF, 'gap', 50)
    self.assertGreater(np.array(on.main)[-1] - np.array(off.main)[-1], 0.0)

  def test_the_twin_exists_only_where_the_item_can_act(self):
    self.assertIsNotNone(StockLikeLaw(C4).twin)
    self.assertIsNotNone(StockLikeLaw(C4).twin_shadow)
    self.assertIsNone(StockLikeLaw(dataclasses.replace(C4, net_mode=0)).twin_shadow)
    for p in (OFF, DEFAULT_PARAMS, dataclasses.replace(C4, brk_k=(), brk_jl=()), dataclasses.replace(C4, brk_k=(0.0,) * 4, brk_jl=(0.0,) * 4)):
      self.assertIsNone(StockLikeLaw(p).twin)
      self.assertIsNone(StockLikeLaw(p).twin_shadow)

  def test_a_reset_and_gas_and_a_stop_hold_clear_the_follow_state(self):
    r, _ = need_scene(C4, 'urgency', 3)
    law = r.law
    self.assertIsNotNone(law.y_prev)
    law.reset()
    self.assertIsNone(law.y_prev)
    for m in (law.model, law.shadow, law.twin, law.twin_shadow):
      self.assertEqual((m.areq, m.brk_w, m.brkjl_w), (0.0, 0.0, 0.0))
    r2, _ = need_scene(C4, 'urgency', 3)
    r2.run(1, TestInTheLaw.D, TestInTheLaw.REL, gas=True)
    self.assertIsNone(r2.law.y_prev)
    r3, _ = need_scene(C4, 'urgency', 3)
    r3.run(1, TestInTheLaw.D, TestInTheLaw.REL, enabled=False)
    self.assertIsNone(r3.law.y_prev)

  def test_a_value_that_is_not_a_number_is_a_need(self):
    for bad in (math.nan, math.inf, -math.inf):
      self.assertTrue(TN.brake_need(C4, 4, bad, -0.1, 0.0, 0.0, 60.0, -0.4, math.inf))
      self.assertTrue(TN.brake_need(C4, 4, 80.0, bad, 0.0, 0.0, 60.0, -0.4, math.inf))
      self.assertTrue(TN.brake_need(C4, 4, 80.0, -0.1, bad, 0.0, 60.0, -0.4, math.inf))
    self.assertTrue(TN.brake_need(C4, 4, 80.0, -0.1, 0.0, 0.0, 60.0, -0.4, -math.inf))
    self.assertTrue(TN.brake_need(C4, 4, 80.0, -0.1, 0.0, 0.0, 60.0, -0.4, math.nan))

  def test_the_signs_of_a_need(self):
    base = dict(bar=4, d=80.0, rel=0.0, al=0.0, urgency=0.0, lo=60.0, raw_law=-0.4, other=math.inf)

    def need(**kw):
      a = dict(base, **kw)
      return TN.brake_need(C4, a['bar'], a['d'], a['rel'], a['al'], a['urgency'], a['lo'], a['raw_law'], a['other'])
    self.assertFalse(need())
    self.assertTrue(need(urgency=0.001))
    # a lead that brakes: the softening's gate closes at -2.0, the fall limit's at -3.0: the need is when BOTH are closed (the item then does nothing)
    self.assertFalse(need(al=-1.9))
    self.assertFalse(need(al=-2.5))
    self.assertTrue(need(al=-3.0))
    # the closing: both gates close at 4.0 (q = c^2 / (2 (d - lo)) / 0.5; here d - lo = 20: c = 8.95 gives 4.0)
    self.assertFalse(need(rel=-8.9))
    self.assertTrue(need(rel=-9.0))
    # a bound (network, anticipation) that asks for 0.15 more braking than the law
    self.assertFalse(need(other=-0.5))
    self.assertTrue(need(other=-0.56))
    # the gap and the speed are not signs of a need
    self.assertFalse(need(d=120.0))
    self.assertFalse(need(d=61.0))
    # a part of the item that is off (no brk_k, no brk_jl) does not hold the need back, and neither does a bar that the item is not on for
    only_k = dataclasses.replace(C4, brk_jl=())
    self.assertTrue(TN.brake_need(only_k, 4, 80.0, 0.0, -2.0, 0.0, 60.0, -0.4, math.inf))
    only_jl = dataclasses.replace(C4, brk_k=())
    self.assertFalse(TN.brake_need(only_jl, 4, 80.0, 0.0, -2.0, 0.0, 60.0, -0.4, math.inf))
    self.assertTrue(TN.brake_need(only_jl, 4, 80.0, 0.0, -3.0, 0.0, 60.0, -0.4, math.inf))
    self.assertFalse(TN.brake_need(C4, 3, 80.0, 0.0, -9.0, 0.0, 60.0, -0.4, math.inf))  # nothing is on at bar 3: nothing to end

  def test_the_fall_limit_that_cannot_act_does_not_hold_the_need_back(self):
    """review MEDIUM 1: the fall limit acts only below 0.6 of braking (BRK_JL_HI): from there on its gate (the lead's acceleration -3.0) is not waited for"""
    self.assertEqual(TN.BRK_JL_HI, 0.6)
    args = lambda al, raw_law: (80.0, 0.0, al, 0.0, 60.0, raw_law, math.inf)  # noqa: E731
    self.assertTrue(TN.brake_need(C4, 4, 80.0, 0.0, -2.5, 0.0, 60.0, -0.6, math.inf))   # the softening gate (-2.0) is closed, the request is at 0.6: need
    self.assertTrue(TN.brake_need(C4, 4, *args(-2.5, -0.9)))
    self.assertFalse(TN.brake_need(C4, 4, *args(-2.5, -0.59)))                              # still lighter than 0.6: the fall limit can act
    self.assertFalse(TN.brake_need(C4, 4, *args(-1.5, -0.9)))                               # the softening's gate is open: the softening still acts
    only_jl = dataclasses.replace(C4, brk_k=())
    self.assertTrue(TN.brake_need(only_jl, 4, *args(0.0, -0.6)))
    self.assertFalse(TN.brake_need(only_jl, 4, *args(0.0, -0.59)))
    only_k = dataclasses.replace(C4, brk_jl=())
    self.assertFalse(TN.brake_need(only_k, 4, *args(-1.5, -0.9)))                           # (the softening alone does not care for the fall limit)


def Rig_off_scene():
  r = Rig(OFF)
  r.run(int(6.0 / DT), REF, 0.0)
  r.run(100, TestInTheLaw.D, -0.6)
  return r


class TestFollow(unittest.TestCase):
  """StockLikeLaw._follow on made-up outputs of the pair (o: with the item) and of the twin (ou: without it)"""
  EGO = Ego(v_ego=V, v_wheels_rear=V)
  CRUISE = Cruise(enabled=True, long_active=True, set_speed=75.0 * M, gap=4, main_on=True, set_speed_mph=75.0)

  @staticmethod
  def out(a, jl=1.0, ju=0.5, raw=None, tag='x'):
    return dict(aReqValue=a, aReqRaw=a if raw is None else raw, JerkLowerLimit=jl, JerkUpperLimit=ju, stopreq=0, tag=tag)

  def law(self, soft=True, need=False, sh_need=False):
    law = StockLikeLaw(C4)
    law.model.brk_soft, law.model.brk_need, law.shadow.brk_need = soft, need, sh_need
    return law

  def follow(self, law, o, ou, **kw):
    return law._follow(o, ou, kw.get('ego', self.EGO), kw.get('cruise', self.CRUISE))

  def test_with_no_lag_the_output_is_the_pairs_or_the_twins_as_it_is(self):
    o, ou = self.out(-0.3, 1.0, tag='pair'), self.out(-0.3, 0.7, tag='twin')
    self.assertIs(self.follow(self.law(soft=True), o, ou), o)
    law = self.law(soft=False)
    self.assertIs(self.follow(law, o, ou), ou)
    self.assertIs(self.follow(self.law(soft=False), o, ou), ou)

  def test_a_need_of_the_main_model_or_of_the_shadow_makes_the_request_catch_up_at_the_urgent_rate(self):
    """the pair's request (-0.3) is above the twin's (-0.5) for a while: nothing needs more braking, and it stays; with a need (of either model) it falls
    to the twin's at BRK_CATCH_JL: 4.0 m/s^3, 0.08 a frame"""
    for need, sh_need, expect in ((False, False, -0.3), (True, False, -0.38), (False, True, -0.38)):
      law = self.law(need=False)
      self.follow(law, self.out(-0.3), self.out(-0.5))
      law.model.brk_need, law.shadow.brk_need = need, sh_need
      out = self.follow(law, self.out(-0.3), self.out(-0.5, raw=-0.6))
      self.assertEqual(out['aReqValue'], expect, (need, sh_need))
      self.assertEqual(out['JerkLowerLimit'], 4.0 if need or sh_need else 1.0)

  def test_a_need_follows_the_lower_of_the_two_with_its_own_fields(self):
    law = self.law(need=True)
    self.follow(law, self.out(-0.3), self.out(-0.3))
    for _ in range(30):
      out = self.follow(law, self.out(-0.6, raw=-0.7, tag='pair'), self.out(-0.5, raw=-0.9, tag='twin'))
    self.assertEqual(out['aReqValue'], -0.6)   # (the pair is deeper than the twin: never lighter than the lower of the two)
    self.assertEqual(out['tag'], 'pair')
    out = self.follow(law, self.out(-0.5, raw=-0.7, tag='pair'), self.out(-0.6, raw=-0.9, tag='twin'))
    self.assertEqual(out['tag'], 'twin')
    # while the request catches up, its raw target is the lower of the two as well
    law = self.law(need=False)
    self.follow(law, self.out(-0.3), self.out(-0.5))
    law.model.brk_need = True
    out = self.follow(law, self.out(-0.3, raw=-1.0), self.out(-0.5, raw=-0.9))
    self.assertEqual((out['aReqValue'], out['aReqRaw']), (-0.38, -1.0))

  def test_without_a_need_the_target_is_the_pairs_while_the_item_acts_and_the_twins_else(self):
    for soft, expect in ((True, -0.3), (False, -0.5)):
      law = self.law(soft=soft)
      self.follow(law, self.out(-0.5), self.out(-0.5))
      for _ in range(60):
        out = self.follow(law, self.out(-0.3), self.out(-0.5))
      self.assertEqual(out['aReqValue'], expect)

  def need_ended(self, law):
    """a law that has sent the twin's -0.5 on a need (the pair's request is -0.3): the need ends"""
    law.model.brk_need = True
    self.follow(law, self.out(-0.3), self.out(-0.5))
    law.model.brk_need = False

  def test_a_need_holds_for_0_3_s_and_then_the_request_rises_at_the_upper_jerk_limit(self):
    law = self.law(soft=True)
    self.need_ended(law)
    self.assertEqual(TN.BRK_NEED_HOLD_S, 0.3)
    for i in range(15):   # 0.3 s: B stays off
      out = self.follow(law, self.out(-0.3, ju=0.5), self.out(-0.5, ju=0.3))
      self.assertEqual(out['aReqValue'], -0.5, i)
    out = self.follow(law, self.out(-0.3, ju=0.5), self.out(-0.5, ju=0.3))
    self.assertEqual(out['aReqValue'], -0.49)   # 0.5 m/s^3 * 0.02 s: the need is over, the request rises toward the pair's
    self.assertEqual(out['JerkUpperLimit'], 0.5)
    out = self.follow(law, self.out(-0.3, ju=0.5), self.out(-0.5, ju=0.3))
    self.assertEqual(out['aReqValue'], -0.48)

  def test_a_need_that_flickers_does_not_release(self):
    """the need is true every 5th step only: the request stays the twin's; without the hold it would rise 4 steps out of 5 and be caught up again"""
    law = self.law(soft=True)
    sent = []
    for i in range(100):
      law.model.brk_need = i % 5 == 0
      sent.append(self.follow(law, self.out(-0.3, ju=0.5), self.out(-0.5, ju=0.3))['aReqValue'])
    self.assertEqual(set(sent), {-0.5})

  def test_the_hold_is_cleared_with_the_state(self):
    for how in ('gas', 'cruise', 'stop', 'reset', 'main'):
      law = self.law(soft=True)
      self.need_ended(law)
      self.assertGreater(law.need_hold, 0)
      kw = {}
      o = self.out(-0.3)
      if how == 'gas':
        kw['ego'] = Ego(v_ego=V, v_wheels_rear=V, gas_pressed=True)
      elif how == 'cruise':
        kw['cruise'] = Cruise(enabled=False, main_on=True)
      elif how == 'stop':
        o['stopreq'] = 1
      if how == 'reset':
        law.reset()
      elif how == 'main':
        law.update(0.0, NO_TARGET, Ego(v_ego=V, v_wheels_rear=V), Cruise(enabled=False, main_on=False))
      else:
        self.follow(law, o, self.out(-0.5), **kw)
      self.assertEqual(law.need_hold, 0, how)

  def test_the_told_upper_jerk_limit_covers_the_rise(self):
    """review LOW 2: the rise is allowed the larger of the two upper limits, so that is what is told, also when the request reaches the pair's"""
    law = self.law(soft=True)
    self.need_ended(law)
    for _ in range(15):
      self.follow(law, self.out(-0.3, ju=0.5), self.out(-0.5, ju=0.3))
    # the twin's limit is the larger one: the rise is 4.0 * 0.02 = 0.08 a step, and the pair's request is reached in this step
    out = self.follow(law, self.out(-0.45, ju=0.3), self.out(-0.5, ju=4.0))
    self.assertEqual(out['aReqValue'], -0.45)
    self.assertEqual(out['JerkUpperLimit'], 4.0)

  def test_a_stop_hold_gas_or_no_engagement_clears_it_and_the_off_state_does_too(self):
    for kw in ({'ego': Ego(v_ego=V, v_wheels_rear=V, gas_pressed=True)}, {'cruise': Cruise(enabled=False, main_on=True)}):
      law = self.law()
      self.follow(law, self.out(-0.3), self.out(-0.3))
      self.assertIsNotNone(law.y_prev)
      self.follow(law, self.out(-0.3), self.out(-0.3), **kw)
      self.assertIsNone(law.y_prev)
    law = self.law()
    self.follow(law, self.out(-0.3), self.out(-0.3))
    o = self.out(-0.3)
    o['stopreq'] = 1
    self.follow(law, o, self.out(-0.3))
    self.assertIsNone(law.y_prev)

  def test_the_main_switch_off_clears_it(self):
    r = Rig(C4)
    r.run(10, TestInTheLaw.D, TestInTheLaw.REL)
    self.assertIsNotNone(r.law.y_prev)
    r.law.update(0.0, NO_TARGET, Ego(v_ego=V, v_wheels_rear=V), Cruise(enabled=False, main_on=False))
    self.assertIsNone(r.law.y_prev)


class TestTheTwinFollowsTheLawsLifeCycle(unittest.TestCase):
  def test_the_main_switch_off_resets_all_four_models(self):
    """review LOW 4: the twin and its shadow are reset with the main model and its shadow (the twin's ramp would carry over to the next start)"""
    r = Rig(C4)
    r.run(int(6.0 / DT), TestInTheLaw.D, TestInTheLaw.REL)
    law = r.law
    models = (law.model, law.shadow, law.twin, law.twin_shadow)
    self.assertTrue(all(m is not None and m.areq != 0.0 and m.engaged_prev for m in models))
    law.update(0.0, NO_TARGET, Ego(v_ego=V, v_wheels_rear=V), Cruise(enabled=False, main_on=False))
    for m in models:
      self.assertEqual((m.areq, m.brk_w, m.brkjl_w, m.band_w), (0.0, 0.0, 0.0, 0.0))

  def test_the_stand_in_gap_level_is_no_gap_change_for_all_four_models(self):
    law = StockLikeLaw(C4)
    cr = Cruise(enabled=True, long_active=True, set_speed=75.0 * M, gap=0, main_on=True, set_speed_mph=75.0)
    law.update(1000.0, Target(True, TargetSource.RADAR, 1, TestInTheLaw.D, TestInTheLaw.REL), Ego(v_ego=V, v_wheels_rear=V, v_cluster_mph=V / M), cr)
    models = (law.model, law.shadow, law.twin, law.twin_shadow)
    self.assertTrue(all(m is not None for m in models))
    self.assertEqual([m.prev_gap for m in models], [0, 0, 0, 0])
    self.assertEqual(law.last_gap, 0)
    self.assertNotEqual(StockLikeLaw.DEFAULT_GAP, 0)


class TestOnlyWithTheItemActing(unittest.TestCase):
  def test_a_binding_network_request_at_bar_3_is_not_a_need_of_the_item(self):
    """after the bar changes from 4 to 3 the carried ramp of the item falls at the table's rate, also while the network binds (the item is not on at bar 3:
    nothing to step aside from)"""
    r = Rig(C4)
    r.run(int(6.0 / DT), TestInTheLaw.D, TestInTheLaw.REL)
    r.bar = 3
    r.run(1, TestInTheLaw.D, TestInTheLaw.REL, net=-0.6)
    self.assertFalse(r.law.model.brk_need)
    self.assertLess(col(r, 2)[-1], TN.BRK_CATCH_JL)

  def test_a_closing_or_braking_lead_needs_only_the_parts_that_are_on(self):
    # the softening alone (no fall limit): it ends at the lead's acceleration -2.0 (and at a closing q of 4.0), not already at -1.0
    only_k = dataclasses.replace(C4, brk_jl=())
    self.assertFalse(TN.brake_need(only_k, 4, 80.0, 0.0, -1.5, 0.0, 60.0, -0.4, math.inf))
    self.assertTrue(TN.brake_need(only_k, 4, 80.0, 0.0, -2.0, 0.0, 60.0, -0.4, math.inf))
    # a closing speed of exactly the gate: q = c^2 / (2 (d - lo)) / 0.5 = 4.0 for d - lo = 20 and c = sqrt(80) (inside the float's rounding both ways)
    self.assertTrue(TN.brake_need(C4, 4, 80.0, -math.sqrt(80.0) - 1e-9, 0.0, 0.0, 60.0, -0.4, math.inf))


class TestTheWireAndTheAnticipationsJerk(unittest.TestCase):
  def test_the_jerk_limit_sent_is_at_least_the_cars_own_while_the_fall_limit_acts(self):
    """review F3: the request's own fall stays 0.3 m/s^3, the JerkLowerLimit on the wire is 0.5 at the lowest"""
    r = Rig(C4)
    r.run(int(6.0 / DT), REF, 0.0)
    n0 = len(r.log)
    r.run(100, TestInTheLaw.D, -0.6)
    w, jl, a = col(r, 4, n0), col(r, 2, n0), col(r, 1, n0 - 1)
    acting = w > 0.9
    self.assertGreater(int(acting.sum()), 20)
    self.assertEqual(TN.BRK_WIRE_JL, 0.5)
    self.assertEqual(round(float(jl[acting].min()), 2), 0.5)      # exactly the floor where the fall limit's own 0.3 (to 0.6) is below it
    self.assertTrue(np.array_equal(jl[w == 0.0], col(Rig_off_scene(), 2, n0)[w == 0.0]))  # (and the same as the law without it where the item does not act)
    fall = (a[:-1] - a[1:]) / DT
    self.assertLessEqual(((a[25:] - a[:-25]) / 0.5).max(), 0.36)  # the limit itself (0.3) is kept (over 0.5 s: the values are rounded to 0.01)
    self.assertLessEqual((fall - jl).max(), 0.5)

  def test_the_anticipations_jerk_is_capped_only_where_the_law_alone_would_not_fall(self):
    """review F4: the cap (ant_jerk, 0.5 m/s^3) is for an anticipation that holds the request while the law alone does not fall. The law's UNSOFTENED request
    is compared with the request: here it is -0.39, the request -0.27: it falls, so the anticipation's fall has the table's rate, also where the softened
    request (replaced by -0.1 here) is above the request. The anticipation (-0.45) is only 0.06 below the law, so the weights are still 0.75 (they would be 0
    for a deeper one). The model of the item is read (the request sent is the twin's while the anticipation binds)"""
    r = Rig(C4)
    r.run(int(6.0 / DT), TestInTheLaw.D, TestInTheLaw.REL)
    n0 = len(r.main)
    with mock.patch.object(TN, "anticipation", return_value=-0.45), mock.patch.object(TN, "brake_soften", return_value=-0.1):
      r.run(30, TestInTheLaw.D, TestInTheLaw.REL)
    a = np.array(r.main[n0:])
    self.assertTrue(r.law.model.ant_active)
    self.assertLessEqual(int(np.argmax(a <= -0.44)), 12)         # 0.175 at the table's 1.0 m/s^3 is 9 frames (at 0.5 m/s^3: 18)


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
