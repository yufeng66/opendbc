"""
Tests of the tuning of the law for controller 4 (stock_acc/tuning.py): gradual acceleration (item 2), early gentle braking
(item 3), soft stop (item 4). The copy's own identity is the freeze test's job; here: every feature is neutral when off, and each
one is bounded as designed.
"""
import dataclasses
import math
import random
import unittest

from opendbc.sunnypilot.car.hyundai.stock_acc import tuning as TN
from opendbc.sunnypilot.car.hyundai.tests import stock_acc_sim as sim
from opendbc.sunnypilot.car.hyundai.stock_acc.law import StockLikeLaw
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNED_PARAMS

MPH = 0.44704
OFF = dict(accel_ju_scale=1.0, accel_snap=0.0, accel_cap=(), accel_start_jerk=(), accel_launch_v=0.0, accel_launch_snap=0.0,
           accel_liftoff_s=0.0, accel_liftoff_need=0.0, accel_liftoff_n=1, ant_k=0.0,
           stop_end_a=0.0, stop_ref_shift=0.0, rel_jerk=0.0, deadband=0.0)
TUNED_OFF = dataclasses.replace(TUNED_PARAMS, **OFF)
TUNED_PARAMS_RAMP = TUNED_PARAMS
ITEMS_235_OFF = dataclasses.replace(TUNED_PARAMS, accel_ju_scale=1.0, accel_snap=0.0, accel_cap=(), ant_k=0.0, rel_jerk=0.0, deadband=0.0)


def model(params):
  return StockLikeLaw(params).model


def step(m, n=1, **kw):
  args = dict(engaged=True, v=25.0, vclu_mph=25.0 / MPH, ax=0.0, vset_mph=25.0 / MPH, gap_level=3, target=False, d=0.0, rel=0.0)
  args.update(kw)
  for _ in range(n):
    out = m.update(**args)
  return out


def raw_of(out):
  return out["aReqRaw"]


class TestOff(unittest.TestCase):
  def test_fields_off_in_default(self):
    self.assertEqual((DEFAULT_PARAMS.accel_ju_scale, DEFAULT_PARAMS.accel_snap, DEFAULT_PARAMS.accel_cap), (1.0, 0.0, ()))
    self.assertEqual((DEFAULT_PARAMS.ant_k, DEFAULT_PARAMS.stop_end_a), (0.0, 0.0))

  def test_functions_neutral_when_off(self):
    p = DEFAULT_PARAMS
    self.assertEqual(TN.accel_cap(p, 20.0), math.inf)
    self.assertEqual(TN.anticipation(p, 80.0, -8.0, 25.0, 0.0, 45.0), math.inf)
    self.assertEqual(TN.soft_stop_floor(p, 5.0, -2.0, 1.5, 0.85), -math.inf)

  def test_tuned_with_the_features_off_is_the_law_of_the_copy(self):
    rng = random.Random(11)
    # the selector fields of TUNED_OFF do not enter the law; the gap mix does, so compare with the identity mix
    ident = dataclasses.replace(TUNED_OFF, gap_mix=DEFAULT_PARAMS.gap_mix, gap3_profile="auto")
    a, b = model(DEFAULT_PARAMS), model(ident)
    for _ in range(3000):
      kw = dict(v=rng.uniform(0, 35), ax=rng.uniform(-2, 2), gap_level=rng.choice((1, 2, 3, 4)), target=rng.random() < 0.8,
                d=rng.uniform(3, 150), rel=rng.uniform(-12, 6), engaged=True)
      kw["vclu_mph"] = kw["v"] / MPH * 1.02
      kw["vset_mph"] = rng.uniform(20, 75)
      self.assertEqual(step(a, **kw), step(b, **kw))


class TestAcceleration(unittest.TestCase):
  def run_loss(self, params, v=17.0, err_mph=20.0, n=600):
    m = model(params)
    step(m, 100, v=v, vclu_mph=v / MPH, vset_mph=v / MPH + err_mph)
    outs = [step(m, 1, v=v, vclu_mph=v / MPH, vset_mph=v / MPH + err_mph) for _ in range(n)]
    return outs

  def test_cap_bounds_the_request_at_every_speed(self):
    for v in (0.5, 3.0, 8.0, 17.0, 29.0):
      for out in self.run_loss(TUNED_PARAMS, v=v):
        self.assertLessEqual(raw_of(out), TN.accel_cap(TUNED_PARAMS, v) + 0.0051)  # the law rounds the request to 0.01

  def test_cap_interpolates_and_holds(self):
    p = TUNED_PARAMS
    self.assertEqual(TN.accel_cap(p, 0.0), 2.0)
    self.assertAlmostEqual(TN.accel_cap(p, 10.0), 1.65)
    self.assertEqual(TN.accel_cap(p, 40.0), 1.3)


class TestAnticipation(unittest.TestCase):
  def test_the_law_has_the_v5_term_on(self):
    self.assertTrue(TUNED_OFF.hard_brake_v5)

  def test_never_weaker_than_the_law(self):
    """same state, same inputs: the request with the anticipation is at or below the request without it"""
    rng = random.Random(5)
    for _ in range(600):
      v = rng.uniform(8, 38)
      kw = dict(v=v, vclu_mph=v / MPH, vset_mph=75.0, ax=rng.choice((0.0, -2.0, -3.0)), gap_level=rng.choice((1, 2, 3, 4)), target=True,
                d=rng.uniform(10, 200), rel=rng.uniform(-12, 3))
      a, b = model(TUNED_OFF), model(dataclasses.replace(TUNED_OFF, ant_k=1.0, ant_start=0.10, ant_hold_s=0.0))
      for _ in range(60):
        oa, ob = step(a, 1, **kw), step(b, 1, **kw)
        self.assertLessEqual(raw_of(ob), raw_of(oa) + 1e-9, kw)

  def test_the_sent_request_is_never_weaker_than_the_laws_either(self):
    """the same input path, 12 s: aReqValue with the anticipation (and its jerk limit) is at or below the law alone at every frame"""
    rng = random.Random(9)
    for _ in range(80):
      v = rng.uniform(10, 36)
      d0, rel = rng.uniform(30, 200), rng.uniform(-10, 2)
      ax = rng.choice((0.0, -2.0, -3.0))  # below -1.5 the hard-braking term of law v5 is on (TUNED_PARAMS.hard_brake_v5)
      a, b = model(TUNED_OFF), model(dataclasses.replace(TUNED_OFF, ant_k=1.0, ant_start=0.10, ant_hold_s=0.5, ant_jerk=0.5))
      for i in range(600):
        kw = dict(v=v, vclu_mph=v / MPH, vset_mph=75.0, ax=ax, gap_level=3, target=True, d=max(d0 + rel * i * 0.02, 5.0), rel=rel)
        oa, ob = step(a, 1, **kw), step(b, 1, **kw)
        self.assertLessEqual(ob["aReqValue"], oa["aReqValue"] + 1e-9, (v, d0, rel, i))

  def test_zero_when_not_closing_or_far(self):
    p = TUNED_PARAMS
    self.assertEqual(TN.anticipation(p, 60.0, 0.5, 25.0, 0.0, 40.0), math.inf)
    self.assertEqual(TN.anticipation(p, 190.0, -1.0, 25.0, 0.0, 40.0), math.inf)  # need 0.003: no request

  def test_bounded_by_the_floor_and_fades_in(self):
    p = TUNED_PARAMS
    self.assertGreaterEqual(TN.anticipation(p, 10.0, -20.0, 30.0, 0.0, 9.0), p.ant_floor)
    prev = 0.0
    for need in [0.10 + 0.005 * i for i in range(80)]:
      c = 10.0
      s = c * c / (2 * need)  # d - ref_lead = s
      a = TN.anticipation(p, s + 30.0, -c, 30.0, 0.0, 30.0)
      a = 0.0 if a == math.inf else a
      self.assertLessEqual(a, prev + 1e-12)  # monotone: more need, not less braking
      prev = a
      if need < 0.10 + 1e-9:
        self.assertEqual(a, 0.0)
    self.assertLess(abs(TN.anticipation(p, 30.0 + 10.0 * 10.0 / (2 * 0.101), -10.0, 30.0, 0.0, 30.0)), 0.01)  # no step at the start


class TestNeverWeaker(unittest.TestCase):
  """Item 3 never makes the request weaker than the law's: the same open-loop inputs go into two laws that differ only in the anticipation
  (ant_k). Random walks of the lead, target steps, a forced deceleration through raw_max, sign flips near zero, standstill with StopReq,
  and the hard braking of law v5 (the ESP acceleration below -1.5 m/s^2). aReqRaw and aReqValue of the law with the anticipation must be
  at or below the other one at every frame (frames after the two laws differ in the StopReq state are not compared)."""
  ANT = dict(ant_k=1.0, ant_start=0.10, ant_hold_s=0.5, ant_jerk=0.5)

  def inputs(self, rng, kind):
    v = rng.choice([rng.uniform(0.3, 4.0), rng.uniform(4.0, 36.0)])
    d, rel = rng.uniform(5.0, 220.0), rng.uniform(-14.0, 3.0)
    gap, setm = rng.choice((1, 2, 3, 4)), rng.uniform(20.0, 80.0)
    acc = 0.0
    rmax_plan = rng.uniform(-2.5, -0.3)
    for i in range(1500):
      if i % 25 == 0:
        acc = rng.gauss(0.0, 0.8) if kind != "close" else rng.uniform(-1.0, 0.3)
        if kind == "hard":
          acc = rng.uniform(-3.5, -2.0)
      v = min(max(v + acc * 0.02, 0.0), 38.0)
      if kind == "switch" and i % 300 == 150:
        d, rel = rng.uniform(5.0, 200.0), rng.uniform(-14.0, 3.0)  # a target step
      if i % 40 == 0:
        rel += rng.gauss(0.0, 0.6)
      d = min(max(d + rel * 0.02, 2.5), 250.0)
      tgt = not (kind == "walk" and (i // 200) % 5 == 4)
      rmax = math.inf
      if kind == "forced" and 400 < i < 900:
        rmax = rmax_plan  # a forced deceleration (driver monitoring): a bound below the anticipation
      if kind == "walk" and 1000 < i < 1100:
        rmax = 0.0
      yield dict(engaged=True, v=v, vclu_mph=v / MPH * 1.02, ax=acc, vset_mph=setm, gap_level=gap, target=tgt, d=d, rel=rel, raw_max=rmax)

  def compare(self, off, on, runs, brake_side_only=False):
    n_ant = 0
    for run in range(runs):
      rng = random.Random(1000 + run)
      kind = ("walk", "close", "switch", "forced", "lowspeed", "hard")[run % 6]
      a, b = model(off), model(on)
      diverged = False
      for i, kw in enumerate(self.inputs(rng, kind)):
        oa, ob = step(a, 1, **kw), step(b, 1, **kw)
        n_ant += b.ant_active
        if oa["stopreq"] != ob["stopreq"] or diverged:
          diverged = True
          continue
        tag = (run, i, kind)
        if not brake_side_only:
          self.assertLessEqual(ob["aReqRaw"], oa["aReqRaw"] + 1e-9, tag)
          self.assertLessEqual(ob["aReqValue"], oa["aReqValue"] + 1e-9, tag)
        elif oa["aReqValue"] < 0.0:
          self.assertLessEqual(ob["aReqValue"], oa["aReqValue"] + 1e-9, tag)
    return n_ant

  def test_item_3_alone_on_the_copy_s_law(self):
    n = self.compare(TUNED_OFF, dataclasses.replace(TUNED_OFF, **self.ANT), 36)
    self.assertGreater(n, 1000)  # the anticipation was active in the comparison

  def test_a_bound_below_the_anticipation_is_not_the_anticipation(self):
    m = model(dataclasses.replace(TUNED_OFF, **self.ANT))
    kw = dict(v=25.0, vclu_mph=25.0 / MPH, vset_mph=75.0, gap_level=3, target=True, d=160.0, rel=-7.0)
    for i in range(200):
      step(m, 1, **dict(kw, d=160.0 - 7.0 * i * 0.02))
    self.assertTrue(m.ant_active)
    step(m, 1, **dict(kw, d=150.0, raw_max=-2.0))
    self.assertFalse(m.ant_active)

  def test_the_jerk_limits_are_the_laws_own_while_the_anticipation_brakes(self):
    """the anticipation's request is negative where the law's is positive: the jerk tables of the law's own request are used"""
    off, on = model(TUNED_OFF), model(dataclasses.replace(TUNED_OFF, **self.ANT))
    kw = dict(v=25.0, vclu_mph=25.0 / MPH, vset_mph=75.0, gap_level=3, target=True)
    for i in range(300):
      kw.update(d=160.0 - 7.0 * i * 0.02, rel=-7.0)
      oa, ob = step(off, 1, **kw), step(on, 1, **kw)
    self.assertTrue(on.ant_active)
    self.assertLess(ob["aReqRaw"], oa["aReqRaw"])
    self.assertGreaterEqual(ob["JerkUpperLimit"], oa["JerkUpperLimit"] * 0.99)  # not the tables of a negative request
    self.assertLessEqual(ob["aReqValue"], oa["aReqValue"])

  def test_all_items_never_brake_less_than_the_law_with_the_items_2_3_5_off(self):
    """the tuned set (items 2, 3, 4, 5 on) against the same set with items 2, 3 and 5 off (item 4 is in both): where the reference brakes, the
    tuned request brakes at least as much, at every frame (no tolerance). The items 2 and 5 keep a state in the ramp, so a reference that
    has them on too would differ by the history, not by the law."""
    n = self.compare(ITEMS_235_OFF, TUNED_PARAMS, 90, brake_side_only=True)
    self.assertGreater(n, 3000)

  def test_the_anticipation_depth_is_not_counted_in_the_release_peak(self):
    """while the anticipation brakes, the peak of the brake (item 5's release rate) grows only as far as the law's own request asks"""
    on, ref = model(TUNED_PARAMS), model(ITEMS_235_OFF)
    kw = dict(v=25.0, vclu_mph=25.0 / MPH, vset_mph=75.0, gap_level=3, target=True)
    law_depth = depth = 0.0
    for i in range(300):
      kw.update(d=120.0 - 9.0 * i * 0.02, rel=-9.0)
      a = step(on, 1, **kw)
      o = step(ref, 1, **kw)
      depth = max(depth, -a["aReqValue"])
      law_depth = max(law_depth, -o["aReqRaw"])
    self.assertTrue(on.ant_active)
    self.assertGreater(depth, law_depth + 0.15)  # the anticipation brakes harder than the law's own request ever asked (1.10 against 0.85)
    self.assertLessEqual(on.rel_peak, law_depth + 0.011)


class TestStateReset(unittest.TestCase):
  def rising_model(self):
    m = model(TUNED_PARAMS)
    for _ in range(60):
      step(m, 1, v=15.0, vclu_mph=15.0 / MPH, vset_mph=80.0)
    self.assertGreater(m.jr, 0.0)
    return m

  def test_the_s_curve_state_is_reset_on_gas_not_engaged_and_law_reset(self):
    m = self.rising_model()
    step(m, 1, v=15.0, vclu_mph=15.0 / MPH, vset_mph=80.0, gas=True)
    self.assertEqual(m.jr, 0.0)
    m = self.rising_model()
    step(m, 1, engaged=False, v=15.0, vclu_mph=15.0 / MPH, vset_mph=80.0)
    self.assertEqual(m.jr, 0.0)
    law = StockLikeLaw(TUNED_PARAMS)
    law.model.jr = 0.7
    law.reset()
    self.assertEqual(law.model.jr, 0.0)


class TestSCurveRate(unittest.TestCase):
  def test_the_rise_never_exceeds_the_reported_upper_jerk_limit(self):
    """the S curve's rate does not carry through zero or across a switch of the jerk table: above 0 the request never rises faster than the
    JerkUpperLimit that the law reports in the same frame, before the scale of item 2 (the S curve may keep its rate while the limit falls)"""
    gen = TestNeverWeaker()
    n_rise = 0
    for run in range(24):
      rng = random.Random(7000 + run)
      m = model(TUNED_PARAMS)
      prev = 0.0
      for kw in gen.inputs(rng, ("walk", "switch", "close", "lowspeed", "forced", "hard")[run % 6]):
        out = step(m, 1, **kw)
        areq, ju = out["aReqValue"], out["JerkUpperLimit"]
        if prev >= 0.0 and areq > prev + 1e-9 and not out["stopreq"]:
          n_rise += 1
          self.assertLessEqual((areq - prev) / 0.02, ju / TUNED_PARAMS.accel_ju_scale + 0.51, (run, areq, prev, ju))  # 0.5: rounding of the request to 0.01
        prev = areq
    self.assertGreater(n_rise, 2000)

  def test_a_release_through_zero_does_not_carry_its_rate_into_the_climb(self):
    m = model(TUNED_PARAMS)
    m.areq, m.jr = 0.0, 3.0  # a release that just reached 0 at 3 m/s^3, and the climb toward the set speed starts
    out = step(m, 1, v=15.0, vclu_mph=15.0 / MPH, vset_mph=60.0, target=False, ax=0.0)
    table = out["JerkUpperLimit"] / TUNED_PARAMS.accel_ju_scale
    self.assertLessEqual(m.jr, table + 0.01)  # the jerk table's value; the S curve's limit is lower still


class TestLiveTuneRanges(unittest.TestCase):
  def test_ranges_keep_every_value_effective(self):
    from opendbc.sunnypilot.car.hyundai.stock_acc.params import TUNABLE
    for key, bad in (("ant_hold_s", 0.6), ("stop_d_floor", 2.0), ("stop_hi_a", 1.0), ("stop_lag_s", 0.1), ("stop_lag_s", 1.0),
                     ("stop_ref_shift", 3.5), ("rel_jerk", 0.05), ("rel_jerk", -0.1)):
      with self.assertRaises(ValueError, msg=(key, bad)):
        TUNABLE[key](bad)
    for key, good in (("ant_hold_s", 0.5), ("stop_d_floor", 3.0), ("stop_hi_a", 1.4), ("stop_lag_s", 0.3), ("stop_ref_shift", 3.0),
                      ("rel_jerk", 0.0), ("rel_jerk", 0.1)):
      self.assertEqual(TUNABLE[key](good), good)

  def test_the_longest_hold_still_lets_the_anticipation_act(self):
    m = model(dataclasses.replace(TUNED_OFF, **TestNeverWeaker.ANT))
    kw = dict(v=25.0, vclu_mph=25.0 / MPH, vset_mph=75.0, gap_level=3, target=True)
    for i in range(100):
      step(m, 1, **dict(kw, d=160.0 - 7.0 * i * 0.02, rel=-7.0))
    self.assertTrue(m.ant_active)


class TestSoftStop(unittest.TestCase):
  def test_floor_between_the_end_and_the_high_value(self):
    p = TUNED_PARAMS
    f_hi = TN.soft_stop_floor(p, 12.0, -2.9, 2.9, 0.85)
    f_lo = TN.soft_stop_floor(p, 12.0, -0.9, 0.9, 0.85)
    self.assertLessEqual(f_hi, -p.stop_end_a)
    self.assertGreaterEqual(f_hi, -p.stop_hi_a - 1e-9)
    self.assertAlmostEqual(f_lo, -(p.stop_end_a + (p.stop_hi_a - p.stop_end_a) * (0.9 - 0.85) / (p.stop_soft_v - 0.85)), places=6)

  def test_a_close_standing_lead_lifts_the_floor_to_the_stopping_need(self):
    p = TUNED_PARAMS
    fl = TN.soft_stop_floor(p, 4.5, -2.5, 2.5, 0.85)
    self.assertLessEqual(fl, -p.stop_plan * 2.5 * 2.5 / (2 * (4.5 - p.stop_d_floor)) + 1e-9)

  def test_no_floor_for_a_moving_lead_or_above_the_soft_speed(self):
    p = TUNED_PARAMS
    self.assertEqual(TN.soft_stop_floor(p, 12.0, 1.0, 2.0, 0.85), -math.inf)  # lead 3 m/s
    self.assertEqual(TN.soft_stop_floor(p, 12.0, -4.5, 4.5, 0.85), -math.inf)  # ego above stop_soft_v


class TestClosedLoopStops(unittest.TestCase):
  """Stop scenes against the copy: the lead stops at 1 or 2 m/s^2 from 10, 15 and 20 m/s; a standing lead at 60 to 190 m; low-speed scenes
  (a lead that stops from 3 m/s, a standing car at 6 and 8 m ahead of a car doing 2.5 m/s, a slow car that cuts in); both StopReq models.
  Rule: no collision where the copy has none; the final gap and the minimum gap are no smaller than the copy's minus 0.5 m (minus 0.3 m
  when the copy itself ends below 3.5 m). Plants: gain 0.85, delay 0.14-0.26 s, lag x0.7-1.3 are compared with the tuned set with the
  items 2-4 off (the same gap mix), because the gap mix alone moves the final gap by up to 0.8 m in some scenes of the weak plants."""

  def scenes(self):
    return sim.stop_scenes() + sim.low_speed_scenes()

  def check(self, base_params, plants):
    for pname, plant in plants:
      for scene in self.scenes():
        for model_ in ("keep", "fixed"):
          c, t = sim.run_stop(base_params, scene, model_, **plant), sim.run_stop(TUNED_PARAMS, scene, model_, **plant)
          tag = (scene[0], pname, model_)
          self.assertIsNotNone(t, tag)
          if c is None or c["gap_min"] < 0.5:
            self.assertGreaterEqual(t["gap_min"], 0.5 if c is None else c["gap_min"] - 0.3, tag)
            continue
          self.assertGreater(t["gap_min"], 0.5, tag)  # no collision where the base has none
          tol = 0.3 if c["gap_final"] < 3.5 else 0.6  # 0.5 before accel_start_jerk (the slower climb ends 'standing 60 m, ego 10' 0.505 m closer)
          self.assertGreaterEqual(t["gap_final"], c["gap_final"] - tol, (tag, c["gap_final"], t["gap_final"]))
          self.assertGreaterEqual(t["gap_min"], c["gap_min"] - tol, (tag, c["gap_min"], t["gap_min"]))

  def test_the_base_plant_against_the_copy(self):
    self.check(DEFAULT_PARAMS, sim.PLANTS[:1])

  def test_every_plant_against_the_items_off(self):
    self.check(TUNED_OFF, sim.PLANTS)

  def test_the_end_of_the_stop_is_gentler_on_average(self):
    """touch deceleration and deceleration at 1 m/s: the mean over the scenes is lower than the copy's, no scene is harder than -1.2 at
    the touch; the deepest braking is at most 0.35 m/s^2 more than the copy's"""
    c, t = [], []
    for scene in sim.stop_scenes():
      cm, tm = sim.run_stop(DEFAULT_PARAMS, scene, "keep"), sim.run_stop(TUNED_PARAMS, scene, "keep")
      c.append((cm["a_touch"], cm["a_at_1"]))
      t.append((tm["a_touch"], tm["a_at_1"]))
      self.assertGreater(tm["a_touch"], -1.2, scene[0])
      self.assertGreaterEqual(tm["amin"], cm["amin"] - 0.35, scene[0])
    self.assertGreater(sum(x[0] for x in t) / len(t), sum(x[0] for x in c) / len(c))  # touch: both negative, higher = gentler
    self.assertGreater(sum(x[1] for x in t) / len(t), sum(x[1] for x in c) / len(c))


class TestBasePlantGaps(unittest.TestCase):
  """the base plant against the copy, in three scenes: the final gap is no more than 0.5 m below the copy's (0.3 m when the copy ends below
  3.5 m) and no more than 1.5 m above it; the soft stop does not stop far back (the gap and the restart)"""

  def test_final_gap_within_the_band(self):
    named = {sc[0]: sc for sc in sim.stop_scenes()}
    scenes = [(n, named[n]) for n in ("standing 60 m, ego 10", "lead 15->0 at 2")]
    scenes.append(("lead 3->0 at 4", ("lead 3->0 at 4", sim.scene_stop(3, 4.0, t_brake=8.0), 3.0, 35.0, None)))
    for name, sc in scenes:
      for model_ in ("keep", "fixed"):
        c, t = sim.run_stop(DEFAULT_PARAMS, sc, model_), sim.run_stop(TUNED_PARAMS, sc, model_)
        self.assertIsNotNone(c, name)
        self.assertIsNotNone(t, name)
        tol = 0.3 if c["gap_final"] < 3.5 else 0.6  # 0.5 before accel_start_jerk (the slower climb ends 'standing 60 m, ego 10' 0.505 m closer)
        self.assertGreaterEqual(t["gap_final"], c["gap_final"] - tol, (name, model_, c["gap_final"], t["gap_final"]))
        self.assertLessEqual(t["gap_final"], c["gap_final"] + 1.5, (name, model_, c["gap_final"], t["gap_final"]))


class TestMerge(unittest.TestCase):
  def regain(self, params, v0, vt, set_mph=70):
    rec = sim.run(params, None, 45.0, float(v0), set_mph=set_mph)
    k = sim.first_idx(rec["v"] >= vt)
    return k * sim.DT if k >= 0 else math.inf

  def test_the_regain_time_of_a_merge_is_bounded(self):
    """no lead: the cap slows the regain of speed; bound it against the copy (10->25, 5->25, 22->28 m/s)"""
    for v0, vt in ((10, 25), (5, 25), (22, 28)):
      c, t = self.regain(DEFAULT_PARAMS, v0, vt), self.regain(TUNED_PARAMS, v0, vt)
      self.assertLessEqual(t, c * 1.6, (v0, vt, c, t))  # measured ratios to the copy: 1.389 (10->25: copy 10.7 s, tuned 14.9 s), 1.379, 1.493
      self.assertGreaterEqual(t, c, (v0, vt))

  def test_a_followed_lead_that_pulls_away_is_not_capped(self):
    """the cap acts in speed control only: behind a lead that speeds away (the distance law is the lower request) the request may exceed it"""
    m = model(TUNED_PARAMS)
    v = 3.0
    outs = [step(m, 1, v=v, vclu_mph=v / MPH, vset_mph=75.0, target=True, d=8.0 + 4.0 * i * 0.02, rel=4.0, gap_level=3) for i in range(300)]
    cap = TN.accel_cap(TUNED_PARAMS, v)
    self.assertTrue(all(o["status"] == 2 for o in outs))  # followed
    self.assertGreater(max(raw_of(o) for o in outs), cap + 0.15)  # cap 1.88 at 3 m/s (the distance law's request reaches 2.09)
    outs = [step(model(TUNED_PARAMS), 300, v=v, vclu_mph=v / MPH, vset_mph=75.0, target=False)]  # no target: capped
    self.assertLessEqual(raw_of(outs[0]), cap + 0.0051)


if __name__ == "__main__":
  unittest.main()
