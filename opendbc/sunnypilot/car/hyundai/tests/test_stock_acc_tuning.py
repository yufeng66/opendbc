"""
Tests of the tuning of the law for controller 3 (stock_acc/tuning.py): gradual acceleration (item 2), early gentle braking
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
OFF = dict(accel_ju_scale=1.0, accel_snap=0.0, accel_cap=(), ant_k=0.0, stop_end_a=0.0, stop_ref_shift=0.0, rel_jerk=0.0, deadband=0.0)
TUNED_OFF = dataclasses.replace(TUNED_PARAMS, **OFF)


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
    self.assertEqual(TN.accel_cap(p, 0.0), 1.5)
    self.assertAlmostEqual(TN.accel_cap(p, 10.0), 1.25)
    self.assertEqual(TN.accel_cap(p, 40.0), 1.0)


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
  """lead stops at 1 or 2 m/s^2 from 10, 15 and 20 m/s; a standing lead at 60 to 190 m. Tuned against the copy, both StopReq models:
  no collision, and the final gap is no closer than the copy's minus 0.5 m and never closer than 3.5 m (the real final gap of the
  car's own cruise); the stop is not harder at the touch (-0.7 at most) or at 1 m/s (0.2 m/s^2 more than the copy at most)."""

  def test_final_gap_and_no_collision(self):
    for scene in sim.stop_scenes():
      for model_ in ("keep", "fixed"):
        c, t = sim.run_stop(DEFAULT_PARAMS, scene, model_), sim.run_stop(TUNED_PARAMS, scene, model_)
        self.assertIsNotNone(t, (scene[0], model_))
        self.assertGreater(t["gap_min"], 3.5, (scene[0], model_))
        self.assertGreaterEqual(t["gap_final"], max(c["gap_final"] - 0.5, 3.5), (scene[0], model_, c["gap_final"], t["gap_final"]))

  def test_the_end_of_the_stop_is_not_harder(self):
    for scene in sim.stop_scenes():
      c, t = sim.run_stop(DEFAULT_PARAMS, scene, "keep"), sim.run_stop(TUNED_PARAMS, scene, "keep")
      self.assertGreater(t["a_touch"], -0.7, scene[0])
      self.assertGreaterEqual(t["a_at_1"], c["a_at_1"] - 0.2, scene[0])  # not harder at 1 m/s
      self.assertGreaterEqual(t["amin"], c["amin"] - 0.35, scene[0])  # the deepest braking: at most 0.35 m/s^2 more than the copy


if __name__ == "__main__":
  unittest.main()
