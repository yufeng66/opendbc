"""
Tests of item 5 of the tuned controller (controller 4), smoothness: the soft release of the brake (rel_jerk) and the dead band of the
speed control (deadband). Rules: both levers are off in the copy; neither makes braking weaker or later than the law's own ramp (the soft release only
keeps the brake on longer; the dead band only zeroes small positive requests of the plain speed control).
"""
import dataclasses
import math
import random
import unittest

from opendbc.sunnypilot.car.hyundai.stock_acc import tuning as TN
from opendbc.sunnypilot.car.hyundai.stock_acc.law import DT, StockLikeLaw
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNABLE, TUNED_PARAMS, apply_live_tune
from opendbc.sunnypilot.car.hyundai.tests import stock_acc_sim as sim

MPH = 0.44704
OFF5 = dict(rel_jerk=0.0)
ONLY_REL = TUNED_PARAMS
BEFORE = dataclasses.replace(TUNED_PARAMS, **OFF5)  # the tuned controller of items 1-4
NO_REL = BEFORE


def model(params):
  return StockLikeLaw(params).model


def step(m, **kw):
  args = dict(engaged=True, v=25.0, vclu_mph=25.0 / MPH, ax=0.0, vset_mph=25.0 / MPH, gap_level=3, target=False, d=0.0, rel=0.0)
  args.update(kw)
  return m.update(**args)


class TestOff(unittest.TestCase):
  def test_fields_off_in_the_copy(self):
    self.assertEqual(DEFAULT_PARAMS.rel_jerk, 0.0)

  def test_functions_neutral_when_off(self):
    self.assertEqual(TN.release_rate(DEFAULT_PARAMS, -1.0, -0.5, True), math.inf)

  def test_tuned_values_are_inside_the_live_tune_ranges(self):
    for k in ("rel_jerk", "rel_time"):
      self.assertIn(k, TUNABLE)
      TUNABLE[k](getattr(TUNED_PARAMS, k))
    # a live tune can turn each lever off, and rejects values outside the range
    p = apply_live_tune(TUNED_PARAMS, '{"rel_jerk": 0}')
    self.assertEqual(p.rel_jerk, 0.0)
    for bad in ('{"rel_jerk": -1}', '{"rel_jerk": 9}', '{"rel_time": 0.1}'):
      self.assertEqual(apply_live_tune(TUNED_PARAMS, bad), TUNED_PARAMS)

  def test_levers_off_is_the_law_of_items_1_to_4(self):
    # the three levers off give the law a second instance without them gives: identical outputs on random inputs, and identical to the
    # tuned set of before when only they are switched off
    rng = random.Random(5)
    a, b = model(BEFORE), model(dataclasses.replace(TUNED_PARAMS, rel_jerk=0.0, rel_time=3.0))
    for _ in range(3000):
      kw = dict(v=rng.uniform(0, 35), ax=rng.uniform(-2, 2), gap_level=rng.choice((1, 2, 3, 4)), target=rng.random() < 0.8,
                d=rng.uniform(3, 150), rel=rng.uniform(-12, 6))
      kw["vclu_mph"] = kw["v"] / MPH * 1.02
      kw["vset_mph"] = rng.uniform(20, 75)
      self.assertEqual(step(a, **kw), step(b, **kw))


def random_drive(rng, n, near_set=False):
  """a random sequence of law inputs: speed, lead (d, rel) as random walks, targets that come and go, set speed steps"""
  v, d, rel = rng.uniform(2, 33), rng.uniform(8, 120), rng.uniform(-6, 4)
  vset = rng.uniform(25, 75)
  target = True
  out = []
  for i in range(n):
    if i % 50 == 0:
      rel = max(-14.0, min(6.0, rel + rng.gauss(0, 1.5)))
      if rng.random() < 0.05:
        target = not target
      if rng.random() < 0.03:
        vset = rng.uniform(20, 75)
    d = max(3.0, d + rel * DT)
    v = max(0.0, v + rng.gauss(0, 0.02))
    if near_set:
      vset = v / MPH * 1.02 + rng.choice((-1.0, -0.5, 0.0, 0.5, 1.0, 1.5))
    out.append(dict(v=v, vclu_mph=v / MPH * 1.02, ax=rng.gauss(0, 0.3), vset_mph=vset, gap_level=3, target=target, d=d, rel=rel))
  return out


class TestSoftRelease(unittest.TestCase):
  def test_the_request_is_never_weaker_than_without_the_lever(self):
    # same inputs, the law's raw request does not depend on the ramp: while the law's own request is braking the ramp with the cap is
    # at or below it at every frame (the cap only slows the rise); above 0 the S curve of the rise (item 2) can land a little later
    # (at most 0.2 m/s^2 above the law's own value, a request that accelerates anyway)
    rng = random.Random(21)
    worst = 0.0
    excess = 0.0
    for _ in range(120):
      a, b = model(NO_REL), model(ONLY_REL)
      for kw in random_drive(rng, 600):
        o1, o2 = step(a, **kw), step(b, **kw)
        self.assertEqual(o1["aReqRaw"], o2["aReqRaw"])
        self.assertEqual(o1["stopreq"], o2["stopreq"])
        if o1["aReqValue"] < 0.0:
          # the two ramps may differ by the timing of the S curve's start in an earlier climb (one step of the rise, 0.02 m/s^2; the slow
          # climb of accel_start_jerk keeps such an offset for seconds, and it carries into the next fall): 0.025 allowed (two steps of 0.01)
          self.assertLessEqual(o2["aReqValue"], o1["aReqValue"] + 0.025)
        worst = max(worst, o1["aReqValue"] - o2["aReqValue"])
        excess = max(excess, o2["aReqValue"] - o1["aReqValue"])
    self.assertGreater(worst, 0.05)  # the lever does something in these drives
    self.assertLess(excess, 0.2)

  def test_the_rise_rate_is_bounded_and_every_release_ends_within_the_time(self):
    # brake at depth, then the lead is gone and the speed control wants +0.6 or more: how fast does the request come to 0?
    for depth in (0.3, 0.6, 1.0, 1.5, 2.0, 3.0):
      for v in (8.0, 20.0, 30.0):
        for target in (True, False):
          m = model(ONLY_REL)
          step(m, v=v, vclu_mph=v / MPH, vset_mph=v / MPH + 10.0, target=target, d=150.0, rel=0.0)  # engage (the ramp starts from 0)
          m.areq, m.areq_np = -depth, False
          hist = [-depth]
          for _ in range(int(8.0 / DT)):
            # speed 10 mph below the set speed; with a target: a lead far away that the distance control follows loosely
            o = step(m, v=v, vclu_mph=v / MPH, vset_mph=v / MPH + 10.0, target=target, d=150.0, rel=0.0)
            hist.append(o["aReqValue"])
            if hist[-1] >= 0.0:
              break
          t_zero = len(hist) * DT
          cap = max(ONLY_REL.rel_jerk, depth / TN.REL_TIME_FREE)  # the law asks to accelerate: the free release
          for x, y in zip(hist, hist[10:], strict=False):  # over 0.2 s: the output is rounded to 0.01 (a single frame moves 0 or 0.01 or 0.02)
            if x < 0.0:
              self.assertLessEqual((y - x) / (10 * DT), cap + 0.1 + 0.02 / (10 * DT) * 0.5)  # the cap is rounded to 0.1
          m0 = model(NO_REL)
          step(m0, v=v, vclu_mph=v / MPH, vset_mph=v / MPH + 10.0, target=target, d=150.0, rel=0.0)
          m0.areq, m0.areq_np = -depth, False
          t0 = None
          for i in range(int(8.0 / DT)):
            o = step(m0, v=v, vclu_mph=v / MPH, vset_mph=v / MPH + 10.0, target=target, d=150.0, rel=0.0)
            if o["aReqValue"] >= 0.0:
              t0 = (i + 1) * DT
              break
          # never later than the law's own release, or the design time (about 1 s) if the law's is faster
          self.assertLessEqual(t_zero, max((99.0 if t0 is None else t0) + 0.05, TN.REL_TIME_FREE + 0.15), (depth, v, target))

  def test_the_cap_values(self):
    p = ONLY_REL
    self.assertEqual(TN.release_rate(p, 0.0, -1.0, True), math.inf)
    self.assertEqual(TN.release_rate(p, 0.4, -1.0, True), math.inf)
    self.assertEqual(TN.release_rate(p, -0.5, 0.5, False), 0.5)  # lead gone: depth over 1 s, at least rel_jerk
    self.assertEqual(TN.release_rate(p, -3.0, 0.5, False), 3.0)  # a deep brake is released within 1 s too
    self.assertEqual(TN.release_rate(p, -3.0, -0.2, True), 3.0)  # the law asks for almost nothing: the free release
    self.assertEqual(TN.release_rate(p, -3.0, -0.6, True), 1.5)  # the law still brakes (target present): depth over rel_time
    self.assertEqual(TN.release_rate(p, -3.0, -0.6, False), 3.0)  # no target: free
    self.assertEqual(TN.release_rate(p, -0.6, -0.6, True), 0.5)
    self.assertEqual(TN.release_rate(p, -1.0, -0.6, True), 0.5)
    q = dataclasses.replace(p, rel_jerk=0.1)
    self.assertEqual(TN.release_rate(q, -0.01, 0.5, False), 0.1)  # never below 0.1: the release always ends

  def test_an_easing_brake_follows_the_law_slowly_and_ends_when_the_law_ends_it(self):
    # a lead at 25 m that eases its braking: raw rises from -1.5 to -0.5 (still braking). Rate with the lever <= max(rel_jerk, depth/2)
    m, m0 = model(ONLY_REL), model(NO_REL)
    kw0 = dict(v=15.0, vclu_mph=15.0 / MPH, vset_mph=15.0 / MPH + 5, target=True, d=21.0, rel=-1.0)
    step(m, **kw0), step(m0, **kw0)  # engage (the ramp starts from 0)
    m.areq = m0.areq = -1.5
    hist = [-1.5]
    for _ in range(150):
      kw = dict(v=15.0, vclu_mph=15.0 / MPH, vset_mph=15.0 / MPH + 5, target=True, d=21.0, rel=-1.0)
      o, o0 = step(m, **kw), step(m0, **kw)
      self.assertEqual(o["aReqRaw"], o0["aReqRaw"])
      self.assertLessEqual(o["aReqValue"], o0["aReqValue"] + 1e-9)
      hist.append(o["aReqValue"])
      if o["aReqRaw"] < TN.REL_EASE_RAW and len(hist) > 10 and hist[-11] < 0.0:
        self.assertLessEqual((hist[-1] - hist[-11]) / (10 * DT), max(ONLY_REL.rel_jerk, -hist[-11] / ONLY_REL.rel_time) + 0.2)

  def test_no_effect_inside_the_soft_stop(self):
    # item 4 releases the brake before a stop on its own; the cap must not hold it
    for params in (BEFORE, TUNED_PARAMS):
      res = sim.run_stop(params, ("", sim.scene_stop(15, 2.0), 15, 35.0, None), "keep")
      self.assertGreater(res["a_touch"], -0.7)
    a = sim.run_stop(BEFORE, ("", sim.scene_stop(15, 2.0), 15, 35.0, None), "keep")
    b = sim.run_stop(TUNED_PARAMS, ("", sim.scene_stop(15, 2.0), 15, 35.0, None), "keep")
    self.assertAlmostEqual(a["a_touch"], b["a_touch"], delta=0.05)
    self.assertAlmostEqual(a["gap_final"], b["gap_final"], delta=0.1)


if __name__ == "__main__":
  unittest.main()
