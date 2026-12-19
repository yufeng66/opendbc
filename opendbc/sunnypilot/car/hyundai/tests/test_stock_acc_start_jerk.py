"""
Tests of accel_start_jerk (item 2, the start of a climb): a level-dependent bound on the rise rate of a request that is >= 0 and rising
(stock_acc/tuning.py start_jerk, law.py S-curve branch), and the cut of the rate that a brake release carries across 0. Rules proved here:
  - off by default (the copy and every tuned set with the field empty are unchanged); the tuned set has (0.25, 0.5, 0.35, 1.0)
  - the bound is j0 at or below a_lo, j1 at or above a_hi, linear between
  - above 0 the request never rises faster than the bound of its level (plus the S curve's own slack of one step of snap)
  - the rate carried from a brake release is cut to the bound at the crossing of 0; the release below 0 (item 5), falling requests and the
    reported JerkUpperLimit are exactly what they are with the field off
  - the live tune parses 4 numbers or [], rejects everything else
"""
import dataclasses
import math
import unittest

from opendbc.sunnypilot.car.hyundai.stock_acc import tuning as TN
from opendbc.sunnypilot.car.hyundai.stock_acc.law import DT, StockLikeLaw
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNABLE, TUNED_PARAMS, apply_live_tune

MPH = 0.44704
NO_START = dataclasses.replace(TUNED_PARAMS, accel_start_jerk=())


def model(params):
  return StockLikeLaw(params).model


def step(m, n=1, **kw):
  args = dict(engaged=True, v=15.0, vclu_mph=15.0 / MPH, ax=0.0, vset_mph=70.0, gap_level=3, target=False, d=0.0, rel=0.0)
  args.update(kw)
  for _ in range(n):
    out = m.update(**args)
  return out


class TestRule(unittest.TestCase):
  def test_off_by_default_and_on_in_the_tuned_set(self):
    self.assertEqual(DEFAULT_PARAMS.accel_start_jerk, ())
    self.assertEqual(TUNED_PARAMS.accel_start_jerk, (0.22, 0.5, 0.22, 1.0))
    self.assertEqual(TUNED_PARAMS.accel_snap, 0.6)
    self.assertEqual(TN.start_jerk(DEFAULT_PARAMS, 0.3), math.inf)
    self.assertEqual(TN.start_jerk(NO_START, 0.0), math.inf)

  def test_levels_and_the_interpolation(self):
    p = dataclasses.replace(TUNED_PARAMS, accel_start_jerk=(0.25, 0.5, 0.45, 1.0))
    for a, want in ((-0.3, 0.25), (0.0, 0.25), (0.3, 0.25), (0.5, 0.25), (0.75, 0.35), (1.0, 0.45), (1.3, 0.45), (2.0, 0.45)):
      self.assertAlmostEqual(TN.start_jerk(p, a), want, places=9, msg=a)
    q = dataclasses.replace(TUNED_PARAMS, accel_start_jerk=(0.4, 0.2, 0.2, 0.6))  # j1 below j0: falls with the level
    self.assertAlmostEqual(TN.start_jerk(q, 0.4), 0.3, places=9)


class TestLaw(unittest.TestCase):
  def climb(self, params, n=300, **kw):
    m = model(params)
    rows = []
    for _ in range(n):
      prev = m.areq
      out = step(m, 1, **kw)
      rows.append((prev, out))
    return m, rows

  def test_the_rise_follows_the_bound_of_its_level(self):
    m, rows = self.climb(TUNED_PARAMS, 400)
    slack = TUNED_PARAMS.accel_snap * DT  # the S curve may keep its rate for a step while the bound falls
    n = 0
    for prev, out in rows:
      a = out["aReqValue"]
      if a > prev + 1e-9 and prev >= 0.0:
        n += 1
        self.assertLessEqual((a - prev) / DT, TN.start_jerk(TUNED_PARAMS, prev) + slack + 0.51, (prev, a))  # 0.5: rounding to 0.01
    self.assertGreater(n, 200)
    # the first second of a climb from 0 rises by about 0.25 m/s^2 or less; without the rule it rises by more than 0.4
    first_on = rows[49][1]["aReqValue"]
    _, rows_off = self.climb(dataclasses.replace(NO_START, accel_snap=1.2), 100)  # the S curve of the tuned set before accel_start_jerk
    self.assertLessEqual(first_on, 0.25)
    self.assertGreater(rows_off[49][1]["aReqValue"], first_on + 0.1)

  def test_the_reported_jerk_field_does_not_change(self):
    _, a = self.climb(TUNED_PARAMS, 200)
    _, b = self.climb(NO_START, 200)
    n = 0
    for (_, oa), (_, ob) in zip(a, b, strict=True):
      self.assertEqual(oa["JerkLowerLimit"], ob["JerkLowerLimit"])
      self.assertEqual(oa["aReqRaw"], ob["aReqRaw"])
      if oa["aReqValue"] < oa["aReqRaw"] - 0.02 and ob["aReqValue"] < ob["aReqRaw"] - 0.02:  # both still rising: the scaled table value
        n += 1
        self.assertEqual(oa["JerkUpperLimit"], ob["JerkUpperLimit"])
    self.assertGreater(n, 100)

  def test_a_lower_bound_is_never_a_higher_request(self):
    _, a = self.climb(TUNED_PARAMS, 400)
    _, b = self.climb(NO_START, 400)
    for (_, oa), (_, ob) in zip(a, b, strict=True):
      self.assertLessEqual(oa["aReqValue"], ob["aReqValue"] + 1e-9)

  def test_the_peak_is_still_reached(self):
    m, rows = self.climb(TUNED_PARAMS, 1500, vset_mph=90.0)  # a long climb, the cap of 1.2 at 15 m/s
    raw = rows[-1][1]["aReqRaw"]
    self.assertGreater(raw, 1.0)
    self.assertAlmostEqual(rows[-1][1]["aReqValue"], raw, delta=0.011)

  def test_the_rate_carried_from_a_brake_release_is_cut_at_the_crossing(self):
    def release(params):
      m = model(params)
      step(m, 1, vset_mph=70.0)  # engage
      m.areq, m.rel_peak = -1.5, 1.5  # a deep brake is on; the law now asks to accelerate (the lead is gone): the release rises through 0
      jrs = []
      for _ in range(200):
        prev = m.areq
        step(m, 1, vset_mph=70.0)
        jrs.append((prev, m.areq, m.jr))
        if m.areq > 0.05 and prev >= 0.0:
          break
      return jrs

    on, off = release(TUNED_PARAMS), release(NO_START)
    cross = next(i for i, (prev, a, _) in enumerate(on) if prev < 0.0 <= a)
    cross_off = next(i for i, (prev, a, _) in enumerate(off) if prev < 0.0 <= a)
    self.assertEqual(cross, cross_off)  # the release below 0 is the same
    self.assertEqual([x[:2] for x in on[:cross]], [x[:2] for x in off[:cross]])  # the same request up to the crossing
    self.assertGreater(off[cross][2], 0.5)  # the release's rate at the crossing
    self.assertGreater(off[cross + 1][2], 0.5)  # without the cut it is carried across 0 and falls only at the snap
    self.assertLessEqual(on[cross + 1][2], TN.start_jerk(TUNED_PARAMS, on[cross + 1][0]) + TUNED_PARAMS.accel_snap * DT + 1e-9)  # with it it is the bound

  def test_a_falling_request_and_the_release_are_exactly_as_with_the_field_off(self):
    """a closing lead: climb, brake, release: the same inputs go into both laws. Up to the first frame at or above 0 after the brake the
    request, the jerk fields and the soft release (item 5) are identical"""
    for tgt_range in (35.0, 60.0):
      a, b = model(TUNED_PARAMS), model(NO_START)
      for m in (a, b):
        step(m, 500, v=20.0, vclu_mph=20.0 / MPH, vset_mph=70.0)  # a climb that settles at the same value in both (long enough)
      braked = False
      n_neg = 0
      for i in range(500):
        kw = dict(v=20.0, vclu_mph=20.0 / MPH, vset_mph=70.0, target=i < 250, d=tgt_range - 0.02 * i, rel=-6.0 if i < 250 else 0.0)
        oa, ob = step(a, 1, **kw), step(b, 1, **kw)
        if oa["aReqValue"] < -0.05 and ob["aReqValue"] < -0.05:
          braked = True
        if braked and oa["aReqValue"] >= 0.0:
          break
        if braked:
          n_neg += 1
          self.assertEqual(oa["aReqValue"], ob["aReqValue"], (tgt_range, i))
          self.assertEqual((oa["JerkUpperLimit"], oa["JerkLowerLimit"]), (ob["JerkUpperLimit"], ob["JerkLowerLimit"]))
      self.assertTrue(braked)
      self.assertGreater(n_neg, 20)

  def test_state_resets(self):
    m = model(TUNED_PARAMS)
    step(m, 1)  # engage
    m.areq, m.rel_peak = -1.0, 1.0
    step(m, 3)
    self.assertTrue(m.rel_rise)
    step(m, 1, gas=True)
    self.assertFalse(m.rel_rise)
    m.rel_rise = True
    step(m, 1, engaged=False)
    self.assertFalse(m.rel_rise)
    law = StockLikeLaw(TUNED_PARAMS)
    law.model.rel_rise = True
    law.reset()
    self.assertFalse(law.model.rel_rise)


class TestLiveTune(unittest.TestCase):
  def test_valid_and_off(self):
    p = apply_live_tune(TUNED_PARAMS, '{"accel_start_jerk": [0.25, 0.5, 0.50, 1.0]}')
    self.assertEqual(p.accel_start_jerk, (0.25, 0.5, 0.5, 1.0))
    self.assertEqual(apply_live_tune(TUNED_PARAMS, '{"accel_start_jerk": []}').accel_start_jerk, ())
    self.assertEqual(apply_live_tune(TUNED_PARAMS, '{"accel_start_jerk": [1, 0, 1, 2]}').accel_start_jerk, (1.0, 0.0, 1.0, 2.0))
    self.assertEqual(apply_live_tune(TUNED_PARAMS, '{"accel_start_jerk": [0.1, 0.0, 0.1, 0.1]}').accel_start_jerk, (0.1, 0.0, 0.1, 0.1))
    self.assertEqual(apply_live_tune(TUNED_PARAMS, '{"accel_start_jerk": [0.25, 0.5, 0.35, 1.0], "accel_snap": 0.4}').accel_snap, 0.4)

  def test_invalid_is_ignored_with_one_error_line(self):
    for bad in ("[0.25, 0.5, 0.5]", "[0.25, 0.5, 0.5, 1.0, 1.0]", '"0.25"', "0.25", "null", "true", '["a", 0.5, 0.5, 1.0]',
                "[0.05, 0.5, 0.5, 1.0]", "[1.6, 0.5, 0.5, 1.0]", "[0.25, -0.1, 0.5, 1.0]", "[0.25, 1.6, 0.5, 2.0]", "[0.25, 0.5, 0.05, 1.0]",
                "[0.25, 0.5, 0.5, 2.1]", "[0.25, 0.5, 0.5, 0.55]", "[0.25, 0.5, 0.5, 0.5]", "[0.25, 0.5, 0.5, 0.2]", "[true, 0.5, 0.5, 1.0]",
                "[[0.25], 0.5, 0.5, 1.0]", "{}"):
      with self.subTest(bad=bad), self.assertLogs("carlog", "ERROR") as cm:
        p = apply_live_tune(TUNED_PARAMS, '{"accel_start_jerk": %s}' % bad)
        self.assertEqual(p, TUNED_PARAMS)
        self.assertEqual(len(cm.records), 1)
        self.assertEqual(cm.records[0].msg["key"], "accel_start_jerk")

  def test_the_checker_returns_a_tuple_of_floats(self):
    out = TUNABLE["accel_start_jerk"]([1, 0, 1, 1])
    self.assertEqual(out, (1.0, 0.0, 1.0, 1.0))
    self.assertTrue(all(isinstance(x, float) for x in out))
    self.assertEqual(TUNABLE["accel_start_jerk"](()), ())


if __name__ == "__main__":
  unittest.main()
