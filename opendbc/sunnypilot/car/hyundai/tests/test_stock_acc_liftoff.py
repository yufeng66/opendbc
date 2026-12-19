"""
Tests of the lift-off (accel_liftoff_s, accel_liftoff_need): while the request is above 0 and the law's own request is below
-accel_liftoff_need, the request falls to 0 within accel_liftoff_s seconds (rate = level / s, set where it starts); below 0 the tables' rate
holds. Why: the raised accel_cap makes the request fall from a higher level at the table's 1.0 m/s^3 (raw between -1.5 and 0), so a brake after
a strong climb came later (review of aa595bd29). Rules proved here:
  - off in the copy; on in the tuned set (0.25 s, 0.5 m/s^2); 0 in either key = off, and then the request is exactly the one without it
  - it fires only on a real need (law's own request below -need, request above 0, falling, no gas); not on small overshoots near the set speed,
    not on item 3's anticipation (which stays gentle), not below 0
  - the fall from the level reaches 0 in about accel_liftoff_s; below 0 the rate is the table's; the reported JerkLowerLimit is the rate
  - the closed loop: braking from the top of a climb (16 m/s, stopped car 70 m ahead) is no worse than before the raised cap
  - the live tune parses numbers, rejects everything else
"""
import dataclasses
import unittest

from opendbc.sunnypilot.car.hyundai.stock_acc.law import DT, LIFT_JL_REPORT_MAX, StockLikeLaw
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNABLE, TUNED_PARAMS, apply_live_tune
from opendbc.sunnypilot.car.hyundai.tests import stock_acc_sim as sim

MPH = 0.44704
NO_LIFT = dataclasses.replace(TUNED_PARAMS, accel_liftoff_s=0.0, accel_liftoff_need=0.0)
# the tuned set before aa595bd29: the S curve of 1.2, no start rule, the old cap, no launch exemption, no lift-off
BASE = dataclasses.replace(TUNED_PARAMS, accel_snap=1.2, accel_start_jerk=(), accel_cap=(1.6, 1.5, 1.2, 1.0), accel_launch_v=0.0,
                           accel_launch_snap=0.0, accel_liftoff_s=0.0, accel_liftoff_need=0.0)


def model(params):
  return StockLikeLaw(params).model


def step(m, n=1, **kw):
  args = dict(engaged=True, v=15.0, vclu_mph=15.0 / MPH, ax=0.0, vset_mph=70.0, gap_level=3, target=False, d=0.0, rel=0.0)
  args.update(kw)
  for _ in range(n):
    out = m.update(**args)
  return out


def top_of_climb(params):
  m = model(params)
  step(m, 400)  # the climb settles at the cap (1.5 at 15 m/s)
  return m


def fall(params, vset, n=80, **kw):
  """the set speed drops: the speed law asks for a braking (raw = -0.56 at 30 mph, -0.7 below) while the request is at the cap"""
  m = top_of_climb(params)
  rows = []
  for _ in range(n):
    prev = m.areq
    out = step(m, 1, vset_mph=vset, **kw)
    rows.append((prev, m.areq, out))
  return m, rows


class TestParams(unittest.TestCase):
  def test_defaults(self):
    self.assertEqual((DEFAULT_PARAMS.accel_liftoff_s, DEFAULT_PARAMS.accel_liftoff_need), (0.0, 0.0))
    self.assertEqual((TUNED_PARAMS.accel_liftoff_s, TUNED_PARAMS.accel_liftoff_need), (0.25, 0.5))


class TestLaw(unittest.TestCase):
  def test_it_falls_to_zero_in_about_the_set_time_and_then_at_the_table_rate(self):
    a0 = top_of_climb(TUNED_PARAMS).areq
    self.assertAlmostEqual(a0, 1.5, delta=0.02)
    _, on = fall(TUNED_PARAMS, 28.0)
    _, off = fall(NO_LIFT, 28.0)
    t_on = next(i for i, (_, a, _) in enumerate(on) if a <= 0.0) * DT
    t_off = next(i for i, (_, a, _) in enumerate(off) if a <= 0.0) * DT
    self.assertAlmostEqual(t_on, 0.25, delta=0.04)  # the level / 0.25 s
    self.assertGreater(t_off, 1.2)  # the table's 1.0 m/s^3 from 1.5
    for (p, a, out), (_, _, o_off) in zip(on[:10], off[:10], strict=True):
      self.assertAlmostEqual(p - a, 6.0 * DT, delta=0.005)  # 1.5 / 0.25: the request itself falls at the lift-off rate
      self.assertEqual(out["JerkLowerLimit"], LIFT_JL_REPORT_MAX)  # the reported field is clamped to a value already sent on this car
      self.assertEqual(o_off["JerkLowerLimit"], 1.0)
    # below 0 the table's rate holds (raw -0.7: 1.0): the request there is the one without the lift-off, from its own crossing
    k = next(i for i, (_, a, _) in enumerate(on) if a < 0.0)
    for p, a, out in on[k + 1:k + 25]:
      self.assertEqual(out["JerkLowerLimit"], 1.0)
      self.assertAlmostEqual(p - a, 1.0 * DT, places=6)

  def test_the_reported_field_never_exceeds_the_clamp_but_the_fall_is_the_rate(self):
    """whatever the level and the time: during a lift-off JerkLowerLimit <= 5.0 (the highest value sent on this car in operation), and the
    request falls at the lift-off rate (level / s, up to jerk_max) as before"""
    self.assertEqual(LIFT_JL_REPORT_MAX, 5.0)
    for s in (0.15, 0.25, 0.5, 1.0):
      p = dataclasses.replace(TUNED_PARAMS, accel_liftoff_s=s)
      m, rows = fall(p, 28.0, n=60)
      level = rows[0][0]
      rate = min(round(level / s, 1), p.jerk_max)
      n = 0
      for prev, a, out in rows:
        if m.lift is False and prev <= 0.0:
          break
        if prev > rate * DT + 1e-9 and a > 0.0 and out["JerkLowerLimit"] > 1.0:
          n += 1
          self.assertLessEqual(out["JerkLowerLimit"], LIFT_JL_REPORT_MAX, s)
          self.assertAlmostEqual(prev - a, max(rate, 1.0) * DT, delta=0.0051, msg=s)  # the unrounded fall step is the lift-off rate
      self.assertGreater(n, 3, s)
    # a rate below the clamp is reported as it is
    p = dataclasses.replace(TUNED_PARAMS, accel_liftoff_s=0.6)  # 1.5 / 0.6 = 2.5
    _, rows = fall(p, 28.0, n=5)
    self.assertEqual(rows[0][2]["JerkLowerLimit"], 2.5)

  def test_it_does_not_overshoot_below_zero(self):
    _, on = fall(TUNED_PARAMS, 28.0)
    k = next(i for i, (_, a, _) in enumerate(on) if a <= 0.0)
    # the step that crosses 0 may go below it by at most one step of the table's rate
    self.assertGreaterEqual(on[k][1], -1.0 * DT - 1e-9)

  def test_a_small_overshoot_does_not_fire(self):
    # 31 mph set at 33 mph: raw -0.2 to -0.3, above -need
    m, rows = fall(TUNED_PARAMS, 32.0)
    self.assertGreater(rows[0][2]["aReqRaw"], -0.5)
    self.assertFalse(any(out["JerkLowerLimit"] != 1.0 for _, _, out in rows))
    _, off = fall(NO_LIFT, 32.0)
    self.assertEqual([r[1] for r in rows], [r[1] for r in off])

  def test_the_threshold_is_on_the_laws_own_request(self):
    for need, fires in ((0.5, True), (0.6, True), (0.8, False)):
      p = dataclasses.replace(TUNED_PARAMS, accel_liftoff_need=need)
      _, rows = fall(p, 28.0, n=10)  # raw -0.7
      self.assertEqual(rows[0][2]["JerkLowerLimit"] > 1.0, fires, need)

  def test_not_below_zero_and_not_while_rising_or_on_gas(self):
    m = model(TUNED_PARAMS)
    step(m, 1)
    m.areq = -0.3  # braking already
    out = step(m, 1, vset_mph=20.0)
    self.assertEqual(out["JerkLowerLimit"], 1.0)
    # gas
    m = top_of_climb(TUNED_PARAMS)
    out = step(m, 1, vset_mph=28.0, gas=True)
    self.assertEqual(m.areq, 0.0)
    self.assertFalse(m.lift)
    # a request that rises is not a lift-off
    m = model(TUNED_PARAMS)
    out = step(m, 50, vset_mph=70.0)
    self.assertFalse(m.lift)
    self.assertLess(out["JerkLowerLimit"], 4.0)

  def test_keys_off_is_exactly_the_old_request(self):
    for kw in (dict(accel_liftoff_s=0.0), dict(accel_liftoff_need=0.0)):
      p = dataclasses.replace(TUNED_PARAMS, **kw)
      _, a = fall(p, 28.0)
      _, b = fall(NO_LIFT, 28.0)
      self.assertEqual([(r[1], r[2]["JerkLowerLimit"]) for r in a], [(r[1], r[2]["JerkLowerLimit"]) for r in b])

  def test_the_anticipation_stays_gentle(self):
    """a lead far away that closes slowly: item 3 asks a gentle braking (its request is above -need): its own rate (ant_jerk 0.5), and the
    lift-off does not act: the same request and fields as without it"""
    a, b = top_of_climb(TUNED_PARAMS), top_of_climb(NO_LIFT)
    gentle = 0
    for i in range(250):
      kw = dict(vset_mph=70.0, target=True, d=75.0 - 0.1 * i, rel=-3.0)
      oa, ob = step(a, 1, **kw), step(b, 1, **kw)
      self.assertFalse(a.lift, i)
      self.assertEqual((a.areq, oa["JerkLowerLimit"]), (b.areq, ob["JerkLowerLimit"]), i)
      gentle += a.ant_active and oa["JerkLowerLimit"] == 0.5
    self.assertGreater(gentle, 50)  # the anticipation was in force with its gentle rate

  def test_a_reset_clears_the_state(self):
    law = StockLikeLaw(TUNED_PARAMS)
    m = law.model
    step(m, 400)
    step(m, 3, vset_mph=28.0)
    self.assertTrue(m.lift)
    law.reset()
    self.assertFalse(m.lift)
    step(m, 1, engaged=False)
    self.assertFalse(m.lift)


class TestClosedLoop(unittest.TestCase):
  def scene(self, params, vx=16.0, d0=70.0, vl=0.0, set_mph=75):
    """the car climbs from 5 m/s with no lead; at the speed vx a lead (speed vl) appears d0 ahead; returns the minimum gap until the stop"""
    rec0 = sim.run(params, None, 40.0, 5.0, set_mph=set_mph)
    k = sim.first_idx(rec0["v"] >= vx)
    t_on, xe = k * sim.DT, float(rec0["x"][k])
    rec = sim.run(params, lambda t: (xe + d0 + vl * (t - t_on), vl), 40.0, 5.0, set_mph=set_mph, present=lambda t, d: t >= t_on, d_take=400.0)
    k0 = sim.first_idx(rec["v"] <= 0.0)
    end = k0 if k0 >= 0 else len(rec["gap"]) - 1
    i0 = sim.first_idx(rec["areq"][k:] <= 0.0)
    return float(min(rec["gap"][k:end + 1])), i0 * sim.DT

  def test_braking_from_the_top_of_a_climb_is_no_worse_than_before_the_raised_cap(self):
    """16 m/s at the cap, a stopped car 70 m ahead. Measured: before aa595bd29 3.83 m, at aa595bd29 (cap raised, no lift-off) 1.10 m"""
    g_base, t_base = self.scene(BASE)
    g_off, t_off = self.scene(NO_LIFT)
    g_on, t_on = self.scene(TUNED_PARAMS)
    self.assertLess(g_off, g_base - 0.5, (g_base, g_off))  # without the lift-off: worse than before (fails on aa595bd29)
    self.assertGreaterEqual(g_on, g_base - 0.5, (g_base, g_on))
    self.assertLessEqual(t_on, t_base + 0.02, (t_base, t_on))  # the request is at 0 no later than before the raised cap
    self.assertGreater(t_off, t_base)

  def test_the_request_crosses_zero_no_later_than_before_the_raised_cap(self):
    for vx, d0, vl in ((12.0, 50.0, 3.0), (16.0, 50.0, 3.0), (16.0, 25.0, 10.0), (20.0, 100.0, 0.0), (24.0, 70.0, 0.0)):
      _, t_base = self.scene(BASE, vx, d0, vl)
      _, t_on = self.scene(TUNED_PARAMS, vx, d0, vl)
      self.assertLessEqual(t_on, t_base + 0.04, (vx, d0, vl, t_base, t_on))


class TestLiveTune(unittest.TestCase):
  def test_valid(self):
    p = apply_live_tune(TUNED_PARAMS, '{"accel_liftoff_s": 0.4, "accel_liftoff_need": 0.8}')
    self.assertEqual((p.accel_liftoff_s, p.accel_liftoff_need), (0.4, 0.8))
    p = apply_live_tune(TUNED_PARAMS, '{"accel_liftoff_s": 0, "accel_liftoff_need": 0}')
    self.assertEqual((p.accel_liftoff_s, p.accel_liftoff_need), (0.0, 0.0))
    for good in (0.15, 0.25, 1.5, 0.0):
      self.assertEqual(TUNABLE["accel_liftoff_s"](good), good)
    for good in (0.05, 0.5, 1.5, 0.0):
      self.assertEqual(TUNABLE["accel_liftoff_need"](good), good)

  def test_invalid_is_ignored_with_one_error_line(self):
    for key, bad in (("accel_liftoff_s", "0.1"), ("accel_liftoff_s", "1.6"), ("accel_liftoff_s", "-0.3"), ("accel_liftoff_s", '"0.25"'),
                     ("accel_liftoff_s", "true"), ("accel_liftoff_s", "null"), ("accel_liftoff_s", "[0.25]"),
                     ("accel_liftoff_need", "0.01"), ("accel_liftoff_need", "1.6"), ("accel_liftoff_need", "-0.5"), ("accel_liftoff_need", '"0.5"'),
                     ("accel_liftoff_need", "false"), ("accel_liftoff_need", "[]")):
      with self.subTest(key=key, bad=bad), self.assertLogs("carlog", "ERROR") as cm:
        p = apply_live_tune(TUNED_PARAMS, '{"%s": %s}' % (key, bad))
        self.assertEqual(p, TUNED_PARAMS)
        self.assertEqual(len(cm.records), 1)
        self.assertEqual(cm.records[0].msg["key"], key)


if __name__ == "__main__":
  unittest.main()
