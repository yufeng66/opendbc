"""
Tests of the lift-off (accel_liftoff_s, accel_liftoff_need, accel_liftoff_n): while the request is above 0 and the law's own demand (its request,
the net bound, the mode's bound; not item 3's anticipation) is below -accel_liftoff_need for accel_liftoff_n frames, the request falls to 0
within accel_liftoff_s seconds (rate = level / s, set where it starts); below 0 the tables' rate holds. Why: the raised accel_cap makes the
request fall from a higher level at the table's 1.0 m/s^3 (raw between -1.5 and 0), so a brake after a strong climb came later (review of
aa595bd29). Rules proved here:
  - off in the copy; on in the tuned set (0.25 s, 0.5 m/s^2, 3 frames); 0 in either key = off, and then the request is exactly the one without it
  - it fires only on a real need (request above 0, falling, no gas); not on small overshoots near the set speed, not on a dip shorter than
    the confirmation frames, not on item 3's anticipation alone (a mutation using the final request instead of the law's fails), and the
    planner's or the mode's bound beats the anticipation's gentle fall; a running lift-off holds to -(need - 0.1) (no flip-flop); gas ends it
  - the fall from the level reaches 0 in about accel_liftoff_s, but never faster than jerk_lower_max (4.0 m/s^3 since 12-19, the user's margin below
    the car's own 4.3): from 1.5 m/s^2 it takes 0.375 s, not 0.25 s; below 0 the rate is the table's; the reported JerkLowerLimit is the rate, at most
    4.0. jerk_lower_max = 0 is the old behaviour (a fall of level / s up to 12.7 m/s^3, the report cut at 5.0)
  - the closed loop: braking from the top of a climb (16 m/s, stopped car 70 m ahead) is no worse than before the raised cap
  - the live tune parses numbers, rejects everything else
"""
import dataclasses
import math
import unittest

from opendbc.sunnypilot.car.hyundai.stock_acc.law import DT, LIFT_JL_REPORT_MAX, StockLikeLaw
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNABLE, TUNED_PARAMS, apply_live_tune
from opendbc.sunnypilot.car.hyundai.tests import stock_acc_sim as sim

MPH = 0.44704
CAP = TUNED_PARAMS.jerk_lower_max  # 4.0
OLD_CAP = dataclasses.replace(TUNED_PARAMS, jerk_lower_max=0.0)  # before 12-19: the fall is level / accel_liftoff_s, the report at most 5.0
N1 = dataclasses.replace(TUNED_PARAMS, accel_liftoff_n=1)  # no confirmation time: the first frame of the need starts the lift-off
NO_LIFT = dataclasses.replace(TUNED_PARAMS, accel_liftoff_s=0.0, accel_liftoff_need=0.0)
# the tuned set before aa595bd29: the S curve of 1.2, no start rule, the old cap, no launch exemption, no lift-off
BASE = dataclasses.replace(TUNED_PARAMS, accel_snap=1.2, accel_start_jerk=(), accel_cap=(1.6, 1.5, 1.2, 1.0), accel_launch_v=0.0,
                           accel_launch_snap=0.0, accel_liftoff_s=0.0, accel_liftoff_need=0.0, accel_liftoff_n=1)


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
    self.assertEqual((TUNED_PARAMS.accel_liftoff_s, TUNED_PARAMS.accel_liftoff_need, TUNED_PARAMS.accel_liftoff_n), (0.25, 0.5, 3))


class TestLaw(unittest.TestCase):
  def test_it_falls_to_zero_in_about_the_set_time_and_then_at_the_table_rate(self):
    a0 = top_of_climb(N1).areq
    self.assertAlmostEqual(a0, 1.5, delta=0.02)
    _, on = fall(N1, 28.0)
    _, off = fall(NO_LIFT, 28.0)
    t_on = next(i for i, (_, a, _) in enumerate(on) if a <= 0.0) * DT
    t_off = next(i for i, (_, a, _) in enumerate(off) if a <= 0.0) * DT
    self.assertAlmostEqual(t_on, 1.5 / CAP, delta=0.04)  # the level / 4.0 (the rate that 0.25 s would need from 1.5 is 6.0: capped)
    self.assertGreater(t_off, 1.2)  # the table's 1.0 m/s^3 from 1.5
    for (p, a, out), (_, _, o_off) in zip(on[:10], off[:10], strict=True):
      self.assertAlmostEqual(p - a, CAP * DT, delta=0.005)  # the request itself falls at the capped lift-off rate
      self.assertEqual(out["JerkLowerLimit"], CAP)  # the reported field is the fall, at most the cap
      self.assertEqual(o_off["JerkLowerLimit"], 1.0)
    # below 0 the table's rate holds (raw -0.7: 1.0): the request there is the one without the lift-off, from its own crossing
    k = next(i for i, (_, a, _) in enumerate(on) if a < 0.0)
    for p, a, out in on[k + 1:k + 25]:
      self.assertEqual(out["JerkLowerLimit"], 1.0)
      self.assertAlmostEqual(p - a, 1.0 * DT, places=6)

  def test_the_reported_field_never_exceeds_the_cap_and_the_fall_is_the_rate(self):
    """whatever the level and the time: during a lift-off JerkLowerLimit <= jerk_lower_max (4.0), and the request falls at the lift-off rate
    (level / s, up to jerk_max and the cap): the report is the fall"""
    self.assertEqual(LIFT_JL_REPORT_MAX, 5.0)
    for s in (0.15, 0.25, 0.5, 1.0):
      p = dataclasses.replace(N1, accel_liftoff_s=s)
      m, rows = fall(p, 28.0, n=60)
      level = rows[0][0]
      rate = min(round(level / s, 1), p.jerk_max, CAP)
      n = 0
      for prev, a, out in rows:
        if m.lift is False and prev <= 0.0:
          break
        if prev > rate * DT + 1e-9 and a > 0.0 and out["JerkLowerLimit"] > 1.0:
          n += 1
          self.assertLessEqual(out["JerkLowerLimit"], CAP, s)
          self.assertAlmostEqual(prev - a, max(rate, 1.0) * DT, delta=0.0051, msg=s)  # the unrounded fall step is the lift-off rate
      self.assertGreater(n, 3, s)
    # a rate below the cap is reported as it is
    p = dataclasses.replace(N1, accel_liftoff_s=0.6)  # 1.5 / 0.6 = 2.5
    _, rows = fall(p, 28.0, n=5)
    self.assertEqual(rows[0][2]["JerkLowerLimit"], 2.5)

  def test_without_the_cap_it_is_the_old_behaviour(self):
    """jerk_lower_max = 0: the fall is level / 0.25 s = 6.0 m/s^3 from 1.5 and the report is cut at 5.0, as deployed on 12-19"""
    p = dataclasses.replace(OLD_CAP, accel_liftoff_n=1)
    _, rows = fall(p, 28.0, n=10)
    for prev, a, out in rows[:5]:
      self.assertAlmostEqual(prev - a, 6.0 * DT, delta=0.005)
      self.assertEqual(out["JerkLowerLimit"], LIFT_JL_REPORT_MAX)

  def test_it_does_not_overshoot_below_zero(self):
    _, on = fall(N1, 28.0)
    k = next(i for i, (_, a, _) in enumerate(on) if a <= 0.0)
    # the step that crosses 0 may go below it by at most one step of the table's rate
    self.assertGreaterEqual(on[k][1], -1.0 * DT - 1e-9)

  def test_a_small_overshoot_does_not_fire(self):
    # 31 mph set at 33 mph: raw -0.2 to -0.3, above -need
    m, rows = fall(N1, 32.0)
    self.assertGreater(rows[0][2]["aReqRaw"], -0.5)
    self.assertFalse(any(out["JerkLowerLimit"] != 1.0 for _, _, out in rows))
    _, off = fall(NO_LIFT, 32.0)
    self.assertEqual([r[1] for r in rows], [r[1] for r in off])

  def test_the_threshold_is_on_the_laws_own_request(self):
    for need, fires in ((0.5, True), (0.6, True), (0.8, False)):
      p = dataclasses.replace(N1, accel_liftoff_need=need)
      _, rows = fall(p, 28.0, n=10)  # raw -0.7
      self.assertEqual(rows[0][2]["JerkLowerLimit"] > 1.0, fires, need)

  def test_not_below_zero_and_not_while_rising_or_on_gas(self):
    m = model(N1)
    step(m, 1)
    m.areq = -0.3  # braking already
    out = step(m, 1, vset_mph=20.0)
    self.assertEqual(out["JerkLowerLimit"], 1.0)
    # gas
    m = top_of_climb(N1)
    out = step(m, 1, vset_mph=28.0, gas=True)
    self.assertEqual(m.areq, 0.0)
    self.assertFalse(m.lift)
    # a request that rises is not a lift-off
    m = model(N1)
    out = step(m, 50, vset_mph=70.0)
    self.assertFalse(m.lift)
    self.assertLess(out["JerkLowerLimit"], 4.0)

  def test_keys_off_is_exactly_the_old_request(self):
    for kw in (dict(accel_liftoff_s=0.0), dict(accel_liftoff_need=0.0)):
      p = dataclasses.replace(N1, **kw)
      _, a = fall(p, 28.0)
      _, b = fall(NO_LIFT, 28.0)
      self.assertEqual([(r[1], r[2]["JerkLowerLimit"]) for r in a], [(r[1], r[2]["JerkLowerLimit"]) for r in b])

  def test_the_anticipation_stays_gentle(self):
    """a lead far away that closes slowly: item 3 asks a gentle braking (its request is above -need): its own rate (ant_jerk 0.5), and the
    lift-off does not act: the same request and fields as without it"""
    a, b = top_of_climb(N1), top_of_climb(NO_LIFT)
    gentle = 0
    for i in range(250):
      kw = dict(vset_mph=70.0, target=True, d=75.0 - 0.1 * i, rel=-3.0)
      oa, ob = step(a, 1, **kw), step(b, 1, **kw)
      self.assertFalse(a.lift, i)
      self.assertEqual((a.areq, oa["JerkLowerLimit"]), (b.areq, ob["JerkLowerLimit"]), i)
      gentle += a.ant_active and oa["JerkLowerLimit"] == 0.5
    self.assertGreater(gentle, 50)  # the anticipation was in force with its gentle rate

  def test_a_reset_clears_the_state(self):
    law = StockLikeLaw(N1)
    m = law.model
    step(m, 400)
    step(m, 3, vset_mph=28.0)
    self.assertTrue(m.lift)
    law.reset()
    self.assertFalse(m.lift)
    step(m, 1, engaged=False)
    self.assertFalse(m.lift)


class TestConfirmation(unittest.TestCase):
  """accel_liftoff_n: the need must hold for n law frames before the lift-off starts; a running lift-off holds to -(need - 0.1)"""

  def run_dip(self, params, frames, depth=-1.0):
    """a net bound of `depth` for `frames` law frames at the top of a climb, then it is gone; returns the m.areq after the dip and rows"""
    m = top_of_climb(params)
    rows = []
    for i in range(frames + 60):
      out = step(m, 1, net_max=depth if i < frames else math.inf)
      rows.append((m.areq, m.lift, out["JerkLowerLimit"]))
    return m, rows

  def test_a_short_dip_does_not_start_it(self):
    p = dataclasses.replace(TUNED_PARAMS, accel_liftoff_n=4)
    for frames in (1, 2, 3):
      _, rows = self.run_dip(p, frames)
      self.assertFalse(any(r[1] for r in rows), frames)
      _, off = self.run_dip(NO_LIFT, frames)
      self.assertEqual([r[0] for r in rows], [r[0] for r in off], frames)  # the request is exactly the one without the lift-off
      self.assertEqual([r[2] for r in rows], [r[2] for r in off], frames)  # and so are the reported fields (the table's)

  def test_a_dip_of_n_frames_starts_it_at_the_nth(self):
    for n in (1, 3, 5):
      p = dataclasses.replace(TUNED_PARAMS, accel_liftoff_n=n)
      _, rows = self.run_dip(p, 40)
      first = next(i for i, r in enumerate(rows) if r[1])
      self.assertEqual(first, n - 1, n)
      t0 = next(i for i, r in enumerate(rows) if r[0] <= 0.0)
      self.assertAlmostEqual(t0 * DT, (n - 1) * DT + 1.5 / CAP, delta=0.08, msg=n)  # the confirmation costs (n - 1) frames

  def test_the_count_restarts_when_the_need_goes(self):
    p = dataclasses.replace(TUNED_PARAMS, accel_liftoff_n=3)
    m = top_of_climb(p)
    for _ in range(5):  # 2 frames of need, 1 without: never 3 in a row
      step(m, 1, net_max=-1.0)
      step(m, 1, net_max=-1.0)
      step(m, 1)
      self.assertFalse(m.lift)

  def test_hysteresis(self):
    """it starts at -0.5 and holds down to -0.4: a demand hovering at the threshold does not switch the fall rate"""
    m = top_of_climb(N1)
    for _ in range(10):  # never starts while the demand stays above -0.5
      step(m, 1, net_max=-0.46)
      self.assertFalse(m.lift)
    m = top_of_climb(N1)
    rows = []
    for i in range(30):  # starts at -0.52, then hovers between -0.46 and -0.52: one lift-off, no flip
      out = step(m, 1, net_max=-0.52 if i in (0, 1, 4, 5, 8, 9) else -0.46)
      rows.append((m.areq, m.lift, out["JerkLowerLimit"]))
    running = [r for r in rows if r[0] > 0.0]
    self.assertTrue(all(r[1] for r in running))
    self.assertEqual(len({r[2] for r in running}), 1)  # one rate all the way down
    m = top_of_climb(N1)
    step(m, 1, net_max=-0.52)
    self.assertTrue(m.lift)
    step(m, 2, net_max=-0.35)  # above -0.4: it ends, and the fall is the table's again
    self.assertFalse(m.lift)
    self.assertEqual(step(m, 1, net_max=-0.35)["JerkLowerLimit"], 1.0)


class TestAnticipation(unittest.TestCase):
  ANT = dict(vset_mph=70.0, target=True, d=50.0, rel=-5.0)  # the anticipation asks about -0.6, the law's own request is -0.38

  def test_a_demand_of_the_anticipation_alone_does_not_start_it(self):
    """the demand counts the law's own request (raw_law), not the final one: a mutation that used the final request would fire here"""
    p = dataclasses.replace(N1, ant_k=1.5, ant_floor=-1.5)
    m = top_of_climb(p)
    low = 0
    for _ in range(40):
      out = step(m, 1, **self.ANT)
      low += out["aReqRaw"] < -0.5 and m.ant_active
      self.assertFalse(m.lift)
      self.assertGreater(m.lift_need, -0.5)
      self.assertLessEqual(out["JerkLowerLimit"], 1.0)
    self.assertGreater(low, 10)  # the final request WAS below -0.5 with the anticipation active

  def test_the_planner_bound_beats_the_anticipations_gentle_fall(self):
    """anticipation active, then a planner bound of -0.8: the lift-off overrides ant_jerk (0.5): the field goes up and the request reaches 0"""
    p = dataclasses.replace(N1, ant_k=1.5, ant_floor=-1.5)
    m = top_of_climb(p)
    for _ in range(40):
      step(m, 1, **self.ANT)
    self.assertTrue(m.ant_active)
    a0 = m.areq
    self.assertGreater(a0, 0.5)
    rows = []
    for _ in range(40):
      out = step(m, 1, net_max=-0.8, **self.ANT)
      rows.append((m.areq, m.lift, out["JerkLowerLimit"]))
    self.assertTrue(rows[0][1])
    self.assertGreater(rows[0][2], 1.0)
    k = next(i for i, r in enumerate(rows) if r[0] <= 0.0)
    self.assertLessEqual(k * DT, a0 / min(a0 / 0.25, CAP) + 0.06)  # the lift-off time (0.25 s, longer where the cap acts) from where it started
    # the same without the planner bound: the gentle fall (the lift-off does not start)
    m = top_of_climb(p)
    for _ in range(40):
      step(m, 1, **self.ANT)
    for _ in range(10):
      out = step(m, 1, **self.ANT)
      self.assertFalse(m.lift)


class TestGas(unittest.TestCase):
  def test_gas_stops_it_and_never_starts_it(self):
    m = top_of_climb(TUNED_PARAMS)
    step(m, 1, vset_mph=28.0, net_max=-0.8, gas=True)  # at the top of a climb with a strong need, on the first frame: gas
    self.assertFalse(m.lift)
    self.assertEqual(m.areq, 0.0)
    self.assertEqual(step(m, 1, vset_mph=28.0, net_max=-0.8, gas=True)["JerkLowerLimit"], 1.0)  # the reported field is the table's
    m = top_of_climb(TUNED_PARAMS)
    step(m, 4, vset_mph=28.0, net_max=-0.8)
    self.assertTrue(m.lift)  # a running lift-off ...
    out = step(m, 1, vset_mph=28.0, net_max=-0.8, gas=True)
    self.assertFalse(m.lift)  # ... ends at once on gas
    self.assertEqual(out["JerkLowerLimit"], 1.0)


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
      self.assertLessEqual(t_on, t_base + 0.08, (vx, d0, vl, t_base, t_on))  # the 4.0 m/s^3 cap costs up to 0.06 s here (12-19: +0.04 without it)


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

  def test_the_confirmation_frames(self):
    p = apply_live_tune(TUNED_PARAMS, '{"accel_liftoff_n": 5}')
    self.assertEqual(p.accel_liftoff_n, 5)
    for good in (1, 3, 10):
      self.assertEqual(TUNABLE["accel_liftoff_n"](good), good)
    for bad in ("0", "11", "-1", "3.5", "true", '"3"', "null", "[3]"):
      with self.subTest(bad=bad), self.assertLogs("carlog", "ERROR") as cm:
        self.assertEqual(apply_live_tune(TUNED_PARAMS, '{"accel_liftoff_n": %s}' % bad), TUNED_PARAMS)
        self.assertEqual(len(cm.records), 1)
        self.assertEqual(cm.records[0].msg["key"], "accel_liftoff_n")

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
