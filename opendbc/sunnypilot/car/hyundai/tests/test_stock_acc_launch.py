"""
Tests of the launch exemption (accel_launch_v, accel_launch_snap): a climb of the request that begins at a standstill is exempt from
accel_start_jerk below accel_launch_v; the bound fades back in over 1 m/s of speed above it (it limits only the rise rate, so the request
never steps); a rolling start is not exempt; the exemption ends at the first falling request, on gas, on disengage and on reset.
"""
import dataclasses
import math
import unittest

from opendbc.sunnypilot.car.hyundai.stock_acc import tuning as TN
from opendbc.sunnypilot.car.hyundai.stock_acc.law import DT, LAUNCH_STAND_V, StockLikeLaw
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNABLE, TUNED_PARAMS, apply_live_tune

MPH = 0.44704
NO_LAUNCH = dataclasses.replace(TUNED_PARAMS, accel_launch_v=0.0, accel_launch_snap=0.0)
J0 = TUNED_PARAMS.accel_start_jerk[0]


def model(params):
  return StockLikeLaw(params).model


def step(m, v, **kw):
  args = dict(engaged=True, v=v, vclu_mph=v / MPH, ax=0.0, vset_mph=70.0, gap_level=3, target=False, d=0.0, rel=0.0)
  args.update(kw)
  return m.update(**args)


def drive(params, v0, n, **kw):
  """open loop plus a trivial plant: the speed follows the request. Returns the model and the rows (v, areq, jr, launch)"""
  m = model(params)
  v = v0
  rows = []
  for _ in range(n):
    step(m, v, **kw)
    rows.append((v, m.areq, m.jr, m.launch))
    v += 0.95 * max(m.areq, 0.0) * DT
  return m, rows


class TestParams(unittest.TestCase):
  def test_off_in_the_copy_and_on_in_the_tuned_set(self):
    self.assertEqual((DEFAULT_PARAMS.accel_launch_v, DEFAULT_PARAMS.accel_launch_snap), (0.0, 0.0))
    self.assertEqual((TUNED_PARAMS.accel_launch_v, TUNED_PARAMS.accel_launch_snap), (4.5, 1.2))

  def test_weight(self):
    p = TUNED_PARAMS
    for v, w in ((0.0, 1.0), (4.5, 1.0), (5.0, 0.5), (5.25, 0.25), (5.5, 0.0), (9.0, 0.0)):
      self.assertAlmostEqual(TN.launch_weight(p, v), w, places=9, msg=v)
    self.assertEqual(TN.launch_weight(NO_LAUNCH, 0.0), 0.0)
    self.assertEqual(TN.launch_weight(DEFAULT_PARAMS, 0.0), 0.0)


class TestLaw(unittest.TestCase):
  def test_a_launch_from_standstill_is_exempt(self):
    _, on = drive(TUNED_PARAMS, 0.0, 100)
    _, off = drive(NO_LAUNCH, 0.0, 100)
    self.assertTrue(on[0][3])
    self.assertFalse(any(r[3] for r in off))
    self.assertGreater(on[49][1], off[49][1] + 0.15)  # the request after 1 s
    self.assertLessEqual(off[49][1], 0.25)  # the gentle rule alone
    self.assertGreater(max(r[2] for r in on[:60]), J0 + 0.3)  # the rate of the launch goes above the bound

  def test_the_launch_uses_its_own_snap(self):
    same = dataclasses.replace(TUNED_PARAMS, accel_launch_snap=0.0)  # (a): the S curve stays at accel_snap
    _, a = drive(same, 0.0, 100)
    _, b = drive(TUNED_PARAMS, 0.0, 100)
    self.assertGreater(b[49][1], a[49][1] + 0.05)
    # the rate moves by at most one step of snap
    self.assertLessEqual(max(abs(b[i + 1][2] - b[i][2]) for i in range(99)), TUNED_PARAMS.accel_launch_snap * DT + 1e-9)
    self.assertLessEqual(max(abs(a[i + 1][2] - a[i][2]) for i in range(99)), TUNED_PARAMS.accel_snap * DT + 1e-9)

  def test_a_rolling_start_is_not_exempt(self):
    for v0 in (LAUNCH_STAND_V + 0.1, 2.0, 4.0, 4.4):
      m, on = drive(TUNED_PARAMS, v0, 100)
      _, off = drive(NO_LAUNCH, v0, 100)
      self.assertFalse(any(r[3] for r in on), v0)
      self.assertEqual([r[1] for r in on], [r[1] for r in off], v0)  # the same request as without the launch field

  def test_the_exemption_fades_out_without_a_step(self):
    """the speed is given (0.1 m/s, then +2.5 m/s each second) so that the request still climbs while the car passes the launch speed"""
    m = model(TUNED_PARAMS)
    rows = []
    for k in range(400):
      v = 0.1 if k == 0 else 0.1 + 2.5 * k * DT
      step(m, v, vset_mph=90.0)
      rows.append((v, m.areq, m.jr, m.launch))
    snap = TUNED_PARAMS.accel_launch_snap
    lo, hi = TUNED_PARAMS.accel_launch_v, TUNED_PARAMS.accel_launch_v + 1.0
    in_fade = [i for i, r in enumerate(rows) if lo < r[0] < hi]
    self.assertGreater(len(in_fade), 10)
    for i in range(len(rows) - 1):
      self.assertLessEqual(rows[i + 1][1] - rows[i][1], 1.0 * DT + 1e-9, i)  # no step up of the request
      if rows[i][2] > 0.0 and rows[i + 1][2] > 0.0:
        self.assertLessEqual(abs(rows[i + 1][2] - rows[i][2]), snap * DT + 1e-9, i)  # the rate is continuous within the S curve's step
    for i in in_fade:
      self.assertGreater(rows[i][1], 0.0)  # the climb goes on through the fade
      self.assertTrue(rows[i][3])
    # inside the exemption the rate is above the bound; above the fade the exemption is over and the bound pulls the rate back
    self.assertGreater(max(r[2] for r in rows if r[0] < lo), J0 + 0.3)
    after = [r for r in rows if r[0] > hi]
    self.assertFalse(after[0][3])
    rising = [r for r in after if r[1] < 1.5]  # while it still climbs
    self.assertTrue(rising)
    for r in rising[len(rising) // 2:]:  # the S curve brings the rate down at snap per second: it is back at the bound after about a second
      self.assertLessEqual(r[2], TN.start_jerk(TUNED_PARAMS, r[1]) + 0.05, r)

  def test_the_exemption_ends_on_a_falling_request(self):
    m = model(TUNED_PARAMS)
    v = 0.0
    for _ in range(100):
      step(m, v)
      v += 0.95 * max(m.areq, 0.0) * DT
    self.assertTrue(m.launch)
    for _ in range(150):  # a bound from the planner far below the request: the request falls
      step(m, v, raw_max=-0.6)
    self.assertFalse(m.launch)
    self.assertLess(m.areq, 0.0)
    # the next climb is at a speed below the launch speed but is not a launch: the full rule
    self.assertLess(v, TUNED_PARAMS.accel_launch_v)
    jrs = []
    for _ in range(300):
      step(m, v)
      jrs.append((m.areq, m.jr))
    self.assertFalse(m.launch)
    self.assertLessEqual(max(jr for a, jr in jrs if a > 0.05), J0 + TUNED_PARAMS.accel_snap * DT + 1e-9)

  def test_the_exemption_ends_on_gas_disengage_and_reset(self):
    for how in ("gas", "disengage", "reset", "reset_shadow"):
      law = StockLikeLaw(TUNED_PARAMS)
      m = law.model
      v = 0.0
      for _ in range(60):
        step(m, v)
        v += 0.95 * max(m.areq, 0.0) * DT
      self.assertTrue(m.launch, how)
      self.assertTrue(m.rising_prev, how)
      if how == "gas":
        step(m, v, gas=True)
      elif how == "disengage":
        step(m, v, engaged=False)
      else:
        law.reset()
      self.assertFalse(m.launch, how)
      self.assertFalse(m.rising_prev, how)

  def test_the_standing_start_behind_a_lead_is_as_before_the_gentle_rule(self):
    from opendbc.sunnypilot.car.hyundai.tests import stock_acc_sim as sim

    def lead(t):
      vt, a = 30 * MPH, 1.5
      tt = max(t - 2.0, 0.0)
      ts = vt / a
      return (6.0 + 0.5 * a * tt * tt, a * tt) if tt <= ts else (6.0 + 0.5 * a * ts * ts + vt * (tt - ts), vt)

    def t10(par):
      r = sim.run(par, lead, 14.0, 0.0, set_mph=70)
      return r["t"][(r["v"] / MPH >= 10).argmax()], r["gap"].max()

    before = dataclasses.replace(TUNED_PARAMS, accel_snap=1.2, accel_start_jerk=(), accel_launch_v=0.0, accel_launch_snap=0.0)
    (tb, gb), (tn, gn), (to, _) = t10(before), t10(TUNED_PARAMS), t10(NO_LAUNCH)
    self.assertAlmostEqual(tn, tb, delta=0.25)  # measured 6.8 s both
    self.assertAlmostEqual(gn, gb, delta=1.0)  # measured peak gap 30.0 m both
    self.assertGreater(to, tb + 1.5)  # without the exemption 8.9 s, peak gap 53 m


class TestLiveTune(unittest.TestCase):
  def test_valid(self):
    p = apply_live_tune(TUNED_PARAMS, '{"accel_launch_v": 6, "accel_launch_snap": 2.0}')
    self.assertEqual((p.accel_launch_v, p.accel_launch_snap), (6.0, 2.0))
    p = apply_live_tune(TUNED_PARAMS, '{"accel_launch_v": 0, "accel_launch_snap": 0}')
    self.assertEqual((p.accel_launch_v, p.accel_launch_snap), (0.0, 0.0))
    for good in (1.0, 4.5, 8.0, 0.0):
      self.assertEqual(TUNABLE["accel_launch_v"](good), good)
    for good in (0.3, 1.2, 3.0, 0.0):
      self.assertEqual(TUNABLE["accel_launch_snap"](good), good)

  def test_invalid_is_ignored_with_one_error_line(self):
    for key, bad in (("accel_launch_v", "[0.5]"), ("accel_launch_v", "8.5"), ("accel_launch_v", "-1"), ("accel_launch_v", '"4.5"'),
                     ("accel_launch_v", "true"), ("accel_launch_v", "null"), ("accel_launch_v", "[]"),
                     ("accel_launch_snap", "0.1"), ("accel_launch_snap", "3.5"), ("accel_launch_snap", "-0.5"), ("accel_launch_snap", '"1.2"'),
                     ("accel_launch_snap", "false")):
      with self.subTest(key=key, bad=bad), self.assertLogs("carlog", "ERROR") as cm:
        p = apply_live_tune(TUNED_PARAMS, '{"%s": %s}' % (key, bad))
        self.assertEqual(p, TUNED_PARAMS)
        self.assertEqual(len(cm.records), 1)
        self.assertEqual(cm.records[0].msg["key"], key)

  def test_the_checker_returns_floats(self):
    self.assertIsInstance(TUNABLE["accel_launch_v"](5), float)
    self.assertIsInstance(TUNABLE["accel_launch_snap"](0), float)
    self.assertTrue(math.isfinite(TUNABLE["accel_launch_v"](5)))


if __name__ == "__main__":
  unittest.main()
