"""
Tests of urgent braking (item 8, StockAccParams.urgent / urgent_jl, controller 4 only) and of the limit of the falling request (item 7,
jerk_lower_max = 4.0 m/s^3, controllers 3 and 4). The planner side (hardness, persistence, radar confirmation, the request bound) is in
openpilot/sunnypilot/selfdrive/controls/lib/tests/test_stock_acc_urgency.py.

Proved here:
  - the copy (controller 2, DEFAULT_PARAMS) ignores the urgency and has no limit: outputs are exactly the same with and without it
  - urgency 0 (or urgent off) changes nothing in the tuned set: the same fields and request as the call without the argument
  - urgency u > 0 while the request falls below 0: the lower jerk limit is the table's + u x (4.0 - the table's), to 0.1; u = 1 is 4.0
  - it acts only on a falling request below 0 (not on a rise, not on a request that is not falling below 0)
  - on every path of the tuned set (jerk table, early gentle braking, lift-off, urgent braking) the reported JerkLowerLimit and the fall of the
    request are at most 4.0 m/s^3, in a randomized run of the real law (a mutation test: without the cap the same run exceeds it)
  - the card side: controller 4 starts with it on, "urgent": false switches it off, controllers 2 and 3 never have it, the value read from
    CarControlSP is clipped to [0, 1] and anything unreadable is 0
  - the car controller (CarController.update / apply) gives its CarControlSP to the cruise, and the urgency reaches the sent frame through it
  - the anticipation path of the law (early gentle braking) raises the lower jerk limit with the urgency too (a code review on 12-19 found
    the car controller's hand-over and this path untested)
"""
import dataclasses
import math
import random
import unittest
from types import SimpleNamespace
from unittest import mock

from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import Cruise, Ego
from opendbc.sunnypilot.car.hyundai.stock_acc.law import DT, StockLikeLaw, _urgent_jl
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNABLE, TUNED_PARAMS, apply_live_tune, urgent_from_tune
from opendbc.sunnypilot.car.hyundai.stock_acc.shaping import raw_upper_bound, shape_output
from opendbc.sunnypilot.car.hyundai.stock_acc.target import NO_TARGET, Target, TargetSource
from opendbc.sunnypilot.car.hyundai.tests.test_stock_acc_net import Rig
from opendbc.sunnypilot.car.hyundai.tests.test_stock_acc_tuned import make_car
from opendbc.sunnypilot.car.hyundai.tests.test_stock_like_acc import Sequence

MPH = 0.44704
CAP = 4.0
C4 = dataclasses.replace(TUNED_PARAMS, net_mode=2, urgent=True)  # controller 4's set
C3 = dataclasses.replace(TUNED_PARAMS)  # controller 3's
NO_CAP = dataclasses.replace(C4, jerk_lower_max=0.0)  # before 12-19 (the lift-off falls at level / 0.25 s, up to 12.7)


def model(params):
  return StockLikeLaw(params).model


def step(m, n=1, **kw):
  args = dict(engaged=True, v=20.0, vclu_mph=20.0 / MPH, ax=0.0, vset_mph=70.0, gap_level=3, target=False, d=0.0, rel=0.0)
  args.update(kw)
  out = None
  for _ in range(n):
    out = m.update(**args)
  return out


def table_jl(raw, v=20.0):
  """the jerk table's lower limit for a request raw (law.py _jerks)"""
  return StockLikeLaw(TUNED_PARAMS).model._jerks(raw, v, False)[1]


class TestParams(unittest.TestCase):
  def test_off_in_the_copy_and_the_tuned_sets(self):
    self.assertEqual((DEFAULT_PARAMS.urgent, DEFAULT_PARAMS.jerk_lower_max), (False, 0.0))
    self.assertEqual((TUNED_PARAMS.urgent, TUNED_PARAMS.jerk_lower_max, TUNED_PARAMS.urgent_jl), (False, 4.0, 4.0))

  def test_tunable(self):
    self.assertIn("urgent", TUNABLE)
    self.assertIn("urgent_jl", TUNABLE)
    self.assertNotIn("jerk_lower_max", TUNABLE)  # the 4.0 limit is a rule, not a tuning
    self.assertEqual(TUNABLE["urgent"](False), False)
    for bad in (0, 1, "false", None):
      with self.assertRaises(ValueError):
        TUNABLE["urgent"](bad)
    for good in (1.0, 3.0, 4.0):
      self.assertEqual(TUNABLE["urgent_jl"](good), good)
    for bad in (0.9, 4.1, 5.0, math.nan, "4", True):
      with self.assertRaises(ValueError):
        TUNABLE["urgent_jl"](bad)

  def test_tune_values(self):
    self.assertFalse(apply_live_tune(TUNED_PARAMS, '{"urgent": false}').urgent)
    self.assertTrue(apply_live_tune(TUNED_PARAMS, '{"urgent": true}').urgent)
    self.assertEqual(apply_live_tune(TUNED_PARAMS, '{"urgent_jl": 3.0}').urgent_jl, 3.0)
    with self.assertLogs("carlog", "ERROR") as cm:
      p = apply_live_tune(TUNED_PARAMS, '{"urgent_jl": 5.0}')  # above the car's 4.0 limit
    self.assertEqual(p, TUNED_PARAMS)
    self.assertEqual(cm.records[0].msg["key"], "urgent_jl")
    with self.assertLogs("carlog", "ERROR"):
      self.assertEqual(apply_live_tune(TUNED_PARAMS, '{"jerk_lower_max": 6.0}'), TUNED_PARAMS)

  def test_the_switch_the_planner_reads(self):
    for text, on in ((None, True), ("", True), ('{"net_mode": 2}', True), ('{"urgent": true}', True), ('{"urgent": false}', False),
                     (b'{"urgent": false}', False), ('{"urgent": false, "net_mode": 2}', False), ('{"urgent": 0}', True), ("not json", True),
                     ('{"urgent": false, "accel_max": 99}', False)):
      with self.subTest(text=text):
        if text in ("not json", '{"urgent": 0}', '{"urgent": false, "accel_max": 99}'):
          with self.assertLogs("carlog", "ERROR"):
            self.assertEqual(urgent_from_tune(text), on)
        else:
          self.assertEqual(urgent_from_tune(text), on)


class TestUrgentJl(unittest.TestCase):
  def test_the_function(self):
    self.assertEqual(_urgent_jl(1.0, -1.0, 0.0, 1.0, 4.0), 4.0)
    self.assertEqual(_urgent_jl(1.0, -1.0, 0.0, 0.5, 4.0), 2.5)
    self.assertEqual(_urgent_jl(3.3, -3.0, -0.5, 0.5, 4.0), round(3.3 + 0.5 * 0.7, 1))
    self.assertEqual(_urgent_jl(3.3, -3.0, -0.5, 1.0, 4.0), 4.0)
    # a request that does not fall below 0, or does not fall at all: the table's value
    self.assertEqual(_urgent_jl(1.0, 0.2, 0.5, 1.0, 4.0), 1.0)  # raw above 0
    self.assertEqual(_urgent_jl(1.0, -0.2, -0.5, 1.0, 4.0), 1.0)  # raw above the request: a rise
    self.assertEqual(_urgent_jl(1.0, -0.5, -0.5, 1.0, 4.0), 1.0)  # equal
    # a table value above the urgent rate stays
    self.assertEqual(_urgent_jl(4.0, -4.0, 0.0, 1.0, 3.0), 4.0)


class TestLaw(unittest.TestCase):
  def brake(self, params, u, bound=-3.0, n=40, **kw):
    """the request falls from 0 toward a planner bound of `bound` (controller 4's net bound)"""
    m = model(params)
    step(m, 10)
    rows = []
    for _ in range(n):
      prev = m.areq
      out = step(m, 1, net_max=bound, urgency=u, **kw)
      rows.append((prev, m.areq, out))
    return m, rows

  def test_u_one_falls_at_the_cap(self):
    m, rows = self.brake(C4, 1.0)
    self.assertEqual(rows[0][2]["JerkLowerLimit"], CAP)
    for prev, a, out in rows[:30]:
      if a > -3.0 + 0.1:
        self.assertEqual(out["JerkLowerLimit"], CAP)
        self.assertAlmostEqual(prev - a, CAP * DT, places=6)
    # to the bound in 0.75 s (3.0 / 4.0), against about 0.9 s on the table's 3.3-3.7
    t = next(i for i, (_, a, _) in enumerate(rows) if a <= -3.0 + 1e-9) * DT
    self.assertAlmostEqual(t, 3.0 / CAP, delta=0.06)

  def test_u_zero_and_off_are_exactly_the_old_request(self):
    for params in (C4, dataclasses.replace(C4, urgent=False), C3):
      _, rows = self.brake(params, 0.0)
      _, old = self.brake(dataclasses.replace(C4, urgent=False), 0.0)
      self.assertEqual([(r[1], r[2]["JerkLowerLimit"]) for r in rows], [(r[1], r[2]["JerkLowerLimit"]) for r in old])
    # urgent off: u is not used at all, whatever it is
    _, off = self.brake(dataclasses.replace(C4, urgent=False), 1.0)
    _, none = self.brake(dataclasses.replace(C4, urgent=False), 0.0)
    self.assertEqual([(r[1], r[2]["JerkLowerLimit"]) for r in off], [(r[1], r[2]["JerkLowerLimit"]) for r in none])
    # the call without the argument is the call with 0
    a = model(C4)
    b = model(C4)
    for i in range(60):
      kw = dict(net_max=-2.0 if 10 < i < 40 else math.inf)
      oa = a.update(engaged=True, v=20.0, vclu_mph=20.0 / MPH, ax=0.0, vset_mph=70.0, gap_level=3, target=False, d=0.0, rel=0.0, **kw)
      ob = b.update(engaged=True, v=20.0, vclu_mph=20.0 / MPH, ax=0.0, vset_mph=70.0, gap_level=3, target=False, d=0.0, rel=0.0, urgency=0.0, **kw)
      self.assertEqual(oa, ob)

  def test_the_spectrum(self):
    got = []
    for u in (0.0, 0.25, 0.5, 0.75, 1.0):
      _, rows = self.brake(C4, u, bound=-3.0, n=3)
      raw = rows[0][2]["aReqRaw"]
      jl = rows[0][2]["JerkLowerLimit"]
      self.assertEqual(jl, round(table_jl(raw) + u * (CAP - table_jl(raw)), 1), u)
      got.append(jl)
    self.assertEqual(got, sorted(got))
    self.assertEqual((got[0], got[-1]), (table_jl(-3.0), CAP))

  def test_a_gentle_bound_is_also_faster_with_urgency(self):
    # the table gives 1.0 for a request between -1.5 and 0; urgency raises it: the planner says the plan is hard, the bound is only the start
    _, rows = self.brake(C4, 1.0, bound=-0.8, n=5)
    self.assertEqual(rows[0][2]["JerkLowerLimit"], CAP)
    self.assertLessEqual(rows[0][2]["aReqRaw"], -0.8 + 1e-9)

  def test_only_a_falling_request_below_zero(self):
    # a rising request (the bound goes away): the table's rise rate and the table's lower limit
    m, rows = self.brake(C4, 1.0, n=40)
    out = step(m, 1, urgency=1.0)  # no bound, the law asks for more than the request: a rise
    self.assertGreater(m.areq, rows[-1][1])
    self.assertEqual(out["JerkLowerLimit"], table_jl(out["aReqRaw"]))
    # no braking at all: nothing changes with urgency 1
    m1, m2 = model(C4), model(C4)
    for _ in range(50):
      o1 = step(m1, 1, urgency=1.0)
      o2 = step(m2, 1)
      self.assertEqual(o1, o2)
    # a request that is positive and above raw: the lift-off acts (level / s, capped), not the urgent rule below 0
    m = model(C4)
    step(m, 400)
    top = m.areq
    self.assertGreater(top, 1.0)
    out = step(m, 1, net_max=-1.0, urgency=1.0)
    out = step(m, 1, net_max=-1.0, urgency=1.0)
    out = step(m, 1, net_max=-1.0, urgency=1.0)  # the third frame: the lift-off starts
    self.assertTrue(m.lift)
    self.assertLessEqual(out["JerkLowerLimit"], CAP)

  def test_the_copy_and_the_tuned_set_without_it_ignore_the_urgency(self):
    for params in (DEFAULT_PARAMS, dataclasses.replace(C4, urgent=False), C3):
      a, b = model(params), model(params)
      for i in range(80):
        kw = dict(net_max=-2.5 if 20 < i < 50 else math.inf) if params.net_mode else {}
        oa = step(a, 1, vset_mph=30.0 if i > 30 else 70.0, **kw)
        ob = step(b, 1, vset_mph=30.0 if i > 30 else 70.0, urgency=1.0, **kw)
        self.assertEqual(oa, ob, (params is DEFAULT_PARAMS, i))

  def test_the_second_model_gets_it_too(self):
    law = StockLikeLaw(C4)
    self.assertIsNotNone(law.shadow)
    seen = []

    def watch(m):
      orig = m.update

      def update(*a, **k):
        seen.append(k.get("urgency"))
        return orig(*a, **k)
      m.update = update
    for m in (law.model, law.shadow):
      watch(m)
    cr = Cruise(enabled=True, long_active=True, set_speed=30.0, gap=3, main_on=True, set_speed_mph=70.0)
    law.update(1000.0, NO_TARGET, Ego(v_ego=20.0, v_wheels_rear=20.0, v_cluster_mph=45.0, a_long_esp=0.0), cr, net_bound=-2.0, urgency=0.7)
    self.assertEqual(seen, [0.7, 0.7])


class TestAnticipationPath(unittest.TestCase):
  """the early gentle braking (item 3) is the lower request while a target closes in; the lower jerk limit then comes from the jerk table of the
  LAW's own request (raw_law), and the urgency has to raise that one: the generic call on the final request is overwritten there"""

  def run_closing(self, u, n=40):
    m = model(C4)
    step(m, 60)
    rows = []
    for i in range(n):
      out = step(m, 1, vset_mph=70.0, target=True, d=50.0 - 0.06 * i, rel=-6.0, urgency=u)
      rows.append((m.ant_active, out["JerkLowerLimit"], out["aReqRaw"]))
    return rows

  def test_the_urgency_raises_the_lower_jerk_limit_of_the_anticipation(self):
    base = self.run_closing(0.0)
    k = next(i for i, r in enumerate(base) if r[0])  # the first frame of the anticipation: the request starts to fall
    self.assertLess(base[k][1], CAP)
    self.assertLess(base[k][2], 0.0)
    for u in (0.5, 1.0):
      rows = self.run_closing(u)
      self.assertTrue(rows[k][0], u)
      self.assertEqual(rows[k][2], base[k][2])  # the same request: only the limit differs
      self.assertEqual(rows[k][1], round(base[k][1] + u * (CAP - base[k][1]), 1), u)
      self.assertGreater(rows[k][1], base[k][1])
    self.assertEqual(self.run_closing(1.0)[k][1], CAP)

  def test_urgent_off_leaves_the_anticipation_alone(self):
    p = dataclasses.replace(C4, urgent=False)
    a, b = model(p), model(p)
    step(a, 60)
    step(b, 60)
    for i in range(40):
      kw = dict(vset_mph=70.0, target=True, d=50.0 - 0.06 * i, rel=-6.0)
      self.assertEqual(step(a, 1, urgency=1.0, **kw), step(b, 1, urgency=0.0, **kw))


class TestLiftOffCap(unittest.TestCase):
  def lift(self, params, level_steps=400, u=0.0):
    m = model(params)
    step(m, level_steps)
    rows = []
    for _ in range(60):
      prev = m.areq
      out = step(m, 1, net_max=-1.0, urgency=u)
      rows.append((prev, m.areq, out["JerkLowerLimit"]))
    return m, rows

  def test_the_fall_and_the_report_are_at_most_the_cap(self):
    for u in (0.0, 0.5, 1.0):
      _, rows = self.lift(C4, u=u)
      self.assertGreater(rows[0][0], 1.0)
      for prev, a, jl in rows:
        self.assertLessEqual(jl, CAP + 1e-9)
        self.assertLessEqual(prev - a, jl * DT + 1e-9)
        self.assertLessEqual(prev - a, CAP * DT + 1e-9)

  def test_the_cap_also_cuts_a_higher_urgent_rate(self):
    # urgent_jl is tunable up to 4.0 only, but the cap holds on its own (a code path or a set that gave more)
    p = dataclasses.replace(C4, urgent_jl=5.0)
    m = model(p)
    step(m, 10)
    for _ in range(30):
      prev = m.areq
      out = step(m, 1, net_max=-3.0, urgency=1.0)
      self.assertLessEqual(out["JerkLowerLimit"], CAP)
      self.assertLessEqual(prev - m.areq, CAP * DT + 1e-9)

  def test_without_the_cap_the_same_run_falls_faster(self):
    _, rows = self.lift(NO_CAP)
    self.assertGreater(max(p - a for p, a, _ in rows), CAP * DT + 0.02)  # 6 m/s^3 from 1.5: the test above has teeth

  def test_the_cost_in_time(self):
    # from the level 1.5: 0.375 s at 4.0 instead of 0.25 s
    def t0(params):
      _, rows = self.lift(params)
      return next(i for i, (_, a, _) in enumerate(rows) if a <= 0.0) * DT
    self.assertAlmostEqual(t0(C4) - t0(NO_CAP), 0.125, delta=0.03)


class Scenes:
  """randomized inputs for the real law (both models) with the shaping: the lift-off, the anticipation, the soft stop, urgent braking and the
  planner's bound all come up"""

  def __init__(self, seed):
    self.rng = random.Random(seed)

  def run(self, params, n=4000, stop_at=None):
    rng = self.rng
    law = StockLikeLaw(params)
    cr_args = dict(enabled=True, long_active=True, gap=rng.choice([1, 2, 3]), main_on=True)
    v = rng.uniform(2.0, 30.0)
    a = 0.0
    x, xl, vl = 0.0, rng.uniform(15.0, 120.0), rng.uniform(0.0, 25.0)
    vset = rng.uniform(15.0, 33.0)
    bound = math.inf
    u = 0.0
    al = 0.0
    rows = []
    for i in range(n):
      t = 1000.0 + i * DT
      if i % 150 == 0:
        vset = rng.uniform(10.0, 33.0)
      if i % 100 == 0:
        bound = rng.choice([math.inf, math.inf, -0.3, -0.8, -1.5, -2.5, -3.5, -5.0])
        u = rng.choice([0.0, 0.0, 0.3, 0.6, 1.0])
      if i % 200 == 0:
        al = rng.choice([0.0, 0.0, -1.0, -2.5, -4.0])
      vl = max(vl + al * DT, 0.0)
      xl += vl * DT
      x += v * DT
      d = xl - x
      tgt = Target(True, TargetSource.RADAR, 1, d, vl - v) if 0.5 < d < 200.0 else NO_TARGET
      if d <= 0.5:  # the lead is passed or hit: a new one
        xl = x + rng.uniform(20.0, 120.0)
        vl = rng.uniform(0.0, 25.0)
      cr = Cruise(set_speed=vset * MPH, set_speed_mph=float(round(vset)), **cr_args)
      ego = Ego(v_ego=v, v_wheels_rear=v, v_cluster_mph=v / MPH * 1.022, a_long_esp=a)
      o = law.update(t, tgt, ego, cr, raw_upper_bound(params, radar_stale=False, force_decel=False, planner_accel=0.0),
                     net_stop=False, net_bound=max(bound, params.accel_min), urgency=u)
      o, _ = shape_output(o, params, long_active=True, gas_pressed=False)
      rows.append((o.a_req_value, o.jerk_lower, o.stop_req, o.a_req_raw))
      # a plain car model: acceleration follows the request with a lag
      a += (0.95 * o.a_req_value - a) * DT / 0.3
      v = max(v + a * DT, 0.0)
      if v == 0.0:
        a = max(a, 0.0)
        vl = max(vl, 0.0)
    return rows


class TestEveryPath(unittest.TestCase):
  def test_the_reported_limit_and_the_fall_never_exceed_the_cap(self):
    worst_jl = 0.0
    worst_fall = 0.0
    n = 0
    for seed in range(14):
      for params in (C4, C3):
        rows = Scenes(seed).run(params)
        for k in range(1, len(rows)):
          val0, val1, jl, stop = rows[k - 1][0], rows[k][0], rows[k][1], rows[k][2]
          worst_jl = max(worst_jl, jl)
          self.assertLessEqual(jl, CAP + 1e-9, (seed, k))
          if not stop and not rows[k - 1][2]:
            fall = (val0 - val1) / DT
            worst_fall = max(worst_fall, fall)
            # the field is rounded to 0.01: one step may differ by 0.01 from the unrounded one
            self.assertLessEqual(fall, jl + 0.01 / DT + 1e-6, (seed, k, val0, val1, jl))
            n += 1
    self.assertGreater(n, 50000)
    self.assertGreater(worst_jl, 3.0)  # the run really brakes hard

  def test_a_mutation_without_the_cap_exceeds_it(self):
    """the run above has teeth: the same scenes without jerk_lower_max go above 4.0 (lift-off at level / 0.25 s, up to 5.0 reported)"""
    top = 0.0
    for seed in range(14):
      for kind in (NO_CAP, dataclasses.replace(NO_CAP, urgent_jl=4.0)):
        rows = Scenes(seed).run(kind)
        top = max(top, max(r[1] for r in rows))
    self.assertGreater(top, CAP)

  def test_the_copy_is_not_capped(self):
    # DEFAULT_PARAMS keeps whatever its jerk table gives (3.7 at most) and has no cap field in force
    self.assertEqual(DEFAULT_PARAMS.jerk_lower_max, 0.0)
    rows = Scenes(1).run(DEFAULT_PARAMS)
    self.assertLessEqual(max(r[1] for r in rows), 3.7 + 1e-9)


class TestCardSide(unittest.TestCase):
  def test_controller_4_starts_with_it_on_and_the_tune_switches_it_off(self):
    self.assertTrue(make_car("3").CC.stock_acc.params.urgent)
    self.assertTrue(make_car("3", tune="").CC.stock_acc.params.urgent)
    self.assertTrue(make_car("3", tune='{"net_mode": 2}').CC.stock_acc.params.urgent)
    self.assertFalse(make_car("3", tune='{"urgent": false}').CC.stock_acc.params.urgent)
    self.assertFalse(make_car("3", tune='{"net_mode": 2, "urgent": false}').CC.stock_acc.params.urgent)
    self.assertEqual(make_car("3", tune='{"urgent_jl": 3.0}').CC.stock_acc.params.urgent_jl, 3.0)

  def test_controllers_1_2_and_3_never_have_it(self):
    self.assertFalse(make_car("1").CC.stock_acc.params.urgent)
    self.assertEqual(make_car("1").CC.stock_acc.params, DEFAULT_PARAMS)
    self.assertFalse(make_car("2").CC.stock_acc.params.urgent)
    with self.assertLogs("carlog", "INFO") as cm:
      p = make_car("2", tune='{"urgent": true}').CC.stock_acc.params
    self.assertFalse(p.urgent)
    self.assertTrue(any(isinstance(r.msg, dict) and "controller 4 only" in r.msg.get("event", "") for r in cm.records))
    self.assertEqual(make_car("2", tune='{"urgent": true}').CC.stock_acc.params, TUNED_PARAMS)
    self.assertIsNone(make_car("0").CC.stock_acc)

  def test_the_planner_bound_and_the_fall_reach_the_sent_request(self):
    """controller 4, urgency 1 from CarControlSP, a planner request of -3.0: the request falls at 4.0 m/s^3 to -3.0"""
    r = Rig(C4)
    r.acc.urgency_ref = SimpleNamespace(urgency=1.0)
    r.run(10, accel=0.0, v=20.0, set_speed=30.0)
    outs = r.run(60, accel=-3.0, v=20.0, set_speed=30.0)
    self.assertEqual(outs[0].jerk_lower, CAP)
    self.assertEqual(r.acc.urgency, 1.0)
    vals = [o.a_req_value for o in outs]
    self.assertAlmostEqual(vals[-1], -3.0, places=2)
    falls = [(a - b) / DT for a, b in zip(vals, vals[1:], strict=False)]
    self.assertLessEqual(max(falls), CAP + 0.01 / DT + 1e-6)
    self.assertGreater(max(falls), CAP - 0.6)
    # the same without urgency: the table's rate, about 3.3 to 3.7
    r0 = Rig(C4)
    r0.acc.urgency_ref = SimpleNamespace(urgency=0.0)
    r0.run(10, accel=0.0, v=20.0, set_speed=30.0)
    outs0 = r0.run(60, accel=-3.0, v=20.0, set_speed=30.0)
    self.assertLess(outs0[2].jerk_lower, CAP)
    t = lambda os: next(i for i, o in enumerate(os) if o.a_req_value <= -3.0 + 1e-9)  # noqa: E731
    self.assertLess(t(outs), t(outs0))

  def test_urgent_off_reads_nothing(self):
    r = Rig(dataclasses.replace(C4, urgent=False))
    r.acc.urgency_ref = SimpleNamespace(urgency=1.0)
    outs = r.run(30, accel=-3.0, v=20.0, set_speed=30.0)
    self.assertEqual(r.acc.urgency, 0.0)
    self.assertLess(outs[2].jerk_lower, CAP)

  def test_the_value_is_clipped_and_anything_unreadable_is_zero(self):
    r = Rig(C4)
    acc = r.acc
    for ref, want in ((SimpleNamespace(urgency=0.4), 0.4), (SimpleNamespace(urgency=7.0), 1.0), (SimpleNamespace(urgency=-1.0), 0.0),
                      (SimpleNamespace(urgency=math.nan), 0.0), (SimpleNamespace(urgency=math.inf), 1.0), (SimpleNamespace(urgency=None), 0.0),
                      (SimpleNamespace(urgency="x"), 0.0), (None, 0.0)):
      acc.urgency_ref = ref
      acc._urgency_missing = False
      self.assertEqual(acc._read_urgency(), want, ref)
    # no such field at all: 0, and it is not read again (one log line)
    acc.urgency_ref = SimpleNamespace()
    acc._urgency_missing = False
    with self.assertLogs("carlog", "ERROR") as cm:
      self.assertEqual(acc._read_urgency(), 0.0)
      self.assertEqual(acc._read_urgency(), 0.0)
    self.assertEqual(len(cm.records), 1)
    self.assertTrue(acc._urgency_missing)

  def test_the_car_controller_hands_over_the_carcontrolsp_of_controller_4_only(self):
    sentinel = object()
    for value, want in (("3", sentinel), ("2", None), ("1", None)):
      ci = make_car(value)
      ci.CC.frame = 1
      ci.CC.lead_one = ci.CC.lead_two = None
      with mock.patch.object(ci.CC.stock_acc, "step"):
        ci.CC.update_stock_acc(SimpleNamespace(), SimpleNamespace(), sentinel)
      self.assertIs(ci.CC.stock_acc.urgency_ref, want, value)

  def test_a_bad_value_never_faults_the_mode(self):
    r = Rig(C4)
    for ref in (SimpleNamespace(urgency=math.nan), SimpleNamespace(urgency="x"), None, SimpleNamespace(), 5):
      r.acc.urgency_ref = ref
      r._urgency_missing = False
      r.acc._urgency_missing = False
      r.run(5, accel=-1.0, v=20.0, set_speed=30.0)
      self.assertFalse(r.acc.faulted)
    for _ in range(3):
      self.assertTrue(math.isfinite(r.step(accel=-1.0, v=20.0, set_speed=30.0).a_req_value))


class TestCarControllerHandsOverCCSP(unittest.TestCase):
  """CarController.update(CC, CC_SP, ...) must give CC_SP to the stock-like cruise (the car half of urgent braking). The test above calls
  update_stock_acc() directly, so a car controller that forgets the argument would pass it and urgent braking would be silently half dead."""

  def test_apply_passes_the_carcontrolsp_of_the_step(self):
    ci = make_car("3")
    acc = ci.CC.stock_acc
    seq = Sequence(60)
    seen = []
    with mock.patch.object(acc, "step", side_effect=lambda *a, **k: seen.append(acc.urgency_ref)):
      for k in range(30):
        ci.update(seq.packets(k))
        CC, CC_SP = seq.controls(k)
        ci.apply(CC, CC_SP, k)
        self.assertIs(acc.urgency_ref, CC_SP, k)
        ci.update_after_send()
    self.assertEqual(len(seen), 30)

  def test_urgency_reaches_the_sent_frame_through_apply(self):
    """end to end through CarInterface.apply: CC_SP.urgency = 1 makes the JerkLowerLimit of the sent cruise frame 4.0 while the request falls"""
    ci = make_car("3")
    acc = ci.CC.stock_acc
    seq = Sequence(900)
    jl = []
    for k in range(600):
      ci.update(seq.packets(k))
      CC, CC_SP = seq.controls(k)
      CC_SP.urgency = 1.0
      ci.apply(CC, CC_SP, k)
      ci.update_after_send()
      o = acc.output
      if acc.urgency > 0.0 and o.jerk_lower > 0.0:
        jl.append(o.jerk_lower)
    self.assertGreater(acc.urgency + max(jl, default=0.0), 0.0)
    self.assertGreater(len(jl), 50)  # the card step read u = 1 on many steps
    self.assertLessEqual(max(jl), CAP)


if __name__ == "__main__":
  unittest.main()
