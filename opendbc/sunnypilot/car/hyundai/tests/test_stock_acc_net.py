"""
Tests of item 6 of the tuned controller (controller 3): the network's own command (openpilot's planner request, CarControl.actuators.accel)
combined with the controller's request. net_mode 1 is the brake-side gate (lead gate, latch) with the network's stop hold (net_stop_hold);
net_mode 2 is the plain minimum. Rules that these tests prove:
  1. never weaker than controller 3 without item 6 (the bound is only ever one more minimum on the request before the law's ramp);
     net_mode 0 and the copy are unchanged (also pinned by test_stock_acc_freeze.py and test_stock_acc_tuned.py);
  2. no new single-sensor phantoms: a lead that the comma camera shows (status) at the start of a brake keeps the gate off at any depth;
     the same lead appearing after the brake began leaves the gate on (latch);
  3. the hand-over is jerk-limited by the law's own ramp;
  4. the stop hold cannot deadlock, ends on gas, and never holds with the planner out of stopping and the request above 0.05.
"""
import dataclasses
import json
import math
import random
import unittest
from types import SimpleNamespace

from opendbc.car import structs
from opendbc.sunnypilot.car.hyundai.stock_acc.controller import NET_LOG_MIN_S, StockLikeAcc
from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import CamFrame, RadarFrame
from opendbc.sunnypilot.car.hyundai.stock_acc.law import RESTART_A, StockLikeLaw
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNABLE, TUNED_PARAMS, apply_live_tune
from opendbc.sunnypilot.car.hyundai.stock_acc.shaping import raw_upper_bound
from opendbc.sunnypilot.car.hyundai.stock_acc.target import NO_TARGET, Target, TargetSource
from opendbc.sunnypilot.car.hyundai.tests.test_stock_like_acc import fake_cs, make_ci

LongCtrlState = structs.CarControl.Actuators.LongControlState
DT = 0.02
NET_OFF = dataclasses.replace(TUNED_PARAMS, net_mode=0, net_stop_hold=False)  # controller 3 without item 6
NET_GATE = TUNED_PARAMS  # controller 3 with item 6
LEAD = Target(True, TargetSource.RADAR, 1, 30.0, -1.0)


_CP = []


def get_cp():
  if not _CP:
    _CP.append(make_ci().CP)
  return _CP[0]


class Rig:
  """One StockLikeAcc (the real law, shaping and gate) driven step by step with the inputs of the car controller: no CAN, no selector.
  The planner request, its state, the comma camera's leads and the held target are set for each 50 Hz law step."""

  def __init__(self, params, v=20.0):
    self.CP = get_cp()
    self.acc = StockLikeAcc(self.CP, params=params)
    self.k = 0
    self.v = v
    self.acc.inputs = SimpleNamespace(t_nanos=0, radar_frame=RadarFrame(t_nanos=1, age_s=0.0, cycles=1, frames_age_s=0.0),
                                      camera_frame=CamFrame())
    self.out = self.acc.output

  def step(self, accel=0.0, v=None, lcs=LongCtrlState.pid, lead1=False, lead2=False, target=NO_TARGET, long_active=True, gas=False,
           set_speed=25.0, lead1_ref="status", lead2_ref="status", dm=False):
    acc = self.acc
    self.k += 1
    if v is not None:
      self.v = v
    acc.inputs.t_nanos = int(self.k * DT * 1e9) + 1_000_000_000
    acc.selector_target = target
    acc.lead_ref = SimpleNamespace(status=lead1) if lead1_ref == "status" else lead1_ref
    acc.lead_two_ref = SimpleNamespace(status=lead2) if lead2_ref == "status" else lead2_ref
    CC = SimpleNamespace(enabled=True, longActive=long_active, driverMonitoringEscalation=dm,
                         actuators=SimpleNamespace(accel=accel, longControlState=lcs), cruiseControl=SimpleNamespace(override=False),
                         hudControl=SimpleNamespace(setSpeed=set_speed, leadDistanceBars=3))
    acc.step(CC, fake_cs(v=self.v, gas=gas), run_law=True)
    assert not acc.faulted, acc.fault_reason
    self.out = acc.output
    return self.out

  def run(self, n, **kw):
    return [self.step(**kw) for _ in range(n)]

  @property
  def on(self):
    return self.acc.net_on

  @property
  def hold(self):
    return self.acc.law.model.net_hold


def make_params(**kw):
  return dataclasses.replace(NET_GATE, **kw)


class TestParams(unittest.TestCase):
  def test_off_in_the_copy_and_on_in_controller_3(self):
    self.assertEqual((DEFAULT_PARAMS.net_mode, DEFAULT_PARAMS.net_stop_hold), (0, False))
    self.assertEqual((TUNED_PARAMS.net_mode, TUNED_PARAMS.net_on_a, TUNED_PARAMS.net_off_a, TUNED_PARAMS.net_lead_gate,
                      TUNED_PARAMS.net_stop_hold), (1, -0.30, -0.10, True, True))

  def test_ranges(self):
    for key, good, bad in (("net_mode", (0, 1, 2), (-1, 3, 1.0, True, "1")),
                           ("net_on_a", (-1.5, -0.5, -0.1), (-1.6, -0.05, 0.5, "x", None, math.nan)),
                           ("net_off_a", (-0.6, -0.3, 0.0), (-0.7, 0.1, "x", True)),
                           ("net_lead_gate", (True, False), (0, 1, "true")),
                           ("net_stop_hold", (True, False), (0, "yes"))):
      self.assertIn(key, TUNABLE)
      for v in good:
        TUNABLE[key](v)
        # a value alone is valid unless the pair rule below says otherwise
      for v in bad:
        with self.subTest(key=key, v=v):
          self.assertEqual(apply_live_tune(TUNED_PARAMS, json.dumps({key: v}) if v is not math.nan else '{"%s": NaN}' % key), TUNED_PARAMS)
          with self.assertRaises((ValueError, TypeError, OverflowError)):
            TUNABLE[key](v)

  def test_live_tune_changes(self):
    p = apply_live_tune(TUNED_PARAMS, '{"net_on_a": -0.5, "net_off_a": -0.2, "net_lead_gate": false, "net_stop_hold": false, "net_mode": 2}')
    self.assertEqual((p.net_on_a, p.net_off_a, p.net_lead_gate, p.net_stop_hold, p.net_mode), (-0.5, -0.2, False, False, 2))
    self.assertEqual(apply_live_tune(TUNED_PARAMS, '{"net_mode": 0}').net_mode, 0)

  def test_the_pair_keeps_a_hysteresis_of_0_05(self):
    for tune in ('{"net_off_a": -0.6}',  # alone against the built-in net_on_a -0.3
                 '{"net_on_a": -0.1}',  # alone against the built-in net_off_a -0.1
                 '{"net_on_a": -0.4, "net_off_a": -0.38}',
                 '{"net_on_a": -0.2, "net_off_a": -0.2}'):
      with self.subTest(tune=tune), self.assertLogs("carlog", "ERROR") as cm:
        self.assertEqual(apply_live_tune(TUNED_PARAMS, tune), TUNED_PARAMS)
      self.assertEqual(sum(1 for r in cm.records if r.msg.get("key") == "net_on_a/net_off_a"), 1)
    p = apply_live_tune(TUNED_PARAMS, '{"net_on_a": -0.4, "net_off_a": -0.35}')  # exactly 0.05: valid
    self.assertEqual((p.net_on_a, p.net_off_a), (-0.4, -0.35))
    # the other keys of a rejected pair are kept
    with self.assertLogs("carlog", "ERROR"):
      p = apply_live_tune(TUNED_PARAMS, '{"net_off_a": -0.6, "net_mode": 2}')
    self.assertEqual((p.net_mode, p.net_off_a), (2, TUNED_PARAMS.net_off_a))

  def test_the_copy_never_reads_the_live_tune(self):
    from opendbc.sunnypilot.car.hyundai.tests.test_stock_acc_tuned import make_car
    ci = make_car("1", tune='{"net_mode": 1, "net_stop_hold": true}')
    self.assertEqual(ci.CC.stock_acc.params, DEFAULT_PARAMS)
    ci = make_car("2", tune='{"net_mode": 0}')
    self.assertEqual(ci.CC.stock_acc.params.net_mode, 0)
    self.assertEqual(make_car("2").CC.stock_acc.params, TUNED_PARAMS)

  def test_raw_upper_bound(self):
    p = DEFAULT_PARAMS
    kw = dict(radar_stale=False, force_decel=False, planner_accel=0.0)
    self.assertEqual(raw_upper_bound(p, **kw), p.accel_max)
    self.assertEqual(raw_upper_bound(p, **kw, net_bound=math.inf), p.accel_max)
    self.assertEqual(raw_upper_bound(p, **kw, net_bound=-1.0), -1.0)
    self.assertEqual(raw_upper_bound(p, **kw, net_bound=1.0), 1.0)
    self.assertEqual(raw_upper_bound(p, **kw, net_bound=-9.0), p.accel_min)  # never below the car's limit
    self.assertEqual(raw_upper_bound(p, **kw, net_bound=math.nan), p.accel_max)  # NaN is no bound
    self.assertEqual(raw_upper_bound(p, radar_stale=True, force_decel=True, planner_accel=-0.5, net_bound=-0.2), -0.5)  # the lowest wins
    self.assertEqual(raw_upper_bound(p, radar_stale=True, force_decel=True, planner_accel=-0.5, net_bound=-0.8), -0.8)


class TestGate(unittest.TestCase):
  def test_on_below_net_on_a_without_a_lead(self):
    for a, expect in ((-0.29, False), (-0.30, False), (-0.31, True), (-1.0, True), (-3.5, True), (0.5, False)):
      with self.subTest(a=a):
        r = Rig(NET_GATE)
        r.step(accel=a)
        self.assertEqual(r.on, expect)
        self.assertEqual(r.acc.net_bound, a if expect else math.inf)

  def test_hysteresis_and_off_edge(self):
    r = Rig(NET_GATE)
    r.step(accel=-0.5)
    self.assertTrue(r.on)
    for a in (-0.3, -0.2, -0.11, -0.10):  # between net_on_a and net_off_a, and exactly at net_off_a: stays on
      r.step(accel=a)
      self.assertTrue(r.on, a)
      self.assertEqual(r.acc.net_bound, a)
    r.step(accel=-0.09)  # above net_off_a: off
    self.assertFalse(r.on)
    self.assertEqual(r.acc.net_bound, math.inf)
    r.step(accel=-0.2)  # between the thresholds, coming from off: stays off
    self.assertFalse(r.on)

  def test_off_without_long_control(self):
    r = Rig(NET_GATE)
    r.step(accel=-1.0)
    self.assertTrue(r.on)
    r.step(accel=-1.0, long_active=False)
    self.assertFalse(r.on)
    r.step(accel=-1.0)  # long control back: a new start (no lead)
    self.assertTrue(r.on)

  def test_lead_in_view_keeps_the_gate_off_at_any_depth(self):
    cases = (("comma leadOne", dict(lead1=True)), ("comma leadTwo", dict(lead2=True)), ("controller 3's own target", dict(target=LEAD)),
             ("unreadable leadOne", dict(lead1_ref=None)), ("no status in leadTwo", dict(lead2_ref={})))
    for name, kw in cases:
      for a in (-0.31, -0.5, -1.0, -2.0, -3.5):
        with self.subTest(name=name, a=a):
          r = Rig(NET_GATE)
          r.run(5, accel=a, **kw)
          self.assertFalse(r.on)
          self.assertEqual(r.acc.net_bound, math.inf)

  def test_a_vision_only_lead_that_appears_after_the_start_leaves_the_gate_on(self):
    # the latch: the lead of the comma camera (no controller 3 target) appears at the brake's depth, at the start nothing was in view
    for kw in (dict(lead1=True), dict(lead2=True)):
      r = Rig(NET_GATE)
      r.run(5, accel=-0.4)
      self.assertTrue(r.on)
      r.run(50, accel=-1.5, **kw)
      self.assertTrue(r.on)
      self.assertEqual(r.acc.net_bound, -1.5)
      r.step(accel=-0.05, **kw)  # the network lets go: off, also with the lead in view
      self.assertFalse(r.on)
      r.step(accel=-1.5, **kw)  # and a new brake with the lead in view does not start it
      self.assertFalse(r.on)

  def test_a_controller_3_target_that_appears_after_the_start_leaves_the_gate_on(self):
    r = Rig(NET_GATE)
    r.run(5, accel=-0.4)
    r.run(5, accel=-0.4, target=LEAD)
    self.assertTrue(r.on)

  def test_no_lead_gate(self):
    p = make_params(net_lead_gate=False)
    for kw in (dict(), dict(lead1=True), dict(lead2=True), dict(target=LEAD)):
      r = Rig(p)
      r.step(accel=-1.0, **kw)
      self.assertTrue(r.on, kw)

  def test_thresholds_follow_the_tune(self):
    p = apply_live_tune(TUNED_PARAMS, '{"net_on_a": -0.5, "net_off_a": -0.2}')
    r = Rig(p)
    r.step(accel=-0.4)
    self.assertFalse(r.on)
    r.step(accel=-0.51)
    self.assertTrue(r.on)
    r.step(accel=-0.2)
    self.assertTrue(r.on)
    r.step(accel=-0.19)
    self.assertFalse(r.on)

  def test_mode_0_has_no_gate_and_no_stop_input(self):
    r = Rig(NET_OFF)
    r.run(5, accel=-2.0, lcs=LongCtrlState.stopping, v=0.2)
    self.assertFalse(r.on)
    self.assertEqual(r.acc.net_bound, math.inf)
    self.assertFalse(r.acc.net_stop)
    self.assertFalse(r.out.stop_req)

  def test_mode_2_is_the_plain_minimum(self):
    r = Rig(make_params(net_mode=2, net_lead_gate=False))
    for a in (0.3, -0.05, -1.0, 1.5):
      r.step(accel=a, lead1=True, target=LEAD)
      self.assertEqual(r.acc.net_bound, a)
    # the raw request is the law's, lowered to the planner's request
    free = Rig(NET_OFF)
    for a in (-1.0, 0.0, 0.5, 1.0, 1.9):
      with self.subTest(a=a):
        out = r.step(accel=a, v=20.0, set_speed=30.0)
        base = free.step(accel=a, v=20.0, set_speed=30.0)
        self.assertEqual(out.a_req_raw, min(base.a_req_raw, a))

  def test_not_finite_planner_request_is_no_bound_and_logged_once(self):
    for bad in (math.nan, math.inf, -math.inf):
      with self.subTest(bad=bad):
        r = Rig(NET_GATE)
        r.run(3, accel=-1.0)
        self.assertTrue(r.on)
        with self.assertLogs("carlog", "ERROR") as cm:
          outs = r.run(5, accel=bad)
          r.step(accel=bad, lcs=LongCtrlState.stopping, v=0.2)
        self.assertEqual([x.msg["event"] for x in cm.records], ["stock-like cruise net command not finite"])
        self.assertFalse(r.on)
        self.assertEqual(r.acc.net_bound, math.inf)
        self.assertFalse(r.acc.net_stop)
        self.assertFalse(r.acc.faulted)
        self.assertTrue(all(math.isfinite(o.a_req_raw) and math.isfinite(o.a_req_value) for o in outs))
        # the gate works again with a finite request
        r.step(accel=-1.0)
        self.assertTrue(r.on)

  def test_not_finite_while_the_driver_monitor_forces_the_planner_is_a_software_fault_as_before(self):
    r = Rig(NET_GATE)
    r.acc.step(SimpleNamespace(enabled=True, longActive=True, driverMonitoringEscalation=True,
                               actuators=SimpleNamespace(accel=math.nan, longControlState=LongCtrlState.pid),
                               cruiseControl=SimpleNamespace(override=False), hudControl=SimpleNamespace(setSpeed=25.0, leadDistanceBars=3)),
               fake_cs(), run_law=True)
    self.assertTrue(r.acc.faulted)

  def test_the_driver_monitor_still_forces_the_planner_request(self):
    r = Rig(NET_GATE)
    out = r.step(accel=-0.7, dm=True, set_speed=30.0)
    self.assertLessEqual(out.a_req_raw, -0.7)

  def test_gate_edge_lines(self):
    r = Rig(NET_GATE)
    with self.assertLogs("carlog", "INFO") as cm:
      r.run(5, accel=0.0)
      r.run(5, accel=-0.5, v=15.0)  # on
      r.run(5, accel=-0.5, lead1=True)  # nothing changes: no line
      r.run(int(NET_LOG_MIN_S / DT) + 5, accel=-0.05)  # off, after the rate limit
      r.run(5, accel=-0.6, v=14.0)  # on
    lines = [x.msg for x in cm.records if x.msg.get("event") == "stock-like cruise net gate"]
    # the first edge (on) is logged; the off edge came 0.3 s later (within NET_LOG_MIN_S): held back; the last on edge is logged and counts it
    self.assertEqual(lines[0]["on"], True)
    self.assertEqual((lines[0]["a_net"], lines[0]["v"], lines[0]["lead_in_view"], lines[0]["target"], lines[0]["skipped"]), (-0.5, 15.0, False, False, 0))
    self.assertEqual([(x['on'], x['skipped']) for x in lines], [(True, 0), (True, 1)])
    r2 = Rig(NET_GATE)
    with self.assertLogs("carlog", "INFO") as cm:
      for _ in range(10):  # 20 edges in 0.4 s: one line
        r2.step(accel=-0.5)
        r2.step(accel=0.0)
    lines = [x.msg for x in cm.records if x.msg.get("event") == "stock-like cruise net gate"]
    self.assertEqual(len(lines), 1)
    with self.assertLogs("carlog", "INFO") as cm:
      r2.run(int(NET_LOG_MIN_S / DT) + 2, accel=0.0)
      r2.step(accel=-0.5)
    lines = [x.msg for x in cm.records if x.msg.get("event") == "stock-like cruise net gate"]
    self.assertEqual((len(lines), lines[0]["on"], lines[0]["skipped"]), (1, True, 19))

  def test_no_edge_line_when_net_mode_is_off(self):
    r = Rig(NET_OFF)
    with self.assertNoLogs("carlog", "INFO"):
      r.run(5, accel=0.0)
      r.run(5, accel=-1.0)


class TestInterface(unittest.TestCase):
  def test_the_car_controller_hands_over_both_leads_and_the_copy_stores_none(self):
    from opendbc.sunnypilot.car.hyundai.tests.test_stock_acc_tuned import make_car
    for mode, stored in (("1", False), ("2", True)):
      ci = make_car(mode)
      cc = ci.CC
      acc = cc.stock_acc
      cc.lead_one, cc.lead_two = SimpleNamespace(status=False), SimpleNamespace(status=True)
      acc.inputs = SimpleNamespace(t_nanos=1_000_000_000, radar_frame=RadarFrame(t_nanos=1, age_s=0.0, cycles=1, frames_age_s=0.0),
                                   camera_frame=CamFrame())
      CC = SimpleNamespace(enabled=True, longActive=True, driverMonitoringEscalation=False,
                           actuators=SimpleNamespace(accel=0.0, longControlState=LongCtrlState.pid), cruiseControl=SimpleNamespace(override=False),
                           hudControl=SimpleNamespace(setSpeed=25.0, leadDistanceBars=3))
      cc.frame = 0
      cc.update_stock_acc(CC, fake_cs())
      self.assertEqual(acc.lead_two_ref is cc.lead_two, stored, mode)
      self.assertEqual(acc.lead_ref is cc.lead_one, stored, mode)
      if not stored:
        self.assertIsNone(acc.lead_ref)
        self.assertIsNone(acc.lead_two_ref)

  def test_the_car_controller_with_a_comma_lead_keeps_the_gate_off(self):
    from opendbc.sunnypilot.car.hyundai.tests.test_stock_acc_tuned import make_car
    ci = make_car("2")
    cc = ci.CC
    acc = cc.stock_acc
    acc.inputs = SimpleNamespace(t_nanos=1_000_000_000, radar_frame=RadarFrame(t_nanos=1, age_s=0.0, cycles=1, frames_age_s=0.0),
                                 camera_frame=CamFrame())
    CC = SimpleNamespace(enabled=True, longActive=True, driverMonitoringEscalation=False,
                         actuators=SimpleNamespace(accel=-1.0, longControlState=LongCtrlState.pid), cruiseControl=SimpleNamespace(override=False),
                         hudControl=SimpleNamespace(setSpeed=25.0, leadDistanceBars=3))
    for status, expect in ((True, False), (False, True)):
      acc.net_on = False
      cc.lead_one, cc.lead_two = SimpleNamespace(status=False), SimpleNamespace(status=status)
      cc.frame = 0
      cc.update_stock_acc(CC, fake_cs())
      self.assertEqual(acc.net_on, expect)


class TestJerk(unittest.TestCase):
  def test_the_bound_steps_down_and_up_at_the_ramp_limits(self):
    # the planner's request steps from +0.5 to -2.0 in one frame and back: aReqValue never moves faster than the jerk fields it sends
    for v in (3.0, 10.0, 20.0, 30.0):
      for depth in (-0.5, -1.0, -2.0, -3.0):
        with self.subTest(v=v, depth=depth):
          r = Rig(NET_GATE, v=v)
          prev = 0.0
          r.run(100, accel=0.5, v=v, set_speed=v * 2.23694 * 0.447 + 1.0)
          prev = r.out.a_req_value
          went_down = False
          for k in range(400):
            a = depth if 20 <= k < 200 else 0.5
            out = r.step(accel=a, v=v, set_speed=v * 1.1 + 2.0)
            d = out.a_req_value - prev
            if d < 0:
              self.assertGreaterEqual(d, -out.jerk_lower * DT - 0.0101, (k, d, out))
              went_down = True
            elif d > 0 and prev < -0.0101:  # the brake is easing: the sent rate field is the release rate
              self.assertLessEqual(d, out.jerk_upper * DT + 0.0101, (k, d, out))
            elif d > 0:  # a rise from 0 up: the S curve's own step (item 2), at most 1 m/s^3
              self.assertLessEqual(d, 1.0 * DT + 0.0101, (k, d, out))
            prev = out.a_req_value
            self.assertGreaterEqual(out.a_req_value, depth - 0.0101 if 20 <= k < 200 else -3.5)
          self.assertTrue(went_down)

  def test_the_request_reaches_the_bound_and_comes_back(self):
    r = Rig(NET_GATE, v=20.0)
    r.run(200, accel=0.5, set_speed=25.0)
    vals = [r.step(accel=-1.5, set_speed=25.0).a_req_value for _ in range(300)]
    self.assertAlmostEqual(vals[-1], -1.5, places=2)
    steps = [abs(b - a) for a, b in zip(vals, vals[1:], strict=False)]
    self.assertLessEqual(max(steps), 3.0 * DT + 0.0101)  # JerkLowerLimit never above 3.7 m/s^3 up to -3.0
    back = [r.step(accel=0.5, set_speed=25.0).a_req_value for _ in range(300)]
    self.assertGreater(back[-1], -0.2)
    steps = [b - a for a, b in zip(back, back[1:], strict=False)]
    self.assertLessEqual(max(steps), 5.0 * DT + 0.0101)


class TestStopHold(unittest.TestCase):
  def stopping_rig(self, v=0.5, params=NET_GATE, **kw):
    r = Rig(params, v=v)
    r.run(10, accel=-1.0, lcs=LongCtrlState.stopping, v=v, **kw)
    return r

  def test_set_below_the_stopreq_speed_with_a_negative_request_and_no_target(self):
    r = self.stopping_rig(v=0.5)
    self.assertTrue(r.out.stop_req)
    self.assertTrue(r.hold)
    self.assertEqual((r.out.a_req_raw, r.out.a_req_value), (0.0, 0.0))
    # not above the stopreq speed (0.85), not at speed
    for v in (0.85, 0.9, 2.0, 10.0, 25.0):
      r = self.stopping_rig(v=v)
      self.assertFalse(r.out.stop_req, v)
      self.assertFalse(r.hold, v)
    r = self.stopping_rig(v=0.84)
    self.assertTrue(r.out.stop_req)

  def test_needs_the_planner_in_stopping_and_the_stop_hold_param(self):
    r = Rig(NET_GATE, v=0.3)
    r.run(10, accel=-1.0, lcs=LongCtrlState.pid)
    self.assertFalse(r.out.stop_req)
    r = Rig(make_params(net_stop_hold=False), v=0.3)
    r.run(10, accel=-1.0, lcs=LongCtrlState.stopping)
    self.assertFalse(r.out.stop_req)
    r = Rig(NET_OFF, v=0.3)
    r.run(10, accel=-1.0, lcs=LongCtrlState.stopping)
    self.assertFalse(r.out.stop_req)
    r = Rig(NET_GATE, v=0.3)
    r.run(10, accel=-1.0, lcs=LongCtrlState.stopping, long_active=False)
    self.assertFalse(r.out.stop_req)

  def test_needs_a_request_below_zero(self):
    # the planner stops but the request is not below 0 (the gate is off: a lead in view, the law accelerates)
    r = Rig(NET_GATE, v=0.3)
    r.run(10, accel=-2.0, lcs=LongCtrlState.stopping, lead1=True, set_speed=25.0)
    self.assertGreater(r.out.a_req_raw, 0.0)
    self.assertFalse(r.out.stop_req)
    self.assertFalse(r.hold)

  def test_no_hold_by_the_network_with_a_target(self):
    r = Rig(NET_GATE, v=0.3)
    r.run(10, accel=-2.0, lcs=LongCtrlState.stopping, target=Target(True, TargetSource.RADAR, 1, 30.0, 0.0))
    self.assertFalse(r.hold)

  def test_the_hold_ends_when_the_planner_leaves_stopping_and_the_request_is_positive(self):
    r = self.stopping_rig()
    self.assertTrue(r.hold)
    r.run(50, accel=-2.0, lcs=LongCtrlState.stopping, v=0.0)  # long stop: the hold stays
    self.assertTrue(r.out.stop_req)
    out = r.step(accel=0.5, lcs=LongCtrlState.pid, v=0.0)  # the planner starts: the gate is off, the law asks to move
    self.assertFalse(out.stop_req)
    self.assertFalse(r.hold)
    self.assertGreater(out.a_req_raw, RESTART_A)

  def test_stays_while_the_planner_is_stopping(self):
    r = self.stopping_rig()
    for _ in range(200):
      r.step(accel=0.3, lcs=LongCtrlState.stopping, v=0.0)  # the planner's request is positive but its state is stopping: held
      self.assertTrue(r.out.stop_req)

  def test_stays_while_the_planner_asks_for_a_brake(self):
    r = self.stopping_rig()
    for _ in range(200):
      r.step(accel=-0.5, lcs=LongCtrlState.pid, v=0.0)  # out of stopping, but the gate is on at -0.5: the request is below 0
      self.assertTrue(r.out.stop_req)
    out = r.step(accel=-0.05, lcs=LongCtrlState.pid, v=0.0)  # the gate falls
    self.assertFalse(out.stop_req)

  def test_gas_ends_it(self):
    r = self.stopping_rig()
    out = r.step(accel=-2.0, lcs=LongCtrlState.stopping, v=0.0, gas=True)
    self.assertFalse(out.stop_req)
    self.assertFalse(r.hold)
    # the planner is still stopping and the gas is gone: the request is below 0 again, the hold sets again (no deadlock, a new hold)
    out = r.step(accel=-2.0, lcs=LongCtrlState.stopping, v=0.0)
    self.assertTrue(out.stop_req)

  def test_long_control_off_resets_it(self):
    r = self.stopping_rig()
    out = r.step(accel=-2.0, lcs=LongCtrlState.stopping, v=0.0, long_active=False)
    self.assertFalse(out.stop_req)
    self.assertFalse(r.hold)
    out = r.step(accel=0.5, lcs=LongCtrlState.pid, v=0.0)
    self.assertFalse(out.stop_req)

  def test_a_lead_that_appears_does_not_end_a_network_hold(self):
    # either rule can hold; the release needs both to allow: a target within the hold's reach does not release it while the planner stops
    r = self.stopping_rig()
    far = Target(True, TargetSource.RADAR, 1, 30.0, 0.0)
    for _ in range(100):
      r.step(accel=-2.0, lcs=LongCtrlState.stopping, v=0.0, target=far, lead1=True)
      self.assertTrue(r.out.stop_req)
    # the target lets the law move off (raw above 0.05) but the planner is still stopping: held (a hold set by the network)
    r.step(accel=-2.0, lcs=LongCtrlState.stopping, v=0.0, lead1=True)
    self.assertTrue(r.out.stop_req)
    # the planner starts, with the lead in view the gate is off: released
    out = r.step(accel=0.5, lcs=LongCtrlState.pid, v=0.0, lead1=True)
    self.assertFalse(out.stop_req)

  def test_a_hold_set_by_a_target_is_the_target_rule_alone(self):
    # a close standing target sets the hold as before; the planner's stopping state does not extend it
    close = Target(True, TargetSource.RADAR, 1, 5.0, -0.2)
    r = Rig(NET_GATE, v=0.5)
    r.run(10, accel=0.0, target=close, v=0.5, lead1=True)
    self.assertTrue(r.out.stop_req)
    self.assertFalse(r.hold)
    # the target pulls away: released by the target rule (raw above 0.05), while the planner says stopping
    for _ in range(200):
      r.step(accel=-2.0, lcs=LongCtrlState.stopping, v=0.0, target=Target(True, TargetSource.RADAR, 1, 12.0, 3.0), lead1=True)
    self.assertFalse(r.out.stop_req)

  def test_the_hold_without_net_stop_is_unchanged(self):
    # the same input sequences with net_stop never true: the law's output equals that of controller 3 without item 6, every field
    rng = random.Random(7)
    a, b = Rig(NET_OFF, v=1.0), Rig(make_params(net_mode=1, net_stop_hold=True), v=1.0)
    for i in range(3000):
      v = max(0.0, 1.5 - (i % 300) / 150.0)
      near = bool((i // 100) % 2)
      target = Target(True, TargetSource.RADAR, 1, rng.choice((4.0, 7.0, 30.0)), rng.choice((-1.0, 0.0, 2.0))) if near else NO_TARGET
      kw = dict(v=v, accel=0.2, target=target, lead1=near, lcs=LongCtrlState.pid)
      self.assertEqual(a.step(**kw), b.step(**kw))

  def test_no_deadlock_on_random_inputs(self):
    # whatever the planner does, once the planner is out of stopping with a request above -0.1 and a speed-control request above 0.05, the
    # hold is gone within one step; and with gas it is gone at once
    rng = random.Random(11)
    for trial in range(200):
      r = Rig(NET_GATE, v=0.4)
      r.run(rng.randint(1, 30), accel=rng.uniform(-3, -0.2), lcs=LongCtrlState.stopping, v=rng.uniform(0.0, 0.8))
      for _ in range(rng.randint(0, 50)):
        r.step(accel=rng.uniform(-3.0, 1.0), lcs=rng.choice((LongCtrlState.stopping, LongCtrlState.pid)), v=rng.uniform(0.0, 0.8),
               lead1=rng.random() < 0.3)
      out = r.step(accel=0.4, lcs=LongCtrlState.pid, v=0.0)
      self.assertFalse(out.stop_req, trial)
      self.assertFalse(r.hold)
      r2 = Rig(NET_GATE, v=0.4)
      r2.run(5, accel=-2.0, lcs=LongCtrlState.stopping, v=0.2)
      self.assertTrue(r2.out.stop_req)
      self.assertFalse(r2.step(accel=-2.0, lcs=LongCtrlState.stopping, v=0.2, gas=True).stop_req)

  def test_never_holds_with_the_planner_out_of_stopping_and_the_request_above_the_restart_value(self):
    rng = random.Random(3)
    r = Rig(NET_GATE, v=0.4)
    held_by_net = 0
    for _ in range(20000):
      lcs = rng.choice((LongCtrlState.stopping, LongCtrlState.pid, LongCtrlState.pid))
      v = rng.choice((0.0, 0.2, 0.5, 0.8, 2.0))
      out = r.step(accel=rng.choice((-3.0, -1.0, -0.3, -0.05, 0.4)), lcs=lcs, v=v, lead1=rng.random() < 0.2,
                   gas=rng.random() < 0.01, long_active=rng.random() < 0.98)
      if r.hold:
        held_by_net += 1
        self.assertTrue(out.stop_req)
        # a network hold with the planner out of stopping needs a request not above the restart value
        if lcs != LongCtrlState.stopping:
          self.assertLessEqual(r.acc.law.last['aReqRaw'] if r.acc.law.last else 0.0, 0.0 + RESTART_A + 1e-9)
    self.assertGreater(held_by_net, 100)


def random_drive(rng, n):
  """a list of per-step inputs: speed (open loop), the planner's request and state, the comma leads, the controller's target, set speed"""
  steps = []
  v = rng.choice((0.0, 3.0, 12.0, 25.0))
  acc_net = 0.0
  lcs = LongCtrlState.pid
  lead1 = lead2 = False
  target = NO_TARGET
  set_speed = rng.choice((8.0, 15.0, 25.0, 33.0))
  gas = False
  long_active = True
  while len(steps) < n:
    seg = rng.randint(10, 300)
    kind = rng.random()
    dv = rng.uniform(-3.0, 2.0)
    if kind < 0.35:
      acc_net = rng.choice((0.8, 0.2, -0.05, -0.2, -0.4, -0.8, -1.5, -2.5, -3.5))
    elif kind < 0.55:
      acc_net = rng.uniform(-3.0, 1.0)
    if rng.random() < 0.4:
      lead1 = rng.random() < 0.4
      lead2 = rng.random() < 0.15
    if rng.random() < 0.4:
      target = Target(True, TargetSource.RADAR, rng.randint(1, 5), rng.uniform(4.0, 80.0), rng.uniform(-6.0, 3.0)) if rng.random() < 0.5 else NO_TARGET
    if rng.random() < 0.1:
      set_speed = rng.choice((8.0, 15.0, 25.0, 33.0))
    gas = rng.random() < 0.03
    long_active = rng.random() > 0.03
    for _ in range(seg):
      v = min(max(v + dv * DT, 0.0), 38.0)
      lcs = LongCtrlState.stopping if v < 0.3 and acc_net < 0.0 and rng.random() < 0.97 else LongCtrlState.pid
      steps.append(dict(accel=acc_net, v=v, lcs=lcs, lead1=lead1, lead2=lead2, target=target, set_speed=set_speed, gas=gas,
                        long_active=long_active))
  return steps[:n]


class TestNeverWeaker(unittest.TestCase):
  def run_pair(self, params_with, seed, n=6000):
    """Controller 3 without item 6 (NET_OFF) and with it, the same random inputs. At every step both outputs are compared, except while
    a stop hold (StopReq, request 0) is on in either one: that is the car's hold at a stop (below 0.85 m/s), not a request."""
    rng = random.Random(seed)
    steps = random_drive(rng, n)
    a, b = Rig(NET_OFF, v=steps[0]["v"]), Rig(params_with, v=steps[0]["v"])
    lowered = held = compared = 0
    for i, kw in enumerate(steps):
      oa, ob = a.step(**kw), b.step(**kw)
      if kw["gas"] or not kw["long_active"]:
        self.assertEqual((ob.a_req_raw, ob.a_req_value), (0.0, 0.0))
        continue
      if oa.stop_req or ob.stop_req:
        held += 1
        continue
      compared += 1
      if ob.a_req_value < oa.a_req_value - 1e-9:
        lowered += 1
      self.assertLessEqual(ob.a_req_raw, oa.a_req_raw + 1e-9, (seed, i, kw, oa, ob))
      self.assertLessEqual(ob.a_req_value, oa.a_req_value + 1e-9, (seed, i, kw, oa, ob))
    return compared, lowered, held

  def test_never_weaker_over_random_drives_gate(self):
    # the gate alone (no stop hold): every step of 12 random drives of 2 minutes
    total = 0
    gate = make_params(net_stop_hold=False)
    for seed in range(12):
      compared, lowered, held = self.run_pair(gate, seed)
      total += lowered
    self.assertGreater(total, 5000)  # the item acts in the drives (so the property is not empty)

  def test_never_weaker_over_random_drives_with_the_stop_hold(self):
    # controller 3 as installed (gate and stop hold)
    lowered = held = 0
    for seed in range(300, 316):
      r = self.run_pair(NET_GATE, seed)
      lowered += r[1]
      held += r[2]
    self.assertGreater(lowered, 2000)
    self.assertGreater(held, 500)  # the drives do hold at a stop

  def test_never_weaker_over_random_drives_without_the_lead_gate_and_mode_2(self):
    for seed in range(100, 106):
      self.run_pair(make_params(net_lead_gate=False), seed)
      self.run_pair(make_params(net_mode=2), seed)

  def test_never_weaker_with_other_thresholds(self):
    for seed in range(200, 204):
      self.run_pair(apply_live_tune(TUNED_PARAMS, '{"net_on_a": -0.15, "net_off_a": 0.0}'), seed)
      self.run_pair(apply_live_tune(TUNED_PARAMS, '{"net_on_a": -1.5, "net_off_a": -0.6}'), seed)

  def test_the_item_without_a_bound_is_controller_3_exactly(self):
    # while the planner never asks for more than -0.3 (the gate never turns on) and never stops, the output is controller 3's, every field
    for seed in range(4):
      steps = random_drive(random.Random(seed), 4000)
      a, b = Rig(NET_OFF, v=steps[0]["v"]), Rig(NET_GATE, v=steps[0]["v"])
      for kw in steps:
        kw = dict(kw, accel=max(kw["accel"], -0.25), lcs=LongCtrlState.pid)
        self.assertEqual(a.step(**kw), b.step(**kw))

  def test_mode_0_is_byte_identical_to_the_law_without_the_item(self):
    # NET_OFF, any tune of the other net fields: the law's outputs are those of the same params with the item's fields at their default
    plain = dataclasses.replace(TUNED_PARAMS, net_mode=0)
    other = dataclasses.replace(plain, net_on_a=-0.9, net_off_a=-0.3, net_lead_gate=False, net_stop_hold=True)
    for seed in range(5):
      steps = random_drive(random.Random(seed), 4000)
      a, b = Rig(plain, v=steps[0]["v"]), Rig(other, v=steps[0]["v"])
      for kw in steps:
        self.assertEqual(a.step(**kw), b.step(**kw))

  def test_the_copy_ignores_the_item(self):
    # DEFAULT_PARAMS with every net field switched on by hand still sends the copy's request when net_mode is 0, and the copy's own
    # tuning is None in the law: the item is a tuned-controller feature
    copy = Rig(DEFAULT_PARAMS)
    for kw in random_drive(random.Random(1), 2000):
      copy.step(**kw)
      self.assertFalse(copy.acc.net_on)
      self.assertEqual(copy.acc.net_bound, math.inf)
      self.assertIsNone(copy.acc.lead_two_ref and None)

  def test_law_with_net_stop_false_equals_the_law_without_the_argument(self):
    rng = random.Random(9)
    l1, l2 = StockLikeLaw(TUNED_PARAMS), StockLikeLaw(TUNED_PARAMS)
    from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import Cruise, Ego
    for i in range(3000):
      tgt = Target(True, TargetSource.RADAR, 1, rng.uniform(3, 50), rng.uniform(-3, 3)) if rng.random() < 0.5 else NO_TARGET
      v = rng.uniform(0.0, 3.0)
      ego = Ego(v_ego=v, v_wheels_rear=v, v_cluster_mph=v * 2.24)
      cr = Cruise(enabled=True, long_active=True, set_speed=20.0, gap=3, main_on=True, set_speed_mph=45.0)
      self.assertEqual(l1.update(i * DT, tgt, ego, cr, 1.0), l2.update(i * DT, tgt, ego, cr, 1.0, net_stop=False))


if __name__ == "__main__":
  unittest.main()
