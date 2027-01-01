"""
Tests of item 6 of the tuned controller (controller 4): the network's own command (openpilot's planner request, CarControl.actuators.accel)
combined with the controller's request. net_mode 2 is the plain minimum, with the network's stop hold (net_stop_hold); net_mode 0 is the
copy's (no item 6). Rules that these tests prove:
  1. never weaker than the tuned law without item 6 (the bound is only ever one more minimum on the request before the law's ramp);
     net_mode 0 and the copy are unchanged (also pinned by test_stock_acc_freeze.py and test_stock_acc_tuned.py);
  2. the hand-over is jerk-limited by the law's own ramp;
  3. the stop hold cannot deadlock, ends on gas, and never holds with the planner out of stopping and the request above 0.05.
"""
import dataclasses
import math
import random
import unittest
from types import SimpleNamespace
from unittest import mock

from opendbc.car import structs
from opendbc.sunnypilot.car.hyundai.stock_acc.controller import StockLikeAcc
from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import CamFrame, RadarFrame
from opendbc.sunnypilot.car.hyundai.stock_acc import law as L
from opendbc.sunnypilot.car.hyundai.stock_acc.law import GO_CONFIRM_N, GO_JUMP_D, GO_LOST_N, GO_TIMEOUT_N, RESTART_A, V_STOPREQ, StockLikeLaw
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNABLE, TUNED_PARAMS, apply_live_tune
from opendbc.sunnypilot.car.hyundai.stock_acc.shaping import raw_upper_bound
from opendbc.sunnypilot.car.hyundai.stock_acc.target import NO_TARGET, Target, TargetSource
from opendbc.sunnypilot.car.hyundai.tests.test_stock_like_acc import fake_cs, make_ci

LongCtrlState = structs.CarControl.Actuators.LongControlState
DT = 0.02
NET_OFF = dataclasses.replace(TUNED_PARAMS, net_mode=0, net_stop_hold=False)  # the tuned law without item 6
NET_MIN = TUNED_PARAMS  # the tuned law with item 6 (controller 4's: the plain minimum and the network's stop hold)
C4 = dataclasses.replace(TUNED_PARAMS, urgent=True)  # controller 4 as it starts without a tune
WATCH_OFF = dataclasses.replace(NET_MIN, hold_watch=False)  # a hold that stays whatever the car does
SOFT = dict(unit_stop=False)  # item 4 (the soft stop) acts only with item 12's unit_stop off (the tune {"unit_stop": false})
NO_BOUND = 4.0  # a planner request above accel_max: the minimum with it never binds
LEAD = Target(True, TargetSource.RADAR, 1, 30.0, -1.0)


_CP = []


def get_cp():
  if not _CP:
    _CP.append(make_ci().CP)
  return _CP[0]


class Rig:
  """One StockLikeAcc (the real law, shaping and item 6) driven step by step with the inputs of the car controller: no CAN, no selector.
  The planner request, its state, the comma camera's leads and the held target are set for each 50 Hz law step."""

  def __init__(self, params, v=20.0):
    self.CP = get_cp()
    self.acc = StockLikeAcc(self.CP, params=params)
    self.k = 0
    self.v = v
    self.acc.inputs = SimpleNamespace(t_nanos=0, radar_frame=RadarFrame(t_nanos=1, age_s=0.0, cycles=1, frames_age_s=0.0),
                                      camera_frame=CamFrame())
    self.out = self.acc.output

  def step(self, accel=0.0, v=None, lcs=LongCtrlState.pid, lead1=False, target=NO_TARGET, long_active=True, gas=False,
           set_speed=25.0, lead1_ref="status", dm=False, raw1=False):
    acc = self.acc
    self.k += 1
    if v is not None:
      self.v = v
    acc.inputs.t_nanos = int(self.k * DT * 1e9) + 1_000_000_000
    acc.selector_target = target
    # lead1 / raw1: the comma camera's lead status. Item 6 reads none of it.
    acc.lead_ref = SimpleNamespace(status=lead1 or raw1) if lead1_ref == "status" else lead1_ref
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
  def hold(self):
    return self.acc.law.model.net_hold


def make_params(**kw):
  return dataclasses.replace(NET_MIN, **kw)


class TestParams(unittest.TestCase):
  def test_off_in_the_copy_and_on_in_controller_4(self):
    self.assertEqual((DEFAULT_PARAMS.net_mode, DEFAULT_PARAMS.net_stop_hold), (0, False))
    self.assertEqual((TUNED_PARAMS.net_mode, TUNED_PARAMS.net_stop_hold), (2, True))

  def test_live_tune(self):
    # net_mode is not tunable (Stock+Model always takes the plain minimum); the stop hold has its switch
    self.assertNotIn("net_mode", TUNABLE)
    self.assertEqual(apply_live_tune(TUNED_PARAMS, '{"net_stop_hold": false}'), dataclasses.replace(TUNED_PARAMS, net_stop_hold=False))

  def test_the_copy_never_reads_the_live_tune(self):
    from opendbc.sunnypilot.car.hyundai.tests.test_stock_acc_tuned import make_car
    self.assertEqual(make_car("1", tune='{"net_stop_hold": true}').CC.stock_acc.params, DEFAULT_PARAMS)
    self.assertEqual(make_car("3").CC.stock_acc.params, C4)

  def test_raw_upper_bound_has_no_network_part(self):
    # the network's bound goes to the law (net_max, before item 4's floor), not into the shaping bound
    p = DEFAULT_PARAMS
    kw = dict(radar_stale=False, force_decel=False, planner_accel=-1.0)
    self.assertEqual(raw_upper_bound(p, **kw), p.accel_max)
    with self.assertRaises(TypeError):
      raw_upper_bound(p, **kw, net_bound=-1.0)


class TestBound(unittest.TestCase):
  def test_mode_0_has_no_bound_and_no_stop_input(self):
    r = Rig(NET_OFF)
    r.run(5, accel=-2.0, lcs=LongCtrlState.stopping, v=0.2)
    self.assertEqual(r.acc.net_bound, math.inf)
    self.assertFalse(r.acc.net_stop)
    self.assertFalse(r.out.stop_req)

  def test_mode_2_is_the_plain_minimum(self):
    r = Rig(make_params(raw_to_value=False))  # (the law's aReqRaw is compared, not the one lowered to aReqValue)
    for a in (0.3, -0.05, -1.0, 1.5):
      r.step(accel=a, lead1=True, target=LEAD)
      self.assertEqual(r.acc.net_bound, a)
    # the raw request is the law's, lowered to the planner's request
    free = Rig(dataclasses.replace(NET_OFF, raw_to_value=False))
    for a in (-1.0, 0.0, 0.5, 1.0, 1.9):
      with self.subTest(a=a):
        out = r.step(accel=a, v=20.0, set_speed=30.0)
        base = free.step(accel=a, v=20.0, set_speed=30.0)
        self.assertEqual(out.a_req_raw, min(base.a_req_raw, a))

  def test_not_finite_planner_request_is_no_bound_and_logged_once(self):
    for bad in (math.nan, math.inf, -math.inf):
      with self.subTest(bad=bad):
        r = Rig(NET_MIN)
        r.run(3, accel=-1.0)
        self.assertEqual(r.acc.net_bound, -1.0)
        with self.assertLogs("carlog", "ERROR") as cm:
          outs = r.run(5, accel=bad)
          r.step(accel=bad, lcs=LongCtrlState.stopping, v=0.2)
        self.assertEqual([x.msg["event"] for x in cm.records], ["stock-like cruise net command not finite"])
        self.assertEqual(r.acc.net_bound, math.inf)
        self.assertFalse(r.acc.net_stop)
        self.assertFalse(r.acc.faulted)
        self.assertTrue(all(math.isfinite(o.a_req_raw) and math.isfinite(o.a_req_value) for o in outs))
        # the bound works again with a finite request
        r.step(accel=-1.0)
        self.assertEqual(r.acc.net_bound, -1.0)

  def test_not_finite_while_the_driver_monitor_forces_the_planner_is_a_software_fault_as_before(self):
    r = Rig(NET_MIN)
    r.acc.step(SimpleNamespace(enabled=True, longActive=True, driverMonitoringEscalation=True,
                               actuators=SimpleNamespace(accel=math.nan, longControlState=LongCtrlState.pid),
                               cruiseControl=SimpleNamespace(override=False), hudControl=SimpleNamespace(setSpeed=25.0, leadDistanceBars=3)),
               fake_cs(), run_law=True)
    self.assertTrue(r.acc.faulted)

  def test_the_driver_monitor_still_forces_the_planner_request(self):
    r = Rig(NET_MIN)
    out = r.step(accel=-0.7, dm=True, set_speed=30.0)
    self.assertLessEqual(out.a_req_raw, -0.7)

  def test_no_log_line_per_step(self):
    # neither mode 0 nor the plain minimum logs anything for a finite request
    for params in (NET_OFF, NET_MIN):
      r = Rig(params)
      with self.assertNoLogs("carlog", "INFO"):
        r.run(5, accel=0.0)
        r.run(5, accel=-1.0)


class TestInterface(unittest.TestCase):
  def test_the_car_controller_hands_over_the_comma_lead_and_the_copy_stores_none(self):
    # the fused selector of controller 4 reads the comma camera's lead (leadOne); leadTwo is not stored
    from opendbc.sunnypilot.car.hyundai.tests.test_stock_acc_tuned import make_car
    for mode, stored in (("1", False), ("3", True)):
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
      self.assertEqual(acc.lead_ref is cc.lead_one, stored, mode)
      self.assertFalse(hasattr(acc, "lead_two_ref"))
      if not stored:
        self.assertIsNone(acc.lead_ref)

class TestJerk(unittest.TestCase):
  def test_the_bound_steps_down_and_up_at_the_ramp_limits(self):
    # the planner's request steps from +0.5 to -2.0 in one frame and back: aReqValue never moves faster than the jerk fields it sends
    for v in (3.0, 10.0, 20.0, 30.0):
      for depth in (-0.5, -1.0, -2.0, -3.0):
        with self.subTest(v=v, depth=depth):
          r = Rig(NET_MIN, v=v)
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
    r = Rig(NET_MIN, v=20.0)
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
  def stopping_rig(self, v=0.5, params=NET_MIN, **kw):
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
    r = Rig(NET_MIN, v=0.3)
    r.run(10, accel=-1.0, lcs=LongCtrlState.pid)
    self.assertFalse(r.out.stop_req)
    r = Rig(make_params(net_stop_hold=False), v=0.3)
    r.run(10, accel=-1.0, lcs=LongCtrlState.stopping)
    self.assertFalse(r.out.stop_req)
    r = Rig(NET_OFF, v=0.3)
    r.run(10, accel=-1.0, lcs=LongCtrlState.stopping)
    self.assertFalse(r.out.stop_req)
    r = Rig(NET_MIN, v=0.3)
    r.run(10, accel=-1.0, lcs=LongCtrlState.stopping, long_active=False)
    self.assertFalse(r.out.stop_req)

  def test_needs_a_request_below_zero(self):
    # the planner stops but the request is not below 0 (the planner's request is positive and the law accelerates)
    r = Rig(NET_MIN, v=0.3)
    r.run(10, accel=0.5, lcs=LongCtrlState.stopping, lead1=True, set_speed=25.0)
    self.assertGreater(r.out.a_req_raw, 0.0)
    self.assertFalse(r.out.stop_req)
    self.assertFalse(r.hold)

  def test_no_hold_by_the_network_with_a_target(self):
    r = Rig(NET_MIN, v=0.3)
    r.run(10, accel=-2.0, lcs=LongCtrlState.stopping, target=Target(True, TargetSource.RADAR, 1, 30.0, 0.0))
    self.assertFalse(r.hold)

  def test_the_hold_ends_when_the_planner_leaves_stopping_and_the_request_is_positive(self):
    r = self.stopping_rig()
    self.assertTrue(r.hold)
    r.run(50, accel=-2.0, lcs=LongCtrlState.stopping, v=0.0)  # long stop: the hold stays
    self.assertTrue(r.out.stop_req)
    out = r.step(accel=0.5, lcs=LongCtrlState.pid, v=0.0)  # the planner starts: its request and the law ask to move
    self.assertFalse(out.stop_req)
    self.assertFalse(r.hold)
    self.assertGreater(r.acc.law.last['aReqRaw'], RESTART_A)  # the law's; the sent one rises with aReqValue (raw_to_value)

  def test_stays_while_the_planner_is_stopping(self):
    r = self.stopping_rig()
    for _ in range(200):
      r.step(accel=0.3, lcs=LongCtrlState.stopping, v=0.0)  # the planner's request is positive but its state is stopping: held
      self.assertTrue(r.out.stop_req)

  def test_stays_while_the_planner_asks_for_a_brake(self):
    r = self.stopping_rig()
    for _ in range(200):
      r.step(accel=-0.5, lcs=LongCtrlState.pid, v=0.0)  # out of stopping, but the planner's request of -0.5 keeps the request below 0
      self.assertTrue(r.out.stop_req)
    out = r.step(accel=0.1, lcs=LongCtrlState.pid, v=0.0)  # the planner's request rises above RESTART_A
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
    # the planner starts: released
    out = r.step(accel=0.5, lcs=LongCtrlState.pid, v=0.0, lead1=True)
    self.assertFalse(out.stop_req)

  def test_a_hold_set_by_a_target_is_the_target_rule_alone(self):
    # a close standing target sets the hold as before; the planner's stopping state does not extend it
    # (with unit_stop the target must be nearer and nearly still)
    for params, d, rel in ((NET_MIN, 4.0, -0.5), (make_params(**SOFT), 5.0, -0.2)):
      close = Target(True, TargetSource.RADAR, 1, d, rel)
      r = Rig(params, v=0.5)
      r.run(10, accel=0.0, target=close, v=0.5, lead1=True)
      self.assertTrue(r.out.stop_req)
      self.assertFalse(r.hold)
      # the target pulls away: released by the target rule (raw above 0.05), while the planner says stopping (its request lets the law move)
      for _ in range(200):
        r.step(accel=0.5, lcs=LongCtrlState.stopping, v=0.0, target=Target(True, TargetSource.RADAR, 1, 12.0, 3.0), lead1=True)
      self.assertFalse(r.out.stop_req)

  def test_the_hold_without_net_stop_is_unchanged(self):
    # the same input sequences with net_stop never true and a planner request that never binds: the law's output equals that of the tuned
    # law without item 6, every field
    rng = random.Random(7)
    a, b = Rig(NET_OFF, v=1.0), Rig(NET_MIN, v=1.0)
    for i in range(3000):
      v = max(0.0, 1.5 - (i % 300) / 150.0)
      near = bool((i // 100) % 2)
      target = Target(True, TargetSource.RADAR, 1, rng.choice((4.0, 7.0, 30.0)), rng.choice((-1.0, 0.0, 2.0))) if near else NO_TARGET
      kw = dict(v=v, accel=NO_BOUND, target=target, lead1=near, lcs=LongCtrlState.pid)
      self.assertEqual(a.step(**kw), b.step(**kw))

  def test_no_deadlock_on_random_inputs(self):
    # whatever the planner does, once the planner is out of stopping with a request above -0.1 and a speed-control request above 0.05, the
    # hold is gone within one step; and with gas it is gone at once
    rng = random.Random(11)
    for trial in range(200):
      r = Rig(NET_MIN, v=0.4)
      r.run(rng.randint(1, 30), accel=rng.uniform(-3, -0.2), lcs=LongCtrlState.stopping, v=rng.uniform(0.0, 0.8))
      for _ in range(rng.randint(0, 50)):
        r.step(accel=rng.uniform(-3.0, 1.0), lcs=rng.choice((LongCtrlState.stopping, LongCtrlState.pid)), v=rng.uniform(0.0, 0.8),
               lead1=rng.random() < 0.3)
      out = r.step(accel=0.4, lcs=LongCtrlState.pid, v=0.0)
      self.assertFalse(out.stop_req, trial)
      self.assertFalse(r.hold)
      r2 = Rig(NET_MIN, v=0.4)
      r2.run(5, accel=-2.0, lcs=LongCtrlState.stopping, v=0.2)
      self.assertTrue(r2.out.stop_req)
      self.assertFalse(r2.step(accel=-2.0, lcs=LongCtrlState.stopping, v=0.2, gas=True).stop_req)

  def test_never_holds_with_the_planner_out_of_stopping_and_the_request_above_the_restart_value(self):
    self.never_holds(WATCH_OFF)
    self.never_holds(NET_MIN)

  def never_holds(self, params):
    rng = random.Random(3)
    r = Rig(params, v=0.4)
    held_by_net = 0
    for _ in range(20000):
      lcs = rng.choice((LongCtrlState.stopping, LongCtrlState.pid, LongCtrlState.pid))
      v = rng.choice((0.0, 0.2, 0.5, 0.8, 2.0))
      out = r.step(accel=rng.choice((-3.0, -1.0, -0.3, -0.05, 0.4)), lcs=lcs, v=v, lead1=rng.random() < 0.2,
                   gas=rng.random() < 0.01, long_active=rng.random() < 0.98)
      if r.hold:
        held_by_net += 1
        if r.acc.law.no_hold:  # the speed jumps in this test: hold_watch sees a car that rolls and brakes in place of StopReq
          self.assertTrue(params.hold_watch)
          self.assertLess(out.a_req_raw, 0.0)
          self.assertLessEqual(out.a_req_value, 0.0)
        else:
          self.assertTrue(out.stop_req)
        # a network hold with the planner out of stopping needs a request not above the restart value
        if lcs != LongCtrlState.stopping:
          self.assertLessEqual(r.acc.law.last['aReqRaw'] if r.acc.law.last else 0.0, 0.0 + RESTART_A + 1e-9)
    self.assertGreater(held_by_net, 100)


GO = dataclasses.replace(C4, copy_go=True)
STOPPING = dict(lcs=LongCtrlState.stopping, accel=-2.0, v=0.0)  # the planner stops the car; its request has fallen


def car_ahead(d, v=0.0, track_id=1):
  return Target(True, TargetSource.RADAR, track_id, d, v)


class TestCopyGo(unittest.TestCase):
  """copy_go: the law ends its stop hold behind a car that moves off while the planner still reports a stop"""

  def setUp(self):
    patch = mock.patch.object(L.carlog, "info")
    log = patch.start()
    self.addCleanup(patch.stop)
    self.log = lambda: [c.args[0] for c in log.call_args_list if c.args[0]["event"] == "stock-like cruise copy go"]

  def held(self, params=GO, d=4.0, **kw):
    """a car held behind a standing car at d"""
    r = Rig(params, v=0.5)
    r.run(10, target=car_ahead(d, -0.5), **{**STOPPING, "v": 0.5, "accel": -0.5, **kw})
    r.run(50, target=car_ahead(d), **{**STOPPING, **kw})
    self.assertTrue(r.out.stop_req)
    return r

  def goes(self, r, n=200, **kw):
    """steps without StopReq in a row of n steps, from the first one"""
    out = [not r.step(**{**STOPPING, "target": car_ahead(9.0, 1.0), **kw}).stop_req for _ in range(n)]
    self.assertEqual(out, sorted(out[:out.index(True)]) + sorted(out[out.index(True):], reverse=True) if any(out) else out)  # at most one attempt
    return sum(out)

  def test_off_the_planner_alone_decides(self):
    r = self.held(dataclasses.replace(C4, copy_go=False))
    self.assertEqual(self.goes(r), 0)
    self.assertIsNone(r.acc.law.go)
    self.assertIsNone(StockLikeLaw(dataclasses.replace(NET_OFF, copy_go=True)).go)  # never without the planner's bound (net_mode)

  def test_the_go_and_the_hand_over(self):
    r = self.held()
    k = next(i for i in range(100) if not r.step(target=car_ahead(6.0, 1.0), **STOPPING).stop_req)
    self.assertLess(k, 60)
    values = [r.step(target=car_ahead(6.0 + 0.02 * i, 1.0), **STOPPING).a_req_value for i in range(25)]
    self.assertGreater(values[-1], RESTART_A + 0.005)  # the planner sees this start within half a second
    self.assertTrue(r.acc.law.go.on)
    self.assertTrue(r.acc.net_stop)
    last = values[-1]
    for _ in range(100):  # the planner follows: its request is a bound again, no step
      out = r.step(target=car_ahead(7.0, 1.0), accel=NO_BOUND, v=0.0)
      self.assertLessEqual(abs(out.a_req_value - last), 0.08)
      last = out.a_req_value
    self.assertFalse(r.acc.law.go.on)
    self.assertLessEqual(max(r.step(target=car_ahead(7.0, 1.0), accel=0.1, v=0.0).a_req_value for _ in range(100)[60:]), 0.1 + 1e-9 + last)
    self.assertAlmostEqual(r.run(100, target=car_ahead(7.0, 1.0), accel=0.1, v=0.0)[-1].a_req_raw, 0.1)
    self.assertEqual([(e["ended"], e["gap"], e["v_lead"]) for e in self.log()], [("planner follows", 6.0, 1.0)])
    self.assertGreater(self.log()[0]["request"], RESTART_A)

  def test_the_start_is_the_one_of_the_law_without_the_planner(self):
    r, alone = self.held(), self.held(accel=NO_BOUND, lcs=LongCtrlState.pid)
    a, b = [], []
    for _ in range(80):
      a.append(r.step(target=car_ahead(6.0, 1.0), **STOPPING))
      b.append(alone.step(target=car_ahead(6.0, 1.0), accel=NO_BOUND, v=0.0))
    ka, kb = next(i for i, o in enumerate(a) if not o.stop_req), next(i for i, o in enumerate(b) if not o.stop_req)
    self.assertEqual(ka - kb, GO_CONFIRM_N)
    self.assertEqual([o.a_req_value for o in a[ka:ka + GO_TIMEOUT_N]], [o.a_req_value for o in b[kb:kb + GO_TIMEOUT_N]])
    self.assertGreater(a[ka + GO_TIMEOUT_N - 1].a_req_value, 0.3)

  def test_it_needs_the_request_for_five_steps(self):
    r = self.held()
    go = r.acc.law.go
    kw = dict(engaged=True, hold=True, net_stop=True, allowed=True, gas=False, gap=6.0, track_id=1, v_lead=1.0, v=0.0)
    for _ in range(20):
      self.assertFalse(any(go.update(req=0.5, **kw) for _ in range(GO_CONFIRM_N - 1)))
      self.assertFalse(go.update(req=RESTART_A, **kw))
    self.assertTrue([go.update(req=0.5, **kw) for _ in range(GO_CONFIRM_N)][-1])

  def test_no_go_behind_a_car_that_stands(self):
    for d in (6.0, 7.0, 7.5):  # the law's own request is to close up
      r = self.held(d=d)
      self.assertEqual(self.goes(r, 500, target=car_ahead(d)), 0)
      self.assertGreater(r.acc.law.shadow.req, RESTART_A)
      self.assertEqual(self.goes(r, 100, target=car_ahead(d + 0.4, 0.2)), 0)
      self.assertGreater(self.goes(r, 100, target=car_ahead(d + 0.6)), 0)  # it moved 0.6 m and stands again
    self.assertGreater(self.goes(self.held(d=6.0), 100, target=car_ahead(6.0, 0.35)), 0)

  def test_the_growth_of_the_gap_counts_for_one_target_only(self):
    for name, before, target in (("jump", 0, car_ahead(12.0)), ("jump on another track", 0, car_ahead(12.0, track_id=2)),
                                 ("another track", 0, car_ahead(6.6, track_id=2)),
                                 ("after a step without a target", 1, car_ahead(6.6))):
      with self.subTest(name):
        r = self.held(d=6.0)
        if name == "another track":  # each change is less than a jump
          self.assertEqual(self.goes(r, 10, target=car_ahead(6.3)), 0)
        r.run(before, target=NO_TARGET, **STOPPING)
        self.assertEqual(self.goes(r, 500, target=target), 0)
        self.assertGreater(r.acc.law.shadow.req, RESTART_A)
        self.assertEqual(self.goes(r, 50, target=dataclasses.replace(target, d_rel=target.d_rel + GO_JUMP_D - 0.1)), 0)
        self.assertEqual(self.goes(r, 100, target=dataclasses.replace(target, d_rel=target.d_rel + GO_JUMP_D)), GO_TIMEOUT_N)  # this one moves off

  def test_the_car_of_the_hold_is_gone(self):
    for n, goes in ((GO_LOST_N, GO_TIMEOUT_N), (GO_LOST_N + 1, 0)):
      r = self.held()
      self.assertEqual(self.goes(r, n, target=NO_TARGET), 0)
      self.assertEqual(self.goes(r, 300, target=car_ahead(14.0, 1.0)), goes)
    self.assertEqual(self.goes(r, 300, target=car_ahead(5.0, 1.0)), 0)
    r.step(target=car_ahead(4.0), accel=0.0, v=0.0)  # the planner out of its stopping state clears it, the accelerator too
    r.run(30, target=car_ahead(4.0), **STOPPING)
    self.assertEqual(self.goes(r), GO_TIMEOUT_N)
    r = self.held()
    r.run(GO_LOST_N + 1, target=NO_TARGET, **STOPPING)
    r.step(target=car_ahead(4.0), gas=True, **STOPPING)
    r.run(30, target=car_ahead(4.0), **STOPPING)
    self.assertEqual(self.goes(r), GO_TIMEOUT_N)

  def test_another_target_during_a_go(self):
    for target, ended in ((car_ahead(12.0), "another target"), (car_ahead(9.0, track_id=2), "another target"), (car_ahead(9.4, 0.25), "planner did not follow"),
                          (car_ahead(12.0, 1.0, track_id=2), "planner did not follow")):
      r = self.held()
      while not r.acc.law.go.on:
        r.step(target=car_ahead(9.0, 1.0), **STOPPING)
      r.run(10, target=car_ahead(9.0, 1.0), **STOPPING)
      r.run(200, target=target, **STOPPING)
      self.assertTrue(r.out.stop_req)
      self.assertEqual(self.log()[-1]["ended"], ended)
    self.assertEqual(len(self.log()), 4)

  def test_the_planner_never_follows_one_attempt_then_the_hold(self):
    for tune in (GO, dataclasses.replace(GO, unit_stop=True, hold_watch=True)):
      for d in (6.0, 9.0, 15.0):  # also with the car ahead farther than the law's own hold distance
        r = self.held(tune)
        self.assertEqual(self.goes(r, 1500, target=car_ahead(d, 1.0)), GO_TIMEOUT_N)
        self.assertTrue(r.out.stop_req)
        self.assertEqual((r.out.a_req_raw, r.out.a_req_value), (0.0, 0.0))
        # out of the stopping state once: a later stop may go again
        r.step(target=car_ahead(4.0), accel=0.0, v=0.0)
        r.run(30, target=car_ahead(4.0), **STOPPING)
        self.assertTrue(r.out.stop_req)
        self.assertEqual(self.goes(r), GO_TIMEOUT_N)
    self.assertEqual({e["ended"] for e in self.log()}, {"planner did not follow"})
    self.assertEqual(len(self.log()), 12)

  def test_the_accelerator_clears_the_lock(self):
    r = self.held()
    self.assertEqual(self.goes(r), GO_TIMEOUT_N)
    r.step(target=car_ahead(4.0), gas=True, **{**STOPPING, "v": 0.0})
    r.run(30, target=car_ahead(4.0), **STOPPING)
    self.assertTrue(r.out.stop_req)
    self.assertEqual(self.goes(r), GO_TIMEOUT_N)

  def test_never_from_a_hold_of_the_planner_without_a_target(self):
    r = Rig(GO, v=0.5)
    r.run(30, **{**STOPPING, "v": 0.5})
    self.assertTrue(r.hold)
    self.assertEqual(self.goes(r, 300, target=NO_TARGET), 0)
    for d, v in ((4.0, 0.0), (6.0, 1.0), (12.0, 3.0)):  # a car appears later in that stop, stands and moves off
      self.assertEqual(self.goes(r, 300, target=car_ahead(d, v)), 0)
    self.assertEqual(self.log(), [])

  def test_no_go_without_a_near_target_or_a_request(self):
    for target in (NO_TARGET, car_ahead(20.0, 2.0), car_ahead(60.0, 5.0), car_ahead(4.0)):
      self.assertEqual(self.goes(self.held(), target=target), 0)
    self.assertGreater(self.goes(self.held(), target=car_ahead(19.9, 2.0)), 0)

  def block(self, r, name):
    kw = {}
    if name == "dm":
      kw = dict(dm=True, accel=-0.5)
    elif name == "urgency":
      r.acc.urgency_ref = SimpleNamespace(urgency=0.2)
    elif name == "stale":
      r.acc.inputs.radar_frame = dataclasses.replace(r.acc.inputs.radar_frame, age_s=0.5, frames_age_s=0.5)
    elif name == "fault":
      r.acc.input_fault = True  # (the radar is fresh again: the fault stays for input_recover_s)
    elif name == "watch":
      r.acc.law.watch = mock.Mock(update=mock.Mock(return_value=True))
    return kw

  def test_blocked(self):
    for name in ("dm", "urgency", "stale", "fault", "watch"):
      with self.subTest(name):
        r = self.held()
        r.run(90, target=car_ahead(9.0, 1.0), **{**STOPPING, **self.block(r, name)})
        self.assertEqual(self.log(), [])
        self.assertFalse(r.acc.law.go.on)
        self.assertLessEqual(r.out.a_req_value, 0.0)

  def test_each_condition_ends_a_go_and_the_hold_is_back(self):
    for name in ("dm", "urgency", "stale", "fault", "target", "far", "request", "disengage", "gas"):
      with self.subTest(name):
        r = self.held()
        while not r.acc.law.go.on:
          r.step(target=car_ahead(9.0, 1.0), **STOPPING)
        r.run(20, target=car_ahead(9.0, 1.0), **STOPPING)
        kw = {"target": NO_TARGET, "far": car_ahead(25.0, 1.0), "request": car_ahead(3.0, 0.2)}
        kw = dict(target=kw[name]) if name in kw else {"disengage": dict(long_active=False), "gas": dict(gas=True)}.get(name) or self.block(r, name)
        n = len(self.log())
        out = r.run(12, **{**STOPPING, "v": 0.2, "target": car_ahead(9.0, 1.0), **kw})
        self.assertFalse(r.acc.law.go.on)
        self.assertEqual([e["ended"] for e in self.log()[n:]], [{"target": "target", "far": "target", "request": "request", "disengage": "planner follows",
                                                                 "gas": "accelerator"}.get(name, "not allowed")])
        if name in ("disengage", "gas"):
          self.assertEqual((r.out.a_req_raw, r.out.a_req_value), (0.0, 0.0))
        else:
          self.assertEqual([o.stop_req for o in out[-6:]], [True] * 6)  # (the input stage delays the law's target by 4 steps)

  def test_a_flickering_target_gets_one_second_in_all(self):
    r = self.held()
    n = sum(not r.step(target=car_ahead(9.0, 1.0) if i % 60 < 45 else NO_TARGET, **STOPPING).stop_req for i in range(3000))
    self.assertLessEqual(n, GO_TIMEOUT_N)
    self.assertGreater(len(self.log()), 1)

  def test_the_go_with_every_unit_switch(self):
    r = self.held(dataclasses.replace(GO, unit_stop=True, unit_389=True, unit_421_398=True, hold_watch=True))
    acc = r.acc
    self.assertTrue(acc.unit_target)
    while r.step(target=car_ahead(9.0, 1.0), **STOPPING).stop_req:
      self.assertFalse(acc.unit_target)  # the car ahead is far: today's content until StopReq ends
    self.assertTrue(acc.unit_target)  # the start: the unit's content
    r.run(GO_TIMEOUT_N, target=car_ahead(9.0, 1.0), **{**STOPPING, "v": 0.2})
    self.assertTrue(r.out.stop_req)
    self.assertFalse(acc.unit_target)  # held again behind a far car: today's content
    self.assertFalse(acc.law.no_hold)
    r.run(100, target=car_ahead(9.0, 1.0), **{**STOPPING, "v": 0.3})  # the car does not hold there: the watch acts, and there is no go
    self.assertTrue(acc.law.no_hold)
    self.assertLess(r.out.a_req_value, -0.3)
    self.assertFalse(acc.law.go.on)

  def test_bar_4_and_random_inputs(self):
    """the switch only acts in the planner's stopping state, from a hold that a target set, and at most 1 s for each stop"""
    rng = random.Random(5)
    for _ in range(20):
      on, off = Rig(GO), Rig(C4)
      n = 0
      for _ in range(60):
        kw = dict(v=rng.choice((0.0, 0.0, 0.0, 0.3)), lcs=rng.choice((LongCtrlState.stopping, LongCtrlState.stopping, LongCtrlState.pid)),
                  accel=rng.uniform(-1, 1), gas=rng.random() < 0.05, dm=rng.random() < 0.05,
                  target=rng.choice((NO_TARGET, car_ahead(rng.uniform(3, 25), rng.uniform(-0.3, 2.0)))))
        if kw["lcs"] == LongCtrlState.stopping:
          kw["accel"] = -abs(kw["accel"])
        for _ in range(rng.randint(1, 40)):
          a, b = on.step(**kw), off.step(**kw)
          go = on.acc.law.go
          n = n + 1 if go.on else 0 if kw["lcs"] != LongCtrlState.stopping or kw["gas"] else n
          self.assertLessEqual(n, GO_TIMEOUT_N)
          if go.on:
            self.assertFalse(kw["dm"] or kw["gas"] or not kw["target"].present or on.hold)
          elif kw["lcs"] == LongCtrlState.stopping and not kw["gas"] and a.stop_req:
            self.assertEqual((a.a_req_raw, a.a_req_value), (0.0, 0.0))
          del b


class TestScenes(unittest.TestCase):
  """scenes of the review of item 6"""

  def red_light(self, params=NET_MIN, n=100):
    """the planner stops the car at v 0.4 with no car ahead: the network's stop hold is on"""
    r = Rig(params, v=0.4)
    r.run(n, accel=-1.0, lcs=LongCtrlState.stopping, v=0.4)
    r.run(n, accel=-2.0, lcs=LongCtrlState.stopping, v=0.0)
    self.assertTrue(r.out.stop_req)
    self.assertTrue(r.hold)
    return r

  def test_a_car_that_pulls_up_and_leaves_does_not_keep_the_stop_at_the_green_light(self):
    # network hold at a red light; a car pulls up 3 m ahead (target hold of the second model too); it leaves; the light turns green
    r = self.red_light()
    near = Target(True, TargetSource.RADAR, 7, 3.0, 0.0)
    r.run(100, accel=-2.0, lcs=LongCtrlState.stopping, v=0.0, target=near, lead1=True)
    self.assertTrue(r.out.stop_req)
    self.assertTrue(r.acc.law.shadow.stopreq)  # the tuned law alone holds for the car
    r.run(100, accel=-2.0, lcs=LongCtrlState.stopping, v=0.0)  # the car left: the planner still stops
    self.assertTrue(r.out.stop_req)
    out = r.step(accel=0.5, lcs=LongCtrlState.pid, v=0.0)  # green: the planner starts
    self.assertFalse(out.stop_req)
    self.assertFalse(r.acc.law.shadow.stopreq)
    self.assertGreater(r.acc.law.last['aReqRaw'], RESTART_A)  # the law's; the sent one rises with aReqValue (raw_to_value)
    for _ in range(100):
      out = r.step(accel=0.5, lcs=LongCtrlState.pid, v=0.0)
      self.assertFalse(out.stop_req)
    self.assertGreater(out.a_req_value, 0.3)  # and the car moves off

  def test_without_the_release_of_the_second_model_the_stop_would_last(self):
    # the same scene on the tuned law alone (the second model's behaviour): its target hold stays until gas
    r = Rig(NET_OFF, v=0.0)
    near = Target(True, TargetSource.RADAR, 7, 3.0, 0.0)
    r.run(100, accel=-2.0, v=0.0, target=near, lead1=True)
    self.assertTrue(r.out.stop_req)
    r.run(200, accel=0.5, v=0.0)
    self.assertTrue(r.out.stop_req)

  def test_a_standing_car_that_is_still_there_is_not_released_toward(self):
    r = self.red_light()
    near = Target(True, TargetSource.RADAR, 7, 3.0, 0.0)
    r.run(100, accel=-2.0, lcs=LongCtrlState.stopping, v=0.0, target=near, lead1=True)
    for _ in range(200):
      out = r.step(accel=0.5, lcs=LongCtrlState.pid, v=0.0, target=near, lead1=True)  # the planner starts, the car ahead stands
      self.assertTrue(out.stop_req)
      self.assertLessEqual(out.a_req_value, 0.0)
    # it pulls away: released by the target rule
    for k in range(200):
      out = r.step(accel=0.5, lcs=LongCtrlState.pid, v=0.0, target=Target(True, TargetSource.RADAR, 7, 8.0 + 0.1 * k, 2.0), lead1=True)
    self.assertFalse(out.stop_req)

  def test_the_soft_stop_ease_is_kept_under_the_planner_bound(self):
    # the planner's request is -2.5; a standing car 7 m ahead appears; below the soft stop's speed the request is lifted to item 4's floor,
    # as in the tuned law alone (not held at the network's -2.5 and then dropped to 0 by the hold)
    from opendbc.sunnypilot.car.hyundai.stock_acc import tuning as TN
    seen = eased = 0
    for v in (2.8, 2.0, 1.4, 1.0):
      for d in (4.0, 6.0, 9.0):
        alone, item = Rig(dataclasses.replace(NET_OFF, **SOFT), v=v), Rig(make_params(**SOFT), v=v)
        item.run(5, accel=-2.5, v=v)  # no lead
        self.assertEqual(item.acc.net_bound, -2.5)
        tg = Target(True, TargetSource.RADAR, 3, d, -v)
        for r in (alone, item):
          r.step(accel=-2.5, v=v, target=tg, lead1=True)
        fl = TN.soft_stop_floor(TUNED_PARAMS, d, -v, v, V_STOPREQ)
        if fl > -math.inf:
          seen += 1
          # (the law sees the target through its input stage, so its own floor differs a little from the one of the exact values)
          self.assertGreaterEqual(item.out.a_req_raw, fl - 0.1, (v, d))
          eased += item.out.a_req_raw > -2.0
          self.assertLessEqual(item.out.a_req_raw, alone.out.a_req_raw + 1e-9)
    self.assertGreater(seen, 3)
    self.assertGreater(eased, 2)  # the network's -2.5 does not pin the request where the soft stop has eased it

  def test_engaging_while_the_planner_is_already_stopping(self):
    # openpilot engages at a stand (its LongControl goes off -> stopping): the hold is set at the first engaged step and ends at the start
    r = Rig(NET_MIN, v=0.0)
    r.run(10, accel=-1.5, lcs=LongCtrlState.stopping, v=0.0, long_active=False)
    out = r.step(accel=-1.5, lcs=LongCtrlState.stopping, v=0.0)
    self.assertTrue(out.stop_req)
    self.assertEqual((out.a_req_raw, out.a_req_value), (0.0, 0.0))
    out = r.step(accel=0.4, lcs=LongCtrlState.pid, v=0.0)
    self.assertFalse(out.stop_req)

  def test_the_end_of_a_stop_with_the_request_near_the_restart_value(self):
    # v 0.4, the planner out of stopping and its request just below / at / above RESTART_A (0.05)
    # (WATCH_OFF: the car rolls at 0.4 for 2 s in this test. With hold_watch the law brakes instead: test_stock_acc_unit_stop.py)
    for a, holds in ((-0.12, True), (0.0, True), (RESTART_A, True), (RESTART_A + 0.01, False)):
      r = self.red_light(WATCH_OFF)
      for _ in range(100):
        out = r.step(accel=a, lcs=LongCtrlState.pid, v=0.4)
      self.assertEqual(out.stop_req, holds, a)

  def test_real_car_control_objects(self):
    from opendbc.sunnypilot.car.hyundai.tests.test_stock_acc_tuned import make_car
    ci = make_car("3")
    cc = ci.CC
    acc = cc.stock_acc
    acc.inputs = SimpleNamespace(t_nanos=1_000_000_000, radar_frame=RadarFrame(t_nanos=1, age_s=0.0, cycles=1, frames_age_s=0.0),
                                 camera_frame=CamFrame())
    CC = structs.CarControl()
    CC.enabled = CC.longActive = True
    CC.actuators.accel = -1.0
    CC.actuators.longControlState = LongCtrlState.pid
    CC.hudControl.setSpeed = 25.0
    CC.hudControl.leadDistanceBars = 3
    CC_SP = structs.CarControlSP()
    CS = fake_cs()
    for status in (True, False):
      CC_SP.leadOne.status = status
      CC_SP.leadTwo.status = not status
      cc.update_lead_data(CC_SP)
      cc.frame = 0
      cc.update_stock_acc(CC, CS)
      self.assertFalse(acc.faulted, acc.fault_reason)
      self.assertEqual(acc.net_bound, -1.0)  # the real reader's request is the bound, with or without a lead
    # the planner's stopping state, as a real enum
    CC_SP.leadOne.status = CC_SP.leadTwo.status = False
    cc.update_lead_data(CC_SP)
    CC.actuators.longControlState = LongCtrlState.stopping
    CS = fake_cs(v=0.0)
    cc.frame = 0
    for _ in range(3):
      cc.update_stock_acc(CC, CS)
    self.assertTrue(acc.net_stop)
    self.assertTrue(acc.output.stop_req)


class TestJerkFields(unittest.TestCase):
  def test_the_sent_step_is_inside_the_sent_jerk_fields_also_where_the_two_ramps_merge(self):
    # every frame of random drives: a fall is at most JerkLowerLimit x dt, a rise at most JerkUpperLimit x dt (rises from 0 or above may be
    # the S curve's own step, at most 1 m/s^3). The tuned law alone is the reference: the item adds no violation of its own
    def violations(params, seed):
      steps = random_drive(random.Random(seed), 6000)
      r = Rig(params, v=steps[0]["v"])
      prev = 0.0
      bad = n = 0
      for kw in steps:
        o = r.step(**kw)
        if kw["gas"] or not kw["long_active"] or o.stop_req:
          prev = o.a_req_value
          continue
        d = o.a_req_value - prev
        lim = o.jerk_lower * DT if d < 0 else (o.jerk_upper * DT if prev < -0.0101 else max(o.jerk_upper, 1.0) * DT)
        n += 1
        if abs(d) > lim + 0.0101:
          bad += 1
        prev = o.a_req_value
      return bad, n
    for seed in range(8):
      alone, n = violations(NET_OFF, seed)
      item, _ = violations(make_params(net_stop_hold=False), seed)
      self.assertLessEqual(item, alone, seed)


def random_drive(rng, n):
  """a list of per-step inputs: speed (open loop), the planner's request and state, the comma leads, the controller's target, set speed"""
  steps = []
  v = rng.choice((0.0, 3.0, 12.0, 25.0))
  acc_net = 0.0
  lcs = LongCtrlState.pid
  lead1 = False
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
      rng.random()  # not used: keeps the random sequence of these tests
    if rng.random() < 0.4:
      target = Target(True, TargetSource.RADAR, rng.randint(1, 5), rng.uniform(4.0, 80.0), rng.uniform(-6.0, 3.0)) if rng.random() < 0.5 else NO_TARGET
    if rng.random() < 0.1:
      set_speed = rng.choice((8.0, 15.0, 25.0, 33.0))
    gas = rng.random() < 0.03
    long_active = rng.random() > 0.03
    for _ in range(seg):
      v = min(max(v + dv * DT, 0.0), 38.0)
      lcs = LongCtrlState.stopping if v < 0.3 and acc_net < 0.0 and rng.random() < 0.97 else LongCtrlState.pid
      steps.append(dict(accel=acc_net, v=v, lcs=lcs, lead1=lead1, target=target, set_speed=set_speed, gas=gas,
                        long_active=long_active))
  return steps[:n]


class TestNeverWeaker(unittest.TestCase):
  def run_pair(self, params_with, seed, n=6000):
    """The tuned law without item 6 (NET_OFF) and with it, the same random inputs. At every step both outputs are compared:
      - gas or no long control: both are 0;
      - the law alone holds (StopReq): the item holds too (a hold is kept, never dropped), except after the one named exception;
      - the item holds and the law alone does not: not compared (the car's hold at a stop, aReq 0, is not a request); the same while hold_watch
        brakes in place of a hold that failed (the speed jumps in these drives): then the request must be a brake;
      - else aReqRaw and aReqValue with the item are not above the law alone's.
    The named exception: on the step where the network's stop hold ends (the planner left stopping and the request is above 0.05) the
    item also drops a target hold that it set while the network held (a car pulled up and left); the law alone keeps that hold until
    gas. Nothing is compared from there until the law alone ends its hold."""
    rng = random.Random(seed)
    steps = random_drive(rng, n)
    a, b = Rig(NET_OFF, v=steps[0]["v"]), Rig(params_with, v=steps[0]["v"])
    lowered = held = compared = exempt_steps = 0
    exempt = False
    for i, kw in enumerate(steps):
      was = b.hold
      oa, ob = a.step(**kw), b.step(**kw)
      if kw["gas"] or not kw["long_active"]:
        self.assertEqual((ob.a_req_raw, ob.a_req_value), (0.0, 0.0))
        exempt = False
        continue
      if was and not b.hold and oa.stop_req:
        exempt = True
      if not oa.stop_req:
        exempt = False
      if exempt:
        exempt_steps += 1
        continue
      if oa.stop_req:
        held += 1
        self.assertTrue(ob.stop_req or b.acc.law.no_hold, (seed, i, kw, oa, ob))
      if b.acc.law.no_hold:
        self.assertTrue(params_with.hold_watch)
        self.assertLess(ob.a_req_raw, 0.0, (seed, i, kw, oa, ob))
        self.assertLessEqual(ob.a_req_value, 0.0, (seed, i, kw, oa, ob))
        continue
      if oa.stop_req:
        continue
      if ob.stop_req:
        held += 1
        continue
      compared += 1
      if ob.a_req_value < oa.a_req_value - 1e-9:
        lowered += 1
      self.assertLessEqual(ob.a_req_raw, oa.a_req_raw + 1e-9, (seed, i, kw, oa, ob))
      self.assertLessEqual(ob.a_req_value, oa.a_req_value + 1e-9, (seed, i, kw, oa, ob))
    return compared, lowered, held

  def test_never_weaker_over_random_drives_minimum(self):
    # the minimum alone (no stop hold): every step of 12 random drives of 2 minutes
    total = 0
    plain = make_params(net_stop_hold=False)
    for seed in range(12):
      compared, lowered, held = self.run_pair(plain, seed)
      total += lowered
    self.assertGreater(total, 5000)  # the item acts in the drives (so the property is not empty)

  def test_never_weaker_over_random_drives_with_the_stop_hold(self):
    # controller 4's item 6 as installed (minimum and stop hold)
    for params in (NET_MIN, WATCH_OFF):
      lowered = held = 0
      for seed in range(300, 316):
        r = self.run_pair(params, seed)
        lowered += r[1]
        held += r[2]
      self.assertGreater(lowered, 2000)
      self.assertGreater(held, 500)  # the drives do hold at a stop

  def test_the_item_without_a_bound_is_the_tuned_law_exactly(self):
    # while the planner's request never binds (above accel_max) and the planner never stops, the output is the tuned law's, every field
    for seed in range(4):
      steps = random_drive(random.Random(seed), 4000)
      a, b = Rig(NET_OFF, v=steps[0]["v"]), Rig(NET_MIN, v=steps[0]["v"])
      for kw in steps:
        kw = dict(kw, accel=NO_BOUND, lcs=LongCtrlState.pid)
        self.assertEqual(a.step(**kw), b.step(**kw))

  def test_mode_0_is_byte_identical_to_the_law_without_the_item(self):
    # NET_OFF, the other net field on: the law's outputs are those of the same params with the item's field at its default
    plain = dataclasses.replace(TUNED_PARAMS, net_mode=0)
    other = dataclasses.replace(plain, net_stop_hold=True)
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
      self.assertEqual(copy.acc.net_bound, math.inf)
      self.assertFalse(copy.acc.net_stop)

  def test_law_with_net_stop_false_equals_the_law_without_the_argument(self):
    rng = random.Random(9)
    l1, l2 = StockLikeLaw(TUNED_PARAMS), StockLikeLaw(TUNED_PARAMS)
    from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import Cruise, Ego
    for i in range(3000):
      tgt = Target(True, TargetSource.RADAR, 1, rng.uniform(3, 50), rng.uniform(-3, 3)) if rng.random() < 0.5 else NO_TARGET
      v = rng.uniform(0.0, 3.0)
      ego = Ego(v_ego=v, v_wheels_rear=v, v_cluster_mph=v * 2.24)
      cr = Cruise(enabled=True, gap=3, main_on=True, set_speed_mph=45.0)
      self.assertEqual(l1.update(i * DT, tgt, ego, cr, 1.0), l2.update(i * DT, tgt, ego, cr, 1.0, net_stop=False))


if __name__ == "__main__":
  unittest.main()
