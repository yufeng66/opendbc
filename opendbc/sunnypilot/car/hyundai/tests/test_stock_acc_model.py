"""
Tests of controller 4 (HyundaiStockLikeAcc = 3): the tuned controller with net_mode 2, so that it sends the lower of its own request and
the planner's request (CarControl.actuators.accel). In this mode the planner's request is the driving model's own request (the planner
side is tested in openpilot/selfdrive/controls/tests/test_longitudinal_planner_stock_acc.py). Controllers 1 and 2 stay as they are; the
retired value 2 reads as 0 (openpilot's own cruise).
"""
import dataclasses
import unittest
from unittest import mock

import numpy as np

from opendbc.car import structs
from opendbc.sunnypilot.car.hyundai.stock_acc import get_live_tune, stock_like_acc_enabled, stock_like_acc_model
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNED_PARAMS
from opendbc.sunnypilot.car.hyundai.tests import test_stock_acc_freeze as freeze
from opendbc.sunnypilot.car.hyundai.tests.test_stock_acc_net import LEAD, NET_OFF, Rig
from opendbc.sunnypilot.car.hyundai.tests.test_stock_acc_tuned import make_car
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP, RadarType

LongCtrlState = structs.CarControl.Actuators.LongControlState
MODEL_PARAMS = dataclasses.replace(TUNED_PARAMS, urgent=True)  # controller 4 starts with urgent braking on (item 8)
DEVICE_TUNE = '{"net_mode": 2}'  # the live tune stored on the car since controller 4 was installed (net_mode is not tunable any more)


class TestSwitchAndFlags(unittest.TestCase):
  def test_flag_bit_is_new_and_stays_out_of_the_safety_param(self):
    bit = HyundaiFlagsSP.STOCK_LIKE_ACC_MODEL.value
    self.assertEqual(bit, 2 ** 28)
    others = [f.value for f in HyundaiFlagsSP if f is not HyundaiFlagsSP.STOCK_LIKE_ACC_MODEL]
    self.assertFalse(any(v & bit for v in others))
    self.assertLess(bit, 2 ** 32)  # CarParamsSP.flags is a UInt32

  def test_flags_of_each_value(self):
    # the retired value 2 sets no flag: openpilot's own cruise, as 0
    for value, copy, model in (("0", False, False), ("1", True, False), ("2", False, False), ("3", True, True), ("4", False, False),
                               ("junk", False, False)):
      with self.subTest(value=value):
        ci = make_car(value, tune=DEVICE_TUNE)
        self.assertEqual((stock_like_acc_enabled(ci.CP, ci.CP_SP), stock_like_acc_model(ci.CP, ci.CP_SP)), (copy, model))
        self.assertEqual(bool(ci.CP_SP.flags & HyundaiFlagsSP.STOCK_LIKE_ACC), copy)
        self.assertEqual(bool(ci.CP_SP.flags & HyundaiFlagsSP.STOCK_LIKE_ACC_MODEL), model)
        self.assertFalse(ci.CP_SP.flags & 2 ** 29)
        self.assertEqual(ci.CC.stock_acc is not None, copy)

  def test_the_flag_alone_is_not_controller_4(self):
    # without the mode's own flag (STOCK_LIKE_ACC) the model flag means nothing
    ci = make_car("0")
    ci.CP_SP.flags |= HyundaiFlagsSP.STOCK_LIKE_ACC_MODEL.value
    self.assertFalse(stock_like_acc_model(ci.CP, ci.CP_SP))

  def test_not_another_brand(self):
    ci = make_car("3")
    ci.CP.brand = "toyota"
    self.assertFalse(stock_like_acc_model(ci.CP, ci.CP_SP))

  def test_the_conditions_of_the_mode_apply(self):
    for kw in (dict(alpha_long=False), dict(radar_tracks=RadarType.LEAD_ONLY), dict(radar_tracks=RadarType.OFF), dict(radar_frames=False)):
      with self.subTest(**kw):
        ci = make_car("3", **kw)
        self.assertFalse(stock_like_acc_model(ci.CP, ci.CP_SP))
        self.assertFalse(ci.CP_SP.flags & HyundaiFlagsSP.STOCK_LIKE_ACC_MODEL)
        self.assertIsNone(ci.CC.stock_acc)

  def test_mode_1_is_unchanged_and_mode_2_is_retired(self):
    self.assertEqual(make_car("1").CC.stock_acc.params, DEFAULT_PARAMS)
    self.assertEqual(make_car("1", tune=DEVICE_TUNE).CC.stock_acc.params, DEFAULT_PARAMS)
    for tune in (None, DEVICE_TUNE, '{"net_mode": 1}'):
      ci = make_car("2", tune=tune)
      self.assertIsNone(ci.CC.stock_acc)
      self.assertIsNone(get_live_tune())


class TestParams(unittest.TestCase):
  def test_params_are_the_tuned_set_with_net_mode_2(self):
    self.assertEqual(TUNED_PARAMS.net_mode, 2)
    ci = make_car("3")
    self.assertEqual(ci.CC.stock_acc.params, MODEL_PARAMS)
    self.assertEqual(ci.CC.stock_acc.params.net_mode, 2)
    self.assertTrue(ci.CC.stock_acc.params.net_stop_hold)
    self.assertEqual(ci.CC.stock_acc.params.net_stop_hold, TUNED_PARAMS.net_stop_hold)

  def test_net_mode_is_2_whatever_the_tune_says(self):
    for tune in ('{"net_mode": 0}', '{"net_mode": 1}', '{"net_mode": 2}', '{"net_mode": 5}', 'not json', '{"net_mode": 0, "net_stop_hold": false}'):
      with self.subTest(tune=tune):
        ci = make_car("3", tune=tune)
        self.assertEqual(ci.CC.stock_acc.params.net_mode, 2)

  def test_the_tune_acts_otherwise(self):
    ci = make_car("3", tune='{"accel_max": 1.0, "net_mode": 0, "net_stop_hold": false}')
    self.assertEqual(get_live_tune(), '{"accel_max": 1.0, "net_mode": 0, "net_stop_hold": false}')
    p = ci.CC.stock_acc.params
    self.assertEqual((p.accel_max, p.net_mode, p.net_stop_hold), (1.0, 2, False))  # net_stop_hold is the tune's own business
    self.assertEqual(dataclasses.replace(p, accel_max=TUNED_PARAMS.accel_max, net_stop_hold=True), MODEL_PARAMS)

  def test_no_tune_is_the_tuned_set(self):
    self.assertEqual(make_car("3", tune=None).CC.stock_acc.params, MODEL_PARAMS)
    self.assertEqual(make_car("3", tune="").CC.stock_acc.params, MODEL_PARAMS)

  def test_the_copy_and_the_off_mode_never_get_the_tune_after_mode_3(self):
    make_car("3", tune='{"accel_max": 1.0}')
    make_car("1", tune='{"accel_max": 1.0}')
    self.assertIsNone(get_live_tune())

  def test_the_stored_device_tune_is_ignored_with_one_line_and_no_fault(self):
    # the exact text stored on the car: one error line that names the key, the built-in set, and the car drives a window without a fault
    with self.assertLogs("carlog", "INFO") as cm:
      ci = make_car("3", tune=DEVICE_TUNE)
    ignored = [r.msg for r in cm.records if isinstance(r.msg, dict) and r.msg.get("event") == "stock-like cruise tune ignored"]
    self.assertEqual(ignored, [{"event": "stock-like cruise tune ignored", "key": "net_mode", "reason": "not tunable"}])
    starts = [r.msg for r in cm.records if isinstance(r.msg, dict) and r.msg.get("event") == "stock-like cruise start"]
    self.assertEqual([s["controller"] for s in starts], ["tuned+model"])
    self.assertEqual(starts[0]["params"]["net_mode"], 2)
    self.assertEqual(get_live_tune(), DEVICE_TUNE)
    self.assertEqual(ci.CC.stock_acc.params, MODEL_PARAMS)
    self.assertFalse(ci.CC.stock_acc.faulted)
    data = np.load(freeze.INPUTS)
    with mock.patch.object(freeze, "make_car", lambda: make_car("3", tune=DEVICE_TUNE)):
      res = freeze.run_window(freeze.window_steps(data, "follow")[:300])
    self.assertEqual(res["states"][:, freeze.STATE_COLS.index("faulted")].max(), 0.0)
    self.assertGreater(len(res["scc"]), 100)

  def test_a_key_that_is_ignored_does_not_drop_the_other_keys(self):
    for text in ('{"net_mode": 2, "accel_max": 1.0, "urgent": false}', '{"accel_max": 1.0, "net_mode": 1, "net_on_a": -0.5, "urgent": false}',
                 '{"net_lead_gate": false, "accel_max": 1.0, "net_off_a": 0.0, "urgent": false}'):
      with self.subTest(text=text):
        p = make_car("3", tune=text).CC.stock_acc.params
        self.assertEqual(p, dataclasses.replace(MODEL_PARAMS, accel_max=1.0, urgent=False))

  def test_start_log_names_the_copy_as_before_and_mode_2_starts_nothing(self):
    with self.assertLogs("carlog", "INFO") as cm:
      make_car("1")
      make_car("2")
    starts = [r.msg["controller"] for r in cm.records if isinstance(r.msg, dict) and r.msg.get("event") == "stock-like cruise start"]
    self.assertEqual(starts, ["copy"])


class TestRequest(unittest.TestCase):
  """Controller 4 sends the lower of the tuned law's own request and the planner's (the model's) request."""

  def test_the_lower_of_the_tuned_law_and_the_planner(self):
    # (raw_to_value off: the law's aReqRaw is compared, not the one lowered to aReqValue)
    r4 = Rig(make_car("3", tune='{"net_mode": 0, "raw_to_value": false}').CC.stock_acc.params)
    self.assertEqual(r4.acc.params.net_mode, 2)
    r3 = Rig(dataclasses.replace(NET_OFF, raw_to_value=False))  # the tuned law's own request (item 6 off)
    for v, setv, a in ((20.0, 30.0, 1.0), (20.0, 30.0, -1.0), (20.0, 30.0, 1.9), (20.0, 30.0, 0.0), (15.0, 15.0, 0.3), (25.0, 20.0, -0.3),
                       (3.0, 30.0, -2.0)):
      with self.subTest(a=a, v=v):
        for _ in range(60):
          out4 = r4.step(accel=a, v=v, set_speed=setv)
          out3 = r3.step(accel=a, v=v, set_speed=setv)
          self.assertEqual(r4.acc.net_bound, a)
          self.assertEqual(out4.a_req_raw, min(out3.a_req_raw, a))

  def test_the_plain_minimum_whatever_a_lead_does(self):
    r4 = Rig(MODEL_PARAMS)
    r3 = Rig(NET_OFF)
    for a in (-0.2, -1.0, 0.5):
      out4 = r4.step(accel=a, lead1=True, target=LEAD, v=20.0, set_speed=30.0)
      out3 = r3.step(accel=a, lead1=True, target=LEAD, v=20.0, set_speed=30.0)
      self.assertEqual(r4.acc.net_bound, a)  # no lead gate: a bound at any depth
      self.assertLessEqual(out4.a_req_raw, out3.a_req_raw + 1e-9)

  def test_a_model_request_above_the_tuned_law_changes_nothing(self):
    r4 = Rig(MODEL_PARAMS)
    r3 = Rig(NET_OFF)
    for _ in range(80):
      out4 = r4.step(accel=1.9, v=20.0, set_speed=30.0)
      out3 = r3.step(accel=1.9, v=20.0, set_speed=30.0)
      self.assertEqual(out4.a_req_raw, out3.a_req_raw)
      self.assertEqual(out4.a_req_value, out3.a_req_value)

  def test_the_stop_hold_follows_the_planner_stopping_state(self):
    r4 = Rig(MODEL_PARAMS, v=0.1)
    r4.run(10, accel=-0.5, lcs=LongCtrlState.stopping, v=0.1)
    self.assertTrue(r4.acc.net_stop)
    self.assertTrue(r4.out.stop_req)

  def test_the_forced_slow_down_still_bounds_the_request(self):
    r4 = Rig(MODEL_PARAMS)
    r4.run(60, accel=-1.0, v=20.0, set_speed=30.0, dm=True)
    self.assertLessEqual(r4.out.a_req_raw, -1.0 + 1e-9)


if __name__ == "__main__":
  unittest.main()
