"""
Tests of the three-way switch (HyundaiStockLikeAcc 0 / 1 / 2), the parameter set of the tuned controller (controller 3) and its live
tuning (HyundaiStockAccTune). The frozen copy (controller 2) is pinned by test_stock_acc_freeze.py.
"""
import dataclasses
import json
import unittest
from unittest import mock

import numpy as np

from opendbc.car import gen_empty_fingerprint
from opendbc.car.car_helpers import interfaces
from opendbc.car.hyundai.values import CAR
from opendbc.sunnypilot.car.hyundai.stock_acc import get_live_tune, stock_like_acc_enabled, stock_like_acc_mode, stock_like_acc_tuned
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNABLE, TUNED_PARAMS, StockAccParams, apply_live_tune
from opendbc.sunnypilot.car.hyundai.tests import test_stock_acc_freeze as freeze
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP, RadarType
from opendbc.sunnypilot.car.interfaces import setup_interfaces

PALISADE = CAR.HYUNDAI_PALISADE_2023


def make_car(mode, tune=None, alpha_long=True, radar_tracks=RadarType.FULL_RADAR, radar_frames=True):
  fp = gen_empty_fingerprint()
  if radar_frames:
    fp[0].update(dict.fromkeys(range(0x210, 0x220), 32))
  fp[2][0x50] = 16
  CarInterface = interfaces[PALISADE]
  CP = CarInterface.get_params(PALISADE, fp, [], alpha_long, False, False)
  CP_SP = CarInterface.get_params_sp(CP, PALISADE, fp, [], alpha_long, False, False)
  params = [{"RadarTracks": str(radar_tracks)}, {"HyundaiStockLikeAcc": mode}]
  if tune is not None:
    params.append({"HyundaiStockAccTune": tune})
  setup_interfaces(CarInterface, CP, CP_SP, params, None, None)
  return CarInterface(CP, CP_SP)


class TestSwitch(unittest.TestCase):
  def test_mode_of_a_param_value(self):
    for value, mode in (("0", 0), ("1", 1), ("2", 2), (0, 0), (1, 1), (2, 2), (False, 0), (True, 1), (b"1", 1), (b"2", 2), (None, 0),
                        ("", 0), ("x", 0), ("3", 0), ("-1", 0), (3, 0), (1.0, 1), ("1.5", 0)):
      with self.subTest(value=value):
        self.assertEqual(stock_like_acc_mode(value), mode)

  def test_flags(self):
    for value, copy, tuned in (("0", False, False), ("1", True, False), ("2", True, True), ("7", False, False)):
      with self.subTest(value=value):
        ci = make_car(value)
        self.assertEqual(stock_like_acc_enabled(ci.CP, ci.CP_SP), copy)
        self.assertEqual(stock_like_acc_tuned(ci.CP, ci.CP_SP), tuned)
        self.assertEqual(ci.CC.stock_acc is not None, copy)
        self.assertEqual(bool(ci.CP_SP.flags & HyundaiFlagsSP.STOCK_LIKE_ACC_TUNED), tuned)
        if copy:
          self.assertEqual(ci.CC.stock_acc.params, TUNED_PARAMS if tuned else DEFAULT_PARAMS)

  def test_the_same_conditions_for_both_modes(self):
    for mode in ("1", "2"):
      for kw in (dict(alpha_long=False), dict(radar_tracks=RadarType.LEAD_ONLY), dict(radar_tracks=RadarType.OFF), dict(radar_frames=False)):
        with self.subTest(mode=mode, **kw):
          ci = make_car(mode, **kw)
          self.assertFalse(stock_like_acc_enabled(ci.CP, ci.CP_SP))
          self.assertFalse(stock_like_acc_tuned(ci.CP, ci.CP_SP))
          self.assertIsNone(ci.CC.stock_acc)

  def test_a_stored_bool_one_is_the_copy(self):
    # the param was a bool ("1" / "0" in the file); read as an int it is the same text
    ci = make_car(str(int(True)))
    self.assertTrue(stock_like_acc_enabled(ci.CP, ci.CP_SP))
    self.assertFalse(stock_like_acc_tuned(ci.CP, ci.CP_SP))

  def test_the_copy_never_gets_the_live_tuning(self):
    ci = make_car("1", tune='{"accel_max": 1.0}')
    self.assertIsNone(get_live_tune())
    self.assertEqual(ci.CC.stock_acc.params, DEFAULT_PARAMS)
    ci = make_car("0", tune='{"accel_max": 1.0}')
    self.assertIsNone(get_live_tune())
    ci = make_car("2", tune='{"accel_max": 1.0}')
    self.assertEqual(get_live_tune(), '{"accel_max": 1.0}')
    self.assertEqual(ci.CC.stock_acc.params.accel_max, 1.0)
    make_car("1", tune='{"accel_max": 1.0}')
    self.assertIsNone(get_live_tune())  # the next start cannot inherit it

  def test_the_copy_reads_no_tune_param(self):
    with mock.patch("opendbc.sunnypilot.car.hyundai.stock_acc.controller.get_live_tune", side_effect=AssertionError("read")):
      ci = make_car("1", tune='{"accel_max": 1.0}')
    self.assertEqual(ci.CC.stock_acc.params, DEFAULT_PARAMS)

  def test_start_log_names_the_controller_and_its_set(self):
    with self.assertLogs("carlog", "INFO") as cm:
      make_car("1")
      make_car("2", tune='{"accel_max": 1.0}')
    starts = [r.msg for r in cm.records if isinstance(r.msg, dict) and r.msg.get("event") == "stock-like cruise start"]
    self.assertEqual([s["controller"] for s in starts], ["copy", "tuned"])
    self.assertEqual(starts[0]["params"], dataclasses.asdict(DEFAULT_PARAMS))
    self.assertEqual(starts[1]["params"], dataclasses.asdict(apply_live_tune(TUNED_PARAMS, '{"accel_max": 1.0}')))
    self.assertEqual(starts[1]["params"]["accel_max"], 1.0)


class TestTunedSet(unittest.TestCase):
  def test_tuned_equals_the_copy_in_this_commit(self):
    self.assertEqual(TUNED_PARAMS, DEFAULT_PARAMS)

  def test_controller_3_sends_the_bytes_of_the_copy_while_its_set_is_the_copy_set(self):
    # the freeze test's windows, with the tuned controller: same cruise frames, targets and state as the stored copy
    data = np.load(freeze.INPUTS)
    expected = np.load(freeze.EXPECTED)
    with mock.patch.object(freeze, "make_car", lambda: make_car("2")):
      for name in freeze.WINDOWS:
        out = freeze.pack_output(freeze.run_window(freeze.window_steps(data, name)))
        for key, arr in out.items():
          self.assertTrue(np.array_equal(arr, expected[f"{name}_{key}"], equal_nan=True), f"{name}.{key}")


class TestLiveTune(unittest.TestCase):
  def tune(self, obj_or_text):
    text = obj_or_text if isinstance(obj_or_text, (str, bytes)) or obj_or_text is None else json.dumps(obj_or_text)
    return apply_live_tune(TUNED_PARAMS, text)

  def errors(self, text):
    with self.assertLogs("carlog", "ERROR") as cm:
      out = apply_live_tune(TUNED_PARAMS, text)
    return out, [r.msg for r in cm.records]

  def test_empty_means_the_built_in_set(self):
    for text in (None, "", "  ", b"", "{}", b"{}"):
      with self.subTest(text=text), self.assertNoLogs("carlog", "ERROR"):
        self.assertEqual(apply_live_tune(TUNED_PARAMS, text), TUNED_PARAMS)

  def test_valid_keys_replace_fields(self):
    out = self.tune({"speed_profile": "B", "accel_max": 1.5, "accel_min": -2, "hold_without_target": False, "camera_stale_s": 0.5,
                     "gap3_profile": "rise", "cluster_from_selector": False, "jerk_max": 8, "comfort_max": 1.0})
    self.assertEqual((out.speed_profile, out.accel_max, out.accel_min, out.hold_without_target, out.camera_stale_s, out.gap3_profile,
                      out.cluster_from_selector, out.jerk_max, out.comfort_max), ("B", 1.5, -2.0, False, 0.5, "rise", False, 8.0, 1.0))
    self.assertIsInstance(out.accel_min, float)
    self.assertEqual(self.tune(b'{"speed_profile": "B"}').speed_profile, "B")
    # the other fields stay
    self.assertEqual(dataclasses.replace(out, speed_profile="A", accel_max=2.0, accel_min=-3.5, hold_without_target=True, camera_stale_s=0.3,
                                         gap3_profile="auto", cluster_from_selector=True, jerk_max=12.7, comfort_max=1.26), TUNED_PARAMS)

  def test_bad_keys_are_ignored_with_one_error_line_each(self):
    cases = {
      "unknown": ({"nope": 1}, "nope"),
      "not tunable": ({"radar_stale_s": 5.0}, "radar_stale_s"),
      "not tunable 2": ({"radar_fault_s": 9.0}, "radar_fault_s"),
      "not tunable 3": ({"radar_empty_fault_s": 1.0}, "radar_empty_fault_s"),
      "wrong type": ({"accel_max": "1.0"}, "accel_max"),
      "bool for a number": ({"accel_max": True}, "accel_max"),
      "null": ({"accel_max": None}, "accel_max"),
      "number for a bool": ({"hold_without_target": 1}, "hold_without_target"),
      "number for a choice": ({"speed_profile": 1}, "speed_profile"),
      "list for a choice": ({"speed_profile": ["A"]}, "speed_profile"),
      "unknown choice": ({"gap3_profile": "x"}, "gap3_profile"),
      "too high": ({"accel_max": 2.5}, "accel_max"),
      "too low": ({"accel_min": -4.0}, "accel_min"),
      "positive minimum": ({"accel_min": 0.5}, "accel_min"),
      "jerk too high": ({"jerk_max": 13.0}, "jerk_max"),
      "stale limit": ({"camera_stale_s": 30.0}, "camera_stale_s"),
    }
    for name, (obj, key) in cases.items():
      with self.subTest(name):
        out, lines = self.errors(json.dumps(obj))
        self.assertEqual(out, TUNED_PARAMS)
        self.assertEqual(len(lines), 1, lines)
        self.assertEqual(lines[0]["key"], key)

  def test_a_good_key_survives_bad_neighbours(self):
    out, lines = self.errors('{"accel_max": 9, "speed_profile": "B", "nope": 1, "accel_min": "x"}')
    self.assertEqual(out.speed_profile, "B")
    self.assertEqual(out.accel_max, TUNED_PARAMS.accel_max)
    self.assertEqual(out.accel_min, TUNED_PARAMS.accel_min)
    self.assertEqual(sorted(line["key"] for line in lines), ["accel_max", "accel_min", "nope"])

  def test_not_finite_numbers(self):
    for text in ('{"accel_max": NaN}', '{"accel_max": Infinity}', '{"accel_min": -Infinity}', '{"accel_max": 1e999}'):
      with self.subTest(text=text):
        out, lines = self.errors(text)
        self.assertEqual(out, TUNED_PARAMS)
        self.assertEqual(len(lines), 1, lines)

  def test_broken_text(self):
    for text in ("{", "not json", "[1, 2]", "3", '"x"', "null", b"\xff\xfe", '{"a": 1,}'):
      with self.subTest(text=text):
        out, lines = self.errors(text)
        self.assertEqual(out, TUNED_PARAMS)
        self.assertEqual(len(lines), 1, lines)
        self.assertEqual(lines[0]["key"], "<json>")

  def test_every_tunable_is_a_field_and_the_default_is_in_range(self):
    names = {f.name for f in dataclasses.fields(StockAccParams)}
    for key, check in TUNABLE.items():
      with self.subTest(key=key):
        self.assertIn(key, names)
        self.assertEqual(check(getattr(DEFAULT_PARAMS, key)), getattr(DEFAULT_PARAMS, key))
        self.assertEqual(check(getattr(TUNED_PARAMS, key)), getattr(TUNED_PARAMS, key))
    for key in ("radar_stale_s", "radar_fault_s", "input_recover_s", "radar_empty_fault_s", "radar_empty_cam_max_lat_m",
                "radar_empty_cam_max_dist_m"):
      self.assertNotIn(key, TUNABLE)

  def test_the_car_never_faults_on_a_bad_tune(self):
    for text in ('{"accel_max": 99, "x": 1}', "{", '{"accel_max": NaN}', "[]", '{"speed_profile": "Z"}'):
      with self.subTest(text=text):
        data = np.load(freeze.INPUTS)
        with mock.patch.object(freeze, "make_car", lambda t=text: make_car("2", tune=t)):
          steps = freeze.window_steps(data, "follow")[:300]
          res = freeze.run_window(steps)
        self.assertEqual(res["states"][:, freeze.STATE_COLS.index("faulted")].max(), 0.0)
        self.assertGreater(len(res["scc"]), 100)

  def test_a_tune_changes_the_frames_of_the_tuned_controller_only(self):
    data = np.load(freeze.INPUTS)
    steps = freeze.window_steps(data, "follow")
    tuned_text = '{"accel_max": 0.2}'
    outs = {}
    for mode, tune in (("1", tuned_text), ("2", tuned_text), ("2", None)):
      with mock.patch.object(freeze, "make_car", lambda m=mode, t=tune: make_car(m, tune=t)):
        outs[(mode, tune)] = freeze.run_window(steps)
    copy, tuned, plain = outs[("1", tuned_text)], outs[("2", tuned_text)], outs[("2", None)]
    col = freeze.STATE_COLS.index("a_req_value")
    self.assertTrue(np.array_equal(copy["states"], plain["states"]))
    self.assertEqual(copy["scc"], plain["scc"])
    self.assertLessEqual(tuned["states"][:, col].max(), 0.2 + 1e-9)
    self.assertGreater(copy["states"][:, col].max(), 0.2)


if __name__ == "__main__":
  unittest.main()
