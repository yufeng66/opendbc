"""
Tests of the three-way switch (HyundaiStockLikeAcc 0 / 1 / 3; the retired 2 reads as 0), the parameter set of the tuned controller
(controller 4) and its live tuning (HyundaiStockAccTune). The frozen copy (controller 2) is pinned by test_stock_acc_freeze.py.
"""
import dataclasses
import json
import unittest
from unittest import mock

import numpy as np

from opendbc.car import gen_empty_fingerprint
from opendbc.car.car_helpers import interfaces
from opendbc.car.hyundai.values import CAR
from opendbc.sunnypilot.car.hyundai.stock_acc import params as stock_params
from opendbc.sunnypilot.car.hyundai.stock_acc import USER_SETTING_PARAMS, get_live_tune, get_user_settings, stock_like_acc_enabled, \
                                                    stock_like_acc_mode, stock_like_acc_model
from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import Cruise, Ego
from opendbc.sunnypilot.car.hyundai.stock_acc.law import StockLikeLaw, gap_policy, gap_policy_mix
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, IDENTITY_GAP_MIX, TUNABLE, TUNED_PARAMS, apply_live_tune, \
                                                           planner_switches_from_tune
from opendbc.sunnypilot.car.hyundai.stock_acc.target import Target, TargetSource
from opendbc.sunnypilot.car.hyundai.tests import test_stock_acc_freeze as freeze
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP, RadarType
from opendbc.sunnypilot.car.interfaces import setup_interfaces

PALISADE = CAR.HYUNDAI_PALISADE_2023
C4 = dataclasses.replace(TUNED_PARAMS, urgent=True)  # controller 4 as it starts without a tune (urgent braking on, controller.py)


def make_car(mode, tune=None, alpha_long=True, radar_tracks=RadarType.FULL_RADAR, radar_frames=True, settings=None):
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
  params.extend({USER_SETTING_PARAMS[key]: value} for key, value in (settings or {}).items())
  setup_interfaces(CarInterface, CP, CP_SP, params, None, None)
  return CarInterface(CP, CP_SP)


# the tuned set with every tuning field at its off value (and stock distances): the tuned controller then sends the copy's bytes (with a planner
# request that never binds: unbound() below; item 6, the minimum with the planner's request, has no off value in this set)
OFF_SET = dataclasses.replace(
  TUNED_PARAMS, gap_mix=IDENTITY_GAP_MIX, gap3_profile="auto", fuse_cameras=False,
  accel_ju_scale=1.0, accel_snap=0.0, accel_cap=(), accel_start_jerk=(), accel_launch_v=0.0, accel_launch_snap=0.0, accel_liftoff_s=0.0,
  accel_liftoff_need=0.0, accel_liftoff_n=1, ant_k=0.0, ant_start=0.25, ant_jerk=0.7, ant_hold_s=0.0, stop_end_a=0.0, stop_hi_a=1.4, stop_soft_v=3.0,
  stop_d_floor=3.0, stop_lag_s=0.5, stop_plan=1.2, stop_ref_shift=0.0, stop_shift_v=3.0, rel_jerk=0.0, net_stop_hold=False, band_cap=(), band_ju=(),
  unit_stop=False, unit_389=False, unit_421_398=False, hold_watch=False, copy_go=False, raw_to_value=False, release_start=False)
# the keys of the live tune: true / false, or the off value alone
BOOL_KEYS = ("fuse_cameras", "fuse_car_camera", "fuse_stand_confirm", "net_stop_hold", "urgent", "decel_soft", "raw_to_value", "release_start",
             "unit_stop", "unit_389", "unit_421_398", "hold_watch", "copy_go")
OFF_KEYS = {"ant_k": 0, "stop_end_a": 0, "stop_ref_shift": 0, "rel_jerk": 0, "hard_ease_j": 0, "accel_snap": 0, "accel_start_jerk": [],
            "accel_launch_v": 0, "accel_liftoff_s": 0, "accel_cap": [], "accel_ju_scale": 1, "band_cap": [], "band_ju": []}
# keys that a tune could set before 12-23
REMOVED_KEYS = {"camera_stale_s": 0.5, "fuse_take_s": 0.5, "fuse_far_take_m": 150.0, "fuse_keep_s": 2.0, "accel_launch_snap": 0.5, "accel_liftoff_need": 0.6,
                "accel_liftoff_n": 5, "ant_start": 0.2, "ant_floor": -1.0, "ant_dmin": 10.0, "ant_jerk": 0.6, "ant_hold_s": 0.3, "stop_hi_a": 2.0,
                "stop_soft_v": 2.0, "stop_d_floor": 3.5, "stop_lag_s": 0.5, "stop_plan": 1.5, "stop_lead_v": 1.5, "stop_shift_v": 4.0, "rel_time": 1.5,
                "urgent_jl": 3.0, "band_fade": 0.5, "band_enter_s": 3.0, "brk_k": [0, 0, 0, 0.2], "brk_jl": [0, 0, 0, 0.5], "hard_ease_d": 6.0,
                "accel_max": 1.0, "comfort_max": 1.0, "speed_profile": "B", "gap3_profile": "rise", "hold_without_target": False,
                "cluster_from_selector": False, "gap_mix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "hard_brake_v5": False,
                "fuse_far_sensors": 3}


def unbound(steps):
  """the freeze test's window steps with a planner request (CarControl.actuators.accel) above accel_max: controller 4's minimum with it never
  binds, so its output is the tuned law's own (no window has the driver-monitoring escalation, which reads the request too)"""
  out = []
  for t, packets, row in steps:
    assert not row[8]
    row = np.array(row, copy=True)
    row[4] = 4.0
    out.append((t, packets, row))
  return out


class TestSwitch(unittest.TestCase):
  def test_mode_of_a_param_value(self):
    # the retired value 2 (it was the tuned controller without the planner's minimum) reads as 0: openpilot's own cruise
    for value, mode in (("0", 0), ("1", 1), ("2", 0), (0, 0), (1, 1), (2, 0), (False, 0), (True, 1), (b"1", 1), (b"2", 0), (None, 0),
                        ("", 0), ("x", 0), ("3", 3), ("-1", 0), (3, 3), (1.0, 1), ("1.5", 0), ("4", 0), (4, 0), (b"3", 3), ("junk", 0), (3.0, 3)):
      with self.subTest(value=value):
        self.assertEqual(stock_like_acc_mode(value), mode)

  def test_flags(self):
    for value, copy, tuned in (("0", False, False), ("1", True, False), ("2", False, False), ("3", True, True), ("7", False, False)):
      with self.subTest(value=value):
        ci = make_car(value, tune='{"ant_k": 0}')
        self.assertEqual(stock_like_acc_enabled(ci.CP, ci.CP_SP), copy)
        self.assertEqual(stock_like_acc_model(ci.CP, ci.CP_SP), tuned)
        self.assertEqual(ci.CC.stock_acc is not None, copy)
        self.assertEqual(bool(ci.CP_SP.flags & HyundaiFlagsSP.STOCK_LIKE_ACC), copy)
        self.assertEqual(bool(ci.CP_SP.flags & HyundaiFlagsSP.STOCK_LIKE_ACC_MODEL), tuned)
        self.assertFalse(ci.CP_SP.flags & 2 ** 29)  # the bit of the removed tuned-only flag stays free
        self.assertEqual(get_live_tune() is not None, tuned)
        if copy:
          self.assertEqual(ci.CC.stock_acc.params, apply_live_tune(C4, '{"ant_k": 0}') if tuned else DEFAULT_PARAMS)

  def test_the_same_conditions_for_both_modes(self):
    for mode in ("1", "3"):
      for kw in (dict(alpha_long=False), dict(radar_tracks=RadarType.LEAD_ONLY), dict(radar_tracks=RadarType.OFF), dict(radar_frames=False)):
        with self.subTest(mode=mode, **kw):
          ci = make_car(mode, **kw)
          self.assertFalse(stock_like_acc_enabled(ci.CP, ci.CP_SP))
          self.assertFalse(stock_like_acc_model(ci.CP, ci.CP_SP))
          self.assertIsNone(ci.CC.stock_acc)

  def test_a_stored_bool_one_is_the_copy(self):
    # the param was a bool ("1" / "0" in the file); read as an int it is the same text
    ci = make_car(str(int(True)))
    self.assertTrue(stock_like_acc_enabled(ci.CP, ci.CP_SP))
    self.assertFalse(stock_like_acc_model(ci.CP, ci.CP_SP))

  def test_the_copy_never_gets_the_live_tuning(self):
    ci = make_car("1", tune='{"ant_k": 0}')
    self.assertIsNone(get_live_tune())
    self.assertEqual(ci.CC.stock_acc.params, DEFAULT_PARAMS)
    ci = make_car("0", tune='{"ant_k": 0}')
    self.assertIsNone(get_live_tune())
    ci = make_car("2", tune='{"ant_k": 0}')  # the retired value: openpilot's own cruise, no tune
    self.assertIsNone(get_live_tune())
    self.assertIsNone(ci.CC.stock_acc)
    ci = make_car("3", tune='{"ant_k": 0}')
    self.assertEqual(get_live_tune(), '{"ant_k": 0}')
    self.assertEqual(ci.CC.stock_acc.params.ant_k, 0.0)
    make_car("1", tune='{"ant_k": 0}')
    self.assertIsNone(get_live_tune())  # the next start cannot inherit it

  def test_the_user_settings_reach_controller_4_only(self):
    for on in (True, False, "1", "0"):
      want = on in (True, "1")
      settings = {"copy_go": on, "plan_drop_curve": on}
      ci = make_car("3", settings=settings)
      self.assertEqual(get_user_settings(), {"copy_go": want, "plan_drop_curve": want})
      self.assertEqual(ci.CC.stock_acc.params, dataclasses.replace(C4, copy_go=want))
      self.assertEqual(ci.CC.stock_acc.law.go is not None, want)
      self.assertIs(make_car("3", tune=json.dumps({"copy_go": not want}), settings=settings).CC.stock_acc.params.copy_go, not want)  # the kill switch
      for mode in ("1", "0", "2"):  # also right after a start of controller 4
        ci = make_car(mode, settings=settings)
        self.assertEqual(get_user_settings(), {})
        if mode == "1":
          self.assertEqual(ci.CC.stock_acc.params, DEFAULT_PARAMS)
        else:
          self.assertIsNone(ci.CC.stock_acc)
      self.assertEqual(make_car("3").CC.stock_acc.params, C4)  # no setting: the code default

  def test_the_copy_reads_no_tune_param(self):
    with mock.patch("opendbc.sunnypilot.car.hyundai.stock_acc.controller.get_live_tune", side_effect=AssertionError("read")), \
         mock.patch("opendbc.sunnypilot.car.hyundai.stock_acc.controller.get_user_settings", side_effect=AssertionError("read")), \
         mock.patch("opendbc.sunnypilot.car.interfaces.hyundai_stock_acc_user_settings", side_effect=AssertionError("read")):
      ci = make_car("1", tune='{"ant_k": 0}', settings={"copy_go": True})
    self.assertEqual(ci.CC.stock_acc.params, DEFAULT_PARAMS)

  def test_start_log_names_the_controller_and_its_set(self):
    with self.assertLogs("carlog", "INFO") as cm:
      make_car("1")
      make_car("3", tune='{"ant_k": 0}')
    starts = [r.msg for r in cm.records if isinstance(r.msg, dict) and r.msg.get("event") == "stock-like cruise start"]
    self.assertEqual([s["controller"] for s in starts], ["copy", "tuned+model"])
    self.assertEqual(starts[0]["params"], dataclasses.asdict(DEFAULT_PARAMS))
    self.assertEqual(starts[1]["params"], dataclasses.asdict(apply_live_tune(C4, '{"ant_k": 0}')))
    self.assertEqual(starts[1]["params"]["ant_k"], 0.0)


class TestTunedSet(unittest.TestCase):
  def test_tuned_differs_from_the_copy_only_in_its_tuning_fields(self):
    # every field that is tuned is listed here; all others are the copy's
    tuned_fields = {"gap_mix", "gap3_profile", "fuse_cameras", "fuse_car_camera", "fuse_far_take_m", "fuse_stand_confirm",
                    "accel_ju_scale", "accel_snap", "accel_cap", "accel_start_jerk", "accel_launch_v", "accel_launch_snap",
                    "accel_liftoff_s", "accel_liftoff_need", "accel_liftoff_n", "ant_k",
                    "ant_start", "ant_jerk", "ant_hold_s",
                    "stop_end_a", "stop_hi_a", "stop_plan", "stop_lag_s", "stop_ref_shift", "rel_jerk", "rel_time", "net_mode", "net_stop_hold",
                    "jerk_lower_max", "band_cap", "band_ju", "decel_soft", "brk_k", "brk_jl", "hard_ease_j",
                    "unit_stop", "unit_389", "unit_421_398", "hold_watch", "copy_go", "raw_to_value", "release_start"}
    a, b = dataclasses.asdict(TUNED_PARAMS), dataclasses.asdict(DEFAULT_PARAMS)
    self.assertEqual({k for k in a if a[k] != b[k]}, tuned_fields)
    self.assertEqual(DEFAULT_PARAMS.gap_mix, IDENTITY_GAP_MIX)
    self.assertEqual(DEFAULT_PARAMS.gap3_profile, "auto")
    self.assertEqual(TUNED_PARAMS.gap3_profile, "flat")
    p = TUNED_PARAMS  # the soft stop is pinned: a shift of 3.0 stopped far back
    self.assertEqual((p.stop_ref_shift, p.stop_d_floor, p.stop_lag_s, p.stop_plan), (1.0, 3.0, 0.65, 1.8))

  def test_controller_4_with_every_tuning_off_sends_the_bytes_of_the_copy(self):
    # the freeze test's windows with the tuned controller, its tuning fields at their off values and a planner
    # request that never binds: same cruise frames, targets and state as the stored copy
    data = np.load(freeze.INPUTS)
    expected = freeze.load_expected()
    with mock.patch.object(stock_params, "TUNED_PARAMS", OFF_SET), mock.patch.object(freeze, "make_car", lambda: make_car("3")):
      for name in freeze.WINDOWS:
        out = freeze.pack_output(freeze.run_window(unbound(freeze.window_steps(data, name))))
        for key, arr in out.items():
          self.assertTrue(np.array_equal(arr, expected[f"{name}_{key}"], equal_nan=True), f"{name}.{key}")


class TestGapMix(unittest.TestCase):
  SPEEDS = (0.0, 3.0, 8.0, 12.0, 15.0, 20.0, 25.0, 30.0, 35.0)

  def test_tuned_levels(self):
    for v in self.SPEEDS:
      for prof in ("flat", "rise"):
        g = {lvl: gap_policy(v, lvl, prof) for lvl in (1, 2, 3, 4)}
        mix = {lvl: gap_policy_mix(v, TUNED_PARAMS.gap_mix[lvl - 1], prof) for lvl in (1, 2, 3, 4)}
        with self.subTest(v=v, profile=prof):
          self.assertEqual(mix[1], g[1])
          self.assertAlmostEqual(mix[2], 0.44 * g[1] + 0.56 * g[2], places=9)
          self.assertAlmostEqual(mix[3], 0.36 * g[2] + 0.64 * g[3], places=9)
          self.assertAlmostEqual(mix[4], 0.5 * g[3] + 0.5 * g[4], places=9)

  def test_the_tuned_mix_is_the_users_of_12_20(self):
    # a literal pin: level 1 = stock 1; 2 = 44 % stock 1 + 56 % stock 2; 3 = 36 % stock 2 + 64 % stock 3; 4 = 50 % stock 3 + 50 % stock 4
    self.assertEqual(TUNED_PARAMS.gap_mix, ((1.0, 0.0, 0.0, 0.0), (0.44, 0.56, 0.0, 0.0), (0.0, 0.36, 0.64, 0.0), (0.0, 0.0, 0.5, 0.5)))
    for row in TUNED_PARAMS.gap_mix:
      self.assertAlmostEqual(sum(row), 1.0, places=12)
    self.assertEqual(IDENTITY_GAP_MIX, ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)))

  def test_the_tuned_time_gaps_at_the_car_start_profile(self):
    # seconds of speed, level 3 'flat' (the car start's level 3): the numbers of the 12-20 decision
    want = {25: (1.48, 1.92, 2.37), 45: (1.37, 1.85, 2.49), 65: (1.35, 1.83, 2.47)}
    for mph, secs in want.items():
      v = mph * 0.44704
      for lvl, sec in zip((2, 3, 4), secs, strict=True):
        self.assertAlmostEqual(gap_policy_mix(v, TUNED_PARAMS.gap_mix[lvl - 1], "flat") / v, sec, delta=0.01, msg=(mph, lvl))

  def test_identity_is_the_stock_distance(self):
    for v in self.SPEEDS:
      for lvl in (1, 2, 3, 4):
        self.assertEqual(gap_policy_mix(v, IDENTITY_GAP_MIX[lvl - 1], "flat"), gap_policy(v, lvl, "flat"))

  def test_the_law_sends_the_mixed_reference_distance(self):
    for params, level in ((DEFAULT_PARAMS, 2), (TUNED_PARAMS, 1), (TUNED_PARAMS, 2), (TUNED_PARAMS, 3), (TUNED_PARAMS, 4)):
      law = StockLikeLaw(params)
      ego = Ego(v_wheels_rear=20.0, v_cluster_mph=44.7, a_long_esp=0.0)
      cruise = Cruise(main_on=True, enabled=True, gap=level, set_speed_mph=60.0, set_speed_valid=True)
      out = law.update(1.0, Target(True, TargetSource.RADAR, 0, 60.0, 0.0), ego, cruise)
      want = gap_policy_mix(20.0, params.gap_mix[level - 1], "flat")
      with self.subTest(level=level, tuned=params is TUNED_PARAMS):
        self.assertAlmostEqual(out.ref_distance, want, places=9)

  def test_tuned_level_3_ignores_a_gap_change(self):
    law = StockLikeLaw(TUNED_PARAMS)
    ego = Ego(v_wheels_rear=28.0, v_cluster_mph=62.6, a_long_esp=0.0)
    tgt = Target(True, TargetSource.RADAR, 0, 80.0, 0.0)
    refs = []
    for k, gap in enumerate((3, 2, 3, 1, 3)):
      refs.append(law.update(1.0 + 0.02 * k, tgt, ego, Cruise(main_on=True, enabled=True, gap=gap, set_speed_mph=70.0,
                                                               set_speed_valid=True)).ref_distance)
    flat = 0.36 * gap_policy(28.0, 2, "flat") + 0.64 * gap_policy(28.0, 3, "flat")
    self.assertAlmostEqual(refs[0], flat, places=9)
    self.assertAlmostEqual(refs[2], flat, places=9)
    self.assertAlmostEqual(refs[4], flat, places=9)

  def test_a_gap_change_switches_level_3_to_the_rise_profile_with_auto(self):
    # "auto" is the copy's rule
    law = StockLikeLaw(dataclasses.replace(TUNED_PARAMS, gap3_profile="auto"))
    ego = Ego(v_wheels_rear=28.0, v_cluster_mph=62.6, a_long_esp=0.0)
    tgt = Target(True, TargetSource.RADAR, 0, 80.0, 0.0)
    out_flat = law.update(1.0, tgt, ego, Cruise(main_on=True, enabled=True, gap=3, set_speed_mph=70.0, set_speed_valid=True))
    law.update(1.02, tgt, ego, Cruise(main_on=True, enabled=True, gap=2, set_speed_mph=70.0, set_speed_valid=True))
    out_rise = law.update(1.04, tgt, ego, Cruise(main_on=True, enabled=True, gap=3, set_speed_mph=70.0, set_speed_valid=True))
    self.assertAlmostEqual(out_flat.ref_distance, 0.36 * gap_policy(28.0, 2, "flat") + 0.64 * gap_policy(28.0, 3, "flat"), places=9)
    self.assertAlmostEqual(out_rise.ref_distance, 0.36 * gap_policy(28.0, 2, "rise") + 0.64 * gap_policy(28.0, 3, "rise"), places=9)
    self.assertGreater(out_rise.ref_distance, out_flat.ref_distance)

  def test_the_tuned_distance_is_shorter_at_levels_2_3_and_4_and_the_same_at_1(self):
    for v in (5.0, 15.0, 30.0):
      for lvl, shorter in ((1, False), (2, True), (3, True), (4, True)):
        c, t = gap_policy(v, lvl, "flat"), gap_policy_mix(v, TUNED_PARAMS.gap_mix[lvl - 1], "flat")
        self.assertTrue(t < c if shorter else t == c, (v, lvl, c, t))

  def test_a_wrong_mix_is_a_start_failure_not_a_crash(self):
    bad = dataclasses.replace(TUNED_PARAMS, gap_mix=((1.0, 0.0, 0.0, 0.0),) * 3)
    with self.assertRaises(ValueError):
      StockLikeLaw(bad)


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

  def test_the_keys_are_these(self):
    self.assertEqual(set(TUNABLE), {*BOOL_KEYS, *OFF_KEYS})

  def test_a_bool_key_switches_both_ways(self):
    for key in BOOL_KEYS:
      for value in (False, True):
        with self.subTest(key=key, value=value), self.assertNoLogs("carlog", "ERROR"):
          self.assertEqual(self.tune({key: value}), dataclasses.replace(TUNED_PARAMS, **{key: value}))
      for value in (0, 1, "false", None, []):
        with self.subTest(key=key, value=value):
          self.refused(key, value)

  def test_an_off_only_key_takes_its_off_value_and_no_other(self):
    for key, off in OFF_KEYS.items():
      with self.subTest(key=key), self.assertNoLogs("carlog", "ERROR"):
        out = self.tune({key: off})
        self.assertEqual(out, dataclasses.replace(TUNED_PARAMS, **{key: getattr(DEFAULT_PARAMS, key)}))
        self.assertIs(type(getattr(out, key)), type(getattr(TUNED_PARAMS, key)))  # 0 in the text is 0.0 in the set
      tuned = getattr(TUNED_PARAMS, key)
      for value in (list(tuned) if isinstance(tuned, tuple) else tuned, 0.5, -1, 10 ** 400, True, False, "0", None, [0, 0, 0, 0], {},
                    0 if isinstance(tuned, tuple) else []):
        with self.subTest(key=key, value=str(value)[:30]):
          self.refused(key, value)

  def refused(self, key, value):
    out, lines = self.errors(json.dumps({key: value}))
    self.assertEqual(out, TUNED_PARAMS)
    self.assertEqual([(line["event"], line["key"]) for line in lines], [("stock-like cruise tune ignored", key)])

  def test_a_removed_or_unknown_key_is_refused(self):
    for key, value in {**REMOVED_KEYS, "nope": 1, "radar_stale_s": 5.0, "accel_min": -2.0, "jerk_max": 8.0, "jerk_lower_max": 6.0, "net_mode": 1}.items():
      with self.subTest(key=key):
        self.refused(key, value)

  def test_a_good_key_survives_bad_neighbours(self):
    out, lines = self.errors('{"accel_max": 1.0, "ant_k": 0, "nope": 1, "rel_jerk": 0.3, "urgent": true}')
    self.assertEqual(out, dataclasses.replace(TUNED_PARAMS, ant_k=0.0, urgent=True))
    self.assertEqual(sorted(line["key"] for line in lines), ["accel_max", "nope", "rel_jerk"])

  def test_the_curve_speed_switch_passes_to_the_planner(self):
    for on in (True, False):
      text = json.dumps({"curve_speed": on})
      with self.assertNoLogs("carlog", "ERROR"):
        self.assertEqual(apply_live_tune(TUNED_PARAMS, text), TUNED_PARAMS)
      self.assertIs(planner_switches_from_tune(text).curve_speed, on)

  def test_not_finite_numbers(self):
    for text in ('{"accel_max": NaN}', '{"accel_max": Infinity}', '{"accel_min": -Infinity}', '{"accel_max": 1e999}'):
      with self.subTest(text=text):
        out, lines = self.errors(text)
        self.assertEqual(out, TUNED_PARAMS)
        self.assertEqual(len(lines), 1, lines)

  def test_text_that_breaks_the_json_reader_or_the_checks_never_raises(self):
    # a 400-digit number; deep nesting: json raises RecursionError
    for text in ('{"ant_k": %s}' % ("9" * 400), "[" * 50000, '{"a":' * 50000, '{"band_cap": %s}' % ("[" * 50000)):
      with self.subTest(text=text[:30]), self.assertLogs("carlog", "ERROR") as cm:
        self.assertEqual(apply_live_tune(TUNED_PARAMS, text), TUNED_PARAMS)
        self.assertEqual(len(cm.records), 1)

  def test_a_bad_text_in_mode_3_starts_the_car_with_the_tuned_set(self):
    for text in ('{"ant_k": %s}' % ("9" * 400), "[" * 50000):
      with self.subTest(text=text[:30]), self.assertLogs("carlog", "ERROR"):
        ci = make_car("3", tune=text)
      self.assertEqual(ci.CC.stock_acc.params, C4)
      data = np.load(freeze.INPUTS)
      with mock.patch.object(freeze, "make_car", lambda t=text: make_car("3", tune=t)):
        res = freeze.run_window(freeze.window_steps(data, "follow")[:300])
      self.assertEqual(res["states"][:, freeze.STATE_COLS.index("faulted")].max(), 0.0)
      self.assertGreater(len(res["scc"]), 100)

  def test_broken_text(self):
    for text in ("{", "not json", "[1, 2]", "3", '"x"', "null", b"\xff\xfe", '{"a": 1,}'):
      with self.subTest(text=text):
        out, lines = self.errors(text)
        self.assertEqual(out, TUNED_PARAMS)
        self.assertEqual(len(lines), 1, lines)
        self.assertEqual(lines[0]["key"], "<json>")

  def test_the_car_never_faults_on_a_bad_tune(self):
    for text in ('{"ant_k": 99, "x": 1}', "{", '{"accel_max": NaN}', "[]", '{"speed_profile": "Z"}'):
      with self.subTest(text=text):
        data = np.load(freeze.INPUTS)
        with mock.patch.object(freeze, "make_car", lambda t=text: make_car("3", tune=t)):
          steps = freeze.window_steps(data, "follow")[:300]
          res = freeze.run_window(steps)
        self.assertEqual(res["states"][:, freeze.STATE_COLS.index("faulted")].max(), 0.0)
        self.assertGreater(len(res["scc"]), 100)

  def test_a_tune_changes_the_frames_of_the_tuned_controller_only(self):
    steps = freeze.window_steps(np.load(freeze.INPUTS), "follow")
    outs = {}
    for mode in ("1", "3"):
      for tune in (None, json.dumps(OFF_KEYS)):
        with mock.patch.object(freeze, "make_car", lambda m=mode, t=tune: make_car(m, tune=t)):
          outs[(mode, tune is not None)] = freeze.run_window(steps)["scc"]
    self.assertEqual(outs[("1", True)], outs[("1", False)])
    self.assertNotEqual(outs[("3", True)], outs[("3", False)])


if __name__ == "__main__":
  unittest.main()
