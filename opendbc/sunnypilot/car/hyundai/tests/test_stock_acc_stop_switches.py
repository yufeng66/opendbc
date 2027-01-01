"""
The keys of the live tune HyundaiStockAccTune that openpilot's planner reads at its start (planner_switches_from_tune): switches, no numbers.
The car side must accept the planner's keys without an error line (and without a change of its own parameters); a wrong type is an error
line, and a key that is not a switch (also the number keys of earlier builds) is an unknown key: one error line, and the rest of the tune applies.
"""
import dataclasses
import json
import unittest
from unittest import mock

from opendbc.sunnypilot.car.hyundai.stock_acc import USER_SETTING_PARAMS, params as P
from opendbc.sunnypilot.car.hyundai.stock_acc.params import PLANNER_KEYS, TUNED_PARAMS, PlannerSwitches, apply_live_tune, planner_switches_from_tune, \
                                                           stock_model_params, urgent_from_tune, user_settings

C4 = dataclasses.replace(TUNED_PARAMS, net_mode=2, urgent=True)
ON = ("urgent", "urgent_release", "stop_target", "early_brake", "steady_stop", "curve_drop", "plan_drop", "plan_drop_curve", "glide")
OFF = ("copy_go", "curve_speed")  # off by default
SWITCHES = ON + OFF
DEFAULTS = {**dict.fromkeys(ON, True), **dict.fromkeys(OFF, False)}
# keys that earlier builds read, with a value that they accepted
REMOVED_KEYS = {"glide_a": 0.4, "curve_drop_frac": 0.1, "curve_drop_lat": 2.0, "curve_lat_only": True, "curve_speed_lat": 2.0, "curve_speed_cap": 1.5,
                "curve_speed_jerk": 0.5, "curve_speed_share": 0.9, "curve_speed_tol": 0.0, "curve_speed_steer": False, "unit_profile": True, "unit_early": True}


def read(text):
  """the switches as a dict and the keys of the error lines"""
  with mock.patch.object(P.carlog, 'error') as err:
    out = planner_switches_from_tune(text)
  return dataclasses.asdict(out), [c.args[0]["key"] for c in err.call_args_list]


class TestPlannerSwitches(unittest.TestCase):
  def test_the_keys_and_the_defaults(self):
    self.assertEqual(dataclasses.asdict(PlannerSwitches()), DEFAULTS)
    self.assertEqual(set(PLANNER_KEYS), set(SWITCHES) - {"urgent", "copy_go"})  # (these are keys of the car controller too)
    for text in (None, "", "   ", b"", "{}", b"{}"):
      self.assertEqual(read(text), (DEFAULTS, []), repr(text))

  def test_a_tune_that_cannot_be_read_gives_the_defaults(self):
    for text in ("not json", "[1, 2]", "null", "NaN", '{"stop_target": NaN}', '{"glide": false', b"\xff\xfe", "{" * 5000, '{"a":' * 100000, 5,
                 '{"glide": false, "x": %s}' % ("9" * 5000)):
      self.assertEqual(read(text), (DEFAULTS, ["<json>"]), repr(text)[:40])

  def test_each_key_switches_one(self):
    for key in SWITCHES:
      for value in (False, True):
        text = json.dumps({key: value})
        for t in (text, text.encode()):
          self.assertEqual(read(t), ({**DEFAULTS, key: value}, []), t)
    self.assertEqual(read(json.dumps(dict.fromkeys(SWITCHES, False))), (dict.fromkeys(SWITCHES, False), []))

  def test_a_value_that_is_not_a_bool_is_the_default(self):
    for key in SWITCHES:
      for bad in ('0', '1', '"false"', 'null', '[]', '2.5', '9' * 400):
        self.assertEqual(read('{"%s": %s}' % (key, bad)), (DEFAULTS, [key]), (key, bad[:10]))

  def test_steady_stop_is_on_until_the_tune_switches_it_off(self):
    for text, on, lines in ((None, True, []), ("{}", True, []), ('{"steady_stop": true}', True, []), ('{"steady_stop": false}', False, []),
                            ('{"steady_stop": 0}', True, ["steady_stop"]), ('{"steady_stop": 1}', True, ["steady_stop"]),
                            ('{"steady_stop": "off"}', True, ["steady_stop"]), ('{"steady_stop": "false"}', True, ["steady_stop"]),
                            ('{"steady_stop": null}', True, ["steady_stop"]), ('{"glide": false}', True, []), ("not json", True, ["<json>"])):
      out, err = read(text)
      self.assertEqual((out["steady_stop"], err), (on, lines), text)

  def test_a_removed_key_is_an_unknown_key(self):
    for key, value in {**REMOVED_KEYS, "stop_targt": False}.items():
      with self.subTest(key=key):
        out, lines = read(json.dumps({key: value, "curve_speed": True, "glide": False}))
        self.assertEqual(out, {**DEFAULTS, "curve_speed": True, "glide": False})  # the rest of the tune applies
        self.assertEqual(lines, [key])
        with mock.patch.object(P.carlog, 'error') as err:
          self.assertEqual(apply_live_tune(C4, json.dumps({key: value, "urgent": False})), dataclasses.replace(C4, urgent=False))
        self.assertEqual([c.args[0] for c in err.call_args_list], [{"event": "stock-like cruise tune ignored", "key": key, "reason": "unknown key"}])

  def test_a_stored_tune_with_the_removed_stop_profile_keys(self):
    # unit_profile and unit_early (removed 2027-01-01): each side writes one error line per key and applies the rest
    text = json.dumps({"unit_profile": True, "ant_k": 0, "unit_early": True, "glide": False, "hold_watch": True})
    self.assertEqual(read(text), ({**DEFAULTS, "glide": False}, ["unit_profile", "unit_early"]))
    with mock.patch.object(P.carlog, 'error') as err:
      self.assertEqual(apply_live_tune(C4, text), dataclasses.replace(C4, ant_k=0.0, hold_watch=True))
    self.assertEqual([(c.args[0]["key"], c.args[0]["reason"]) for c in err.call_args_list], [("unit_profile", "unknown key"), ("unit_early", "unknown key")])

  def test_the_car_side_accepts_the_keys_without_an_error_line(self):
    for key in PLANNER_KEYS:
      for value in (False, True):
        with mock.patch.object(P.carlog, 'error') as err:
          out = apply_live_tune(C4, json.dumps({key: value}))
        err.assert_not_called()
        self.assertEqual(out, C4)  # nothing of its own changes

  def test_the_three_unit_keys_together(self):
    # one tune string for both sides: the planner writes no error line for the car side's keys
    text = json.dumps(dict.fromkeys(("unit_stop", "unit_389", "unit_421_398"), True))
    self.assertEqual(read(text), (DEFAULTS, []))
    with mock.patch.object(P.carlog, 'error') as err:
      self.assertEqual(apply_live_tune(C4, text), dataclasses.replace(C4, unit_stop=True, unit_389=True, unit_421_398=True))
    err.assert_not_called()

  def test_a_wrong_type_is_one_error_line_and_changes_nothing(self):
    with mock.patch.object(P.carlog, 'error') as err:
      out = apply_live_tune(C4, '{"stop_target": 1, "early_brake": "no", "curve_drop": %s, "urgent": false}' % ("9" * 400))
    self.assertEqual(err.call_count, 3)
    self.assertEqual(out, dataclasses.replace(C4, urgent=False))  # the other keys still work beside them

  def test_urgent_is_the_same_for_the_planner_and_the_car_controller(self):
    for text, on in ((None, True), ('{"urgent": false}', False), ('{"stop_target": false, "urgent": false}', False), ('{"stop_target": false}', True),
                     ('{"urgent": 0}', True), ("not json", True)):
      self.assertEqual((urgent_from_tune(text), planner_switches_from_tune(text).urgent), (on, on), text)

  def test_copy_go_is_the_same_for_the_planner_and_the_car_controller(self):
    for text, on in ((None, False), ("{}", False), ('{"copy_go": true}', True), ('{"copy_go": false}', False), ('{"copy_go": 1}', False), ("not json", False)):
      self.assertEqual((apply_live_tune(C4, text).copy_go, planner_switches_from_tune(text).copy_go), (on, on), text)


class TestUserSettings(unittest.TestCase):
  """copy_go and plan_drop_curve also have a user setting. The value that counts: the live tune if it names the key with true or false, else the setting,
  else the code default; one function for the car controller and the planner"""

  def test_the_two_keys_and_no_other(self):
    self.assertEqual(USER_SETTING_PARAMS, {"copy_go": "HyundaiStockAccCopyGo", "plan_drop_curve": "HyundaiStockAccCurveSlowdown"})
    self.assertTrue(set(USER_SETTING_PARAMS) <= set(SWITCHES))

  def test_reading_the_params(self):
    for value, want in ((True, True), (False, False), ("1", True), ("0", False), (b"1", True), (b"0", False), (None, None), ("", None), ("true", None),
                        (b"\xff", None), (5, None), ([], None), ({}, None)):
      for key, param in USER_SETTING_PARAMS.items():
        with mock.patch.object(P.carlog, 'error') as err:
          out = user_settings({param: value}.get)
        self.assertEqual(out, {} if want is None else {key: want}, (param, value))
        err.assert_not_called()

  def test_a_param_that_cannot_be_read_is_left_out(self):
    def read(param):
      if param == "HyundaiStockAccCopyGo":
        raise RuntimeError("no params")
      return True
    with mock.patch.object(P.carlog, 'error') as err:
      self.assertEqual(user_settings(read), {"plan_drop_curve": True})
    self.assertEqual([c.args[0]["key"] for c in err.call_args_list], ["HyundaiStockAccCopyGo"])

  def test_which_value_counts(self):
    for key in USER_SETTING_PARAMS:
      for setting in (None, False, True):
        settings = {} if setting is None else {key: setting}
        fallback = DEFAULTS[key] if setting is None else setting
        for text, want in ((None, fallback), ("{}", fallback), ('{"glide": true}', fallback), ("not json", fallback), (json.dumps({key: 1}), fallback),
                           (json.dumps({key: None}), fallback), (json.dumps({key: True}), True), (json.dumps({key: False}), False),
                           (json.dumps({key: True}).encode(), True)):
          with self.subTest(key=key, setting=setting, text=text), mock.patch.object(P.carlog, 'error'):
            planner, car = planner_switches_from_tune(text, settings), stock_model_params(text, settings)
            self.assertEqual(dataclasses.asdict(planner), {**DEFAULTS, key: want})  # no other switch changes
            self.assertEqual(car, dataclasses.replace(C4, copy_go=want) if key == "copy_go" else C4)
            self.assertIs(car.copy_go, planner.copy_go)

  def test_both_settings_beside_a_tune(self):
    settings = {"copy_go": True, "plan_drop_curve": False}
    text = '{"copy_go": false, "ant_k": 0, "glide": false}'
    self.assertEqual(dataclasses.asdict(planner_switches_from_tune(text, settings)), {**DEFAULTS, "copy_go": False, "plan_drop_curve": False, "glide": False})
    self.assertEqual(stock_model_params(text, settings), dataclasses.replace(C4, copy_go=False, ant_k=0.0))


if __name__ == "__main__":
  unittest.main()
