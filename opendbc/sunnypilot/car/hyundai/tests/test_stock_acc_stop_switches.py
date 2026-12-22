"""
The planner-only keys of the live tune HyundaiStockAccTune: "stop_target" and "early_brake" (controller 4's stop-point target and gentle early
braking, in the superproject's planner), and the model gate's "curve_drop", "curve_drop_frac", "curve_drop_lat" and "curve_lat_only". The planner reads them at
its start (planner_switches_from_tune, curve_drop_from_tune). The card side must accept them without an error line (and without a change of its
own parameters); a wrong type is an error line.
"""
import dataclasses
import unittest
from unittest import mock

from opendbc.sunnypilot.car.hyundai.stock_acc import params as P
from opendbc.sunnypilot.car.hyundai.stock_acc.params import TUNED_PARAMS, apply_live_tune, curve_drop_from_tune, curve_speed_from_tune, \
  glide_from_tune, planner_switches_from_tune, urgent_from_tune

C4 = dataclasses.replace(TUNED_PARAMS, net_mode=2, urgent=True)


class TestPlannerSwitches(unittest.TestCase):
  def test_defaults_are_on(self):
    for text in (None, "", "   ", b"", "{}", '{"net_mode": 2}', "not json", "[1, 2]", "null", "NaN", '{"stop_target": NaN}', b"\xff\xfe", "{" * 5000):
      self.assertEqual(planner_switches_from_tune(text), (True, True), repr(text)[:40])

  def test_each_key_switches_one(self):
    self.assertEqual(planner_switches_from_tune('{"stop_target": false}'), (False, True))
    self.assertEqual(planner_switches_from_tune('{"early_brake": false}'), (True, False))
    self.assertEqual(planner_switches_from_tune('{"stop_target": false, "early_brake": false}'), (False, False))
    self.assertEqual(planner_switches_from_tune(b'{"stop_target": false, "net_mode": 2}'), (False, True))
    self.assertEqual(planner_switches_from_tune('{"stop_target": true, "early_brake": true}'), (True, True))

  def test_a_value_that_is_not_a_bool_is_the_default(self):
    for bad in ('0', '1', '"false"', 'null', '[]', '2.5'):
      self.assertEqual(planner_switches_from_tune('{"stop_target": %s, "early_brake": %s}' % (bad, bad)), (True, True), bad)

  def test_the_card_side_accepts_the_keys_without_an_error_line(self):
    for text in ('{"stop_target": false}', '{"early_brake": false}', '{"stop_target": true, "early_brake": false}'):
      with mock.patch.object(P.carlog, 'error') as err:
        out = apply_live_tune(C4, text)
      err.assert_not_called()
      self.assertEqual(out, C4)  # nothing of its own changes

  def test_a_wrong_type_is_one_error_line_and_changes_nothing(self):
    with mock.patch.object(P.carlog, 'error') as err:
      out = apply_live_tune(C4, '{"stop_target": 1, "early_brake": "no"}')
    self.assertEqual(err.call_count, 2)
    self.assertEqual(out, C4)

  def test_the_other_keys_still_work_beside_them(self):
    with mock.patch.object(P.carlog, 'error') as err:
      out = apply_live_tune(C4, '{"stop_target": false, "urgent": false}')
    err.assert_not_called()
    self.assertFalse(out.urgent)
    self.assertFalse(urgent_from_tune('{"stop_target": false, "urgent": false}'))
    self.assertTrue(urgent_from_tune('{"stop_target": false}'))
    with mock.patch.object(P.carlog, 'error') as err:  # an unknown key is still an error line
      apply_live_tune(C4, '{"stop_targt": false}')
    self.assertEqual(err.call_count, 1)


class TestCurveDropKeys(unittest.TestCase):
  """the model gate's 'curve drop' keys (planner only): "curve_drop" (switch), "curve_drop_frac", "curve_drop_lat" (clamped by the planner)"""

  def test_defaults(self):
    for text in (None, "", b"", "{}", '{"net_mode": 2}', "not json", "[1, 2]", "null", "NaN", b"\xff\xfe", "{" * 5000):
      self.assertEqual(curve_drop_from_tune(text), (True, 0.08, 2.2, False, []), repr(text)[:40])

  def test_values(self):
    self.assertEqual(curve_drop_from_tune('{"curve_drop": false}'), (False, 0.08, 2.2, False, []))
    self.assertEqual(curve_drop_from_tune(b'{"curve_drop_frac": 0.1, "curve_drop_lat": 2}'), (True, 0.1, 2.0, False, []))
    self.assertEqual(curve_drop_from_tune('{"curve_drop_frac": 0.03, "curve_drop_lat": 2.8}')[:3], (True, 0.03, 2.8))

  def test_out_of_range_is_clamped_with_a_note(self):
    on, frac, lat, _, problems = curve_drop_from_tune('{"curve_drop_frac": 0.5, "curve_drop_lat": 0.5}')
    self.assertEqual((on, frac, lat), (True, 0.35, 1.2))
    self.assertEqual(len(problems), 2)
    on, frac, lat, _, problems = curve_drop_from_tune('{"curve_drop_frac": %s}' % ("9" * 400))  # a huge whole number
    self.assertEqual((frac, len(problems)), (0.35, 1))
    self.assertEqual(curve_drop_from_tune('{"curve_drop_frac": %s}' % ("9" * 5000)), (True, 0.08, 2.2, False, []))  # too long for json: invalid text

  def test_a_wrong_type_is_the_default_with_a_note(self):
    on, frac, lat, _, problems = curve_drop_from_tune('{"curve_drop": 0, "curve_drop_frac": "0.1", "curve_drop_lat": true}')
    self.assertEqual((on, frac, lat), (True, 0.08, 2.2))
    self.assertEqual(len(problems), 3)
    self.assertEqual(curve_drop_from_tune('{"curve_drop_lat": NaN}')[:3], (True, 0.08, 2.2))  # NaN: the whole text is invalid JSON here

  def test_the_test_mode_curve_lat_only(self):
    self.assertEqual(curve_drop_from_tune('{"curve_lat_only": true, "curve_drop_lat": 1.5}'), (True, 0.08, 1.5, True, []))
    self.assertEqual(curve_drop_from_tune('{"curve_lat_only": false}'), (True, 0.08, 2.2, False, []))
    for bad in ('1', '"true"', 'null'):
      on, frac, lat, lat_only, problems = curve_drop_from_tune('{"curve_lat_only": %s}' % bad)
      self.assertEqual((lat_only, len(problems)), (False, 1), bad)
    with mock.patch.object(P.carlog, 'error') as err:
      self.assertEqual(apply_live_tune(C4, '{"curve_lat_only": true, "curve_drop_lat": 1.5}'), C4)
    err.assert_not_called()
    with mock.patch.object(P.carlog, 'error') as err:
      apply_live_tune(C4, '{"curve_lat_only": "yes"}')
    self.assertEqual(err.call_count, 1)

  def test_the_card_side_accepts_the_keys_without_an_error_line(self):
    for text in ('{"curve_drop": false}', '{"curve_drop_frac": 0.1, "curve_drop_lat": 2.0}', '{"curve_drop_frac": 0.9, "curve_drop_lat": 9}'):
      with mock.patch.object(P.carlog, 'error') as err:
        out = apply_live_tune(C4, text)
      err.assert_not_called()  # (out of range: the planner clamps and logs it)
      self.assertEqual(out, C4)
    with mock.patch.object(P.carlog, 'error') as err:  # a wrong type is one line per key and changes nothing
      out = apply_live_tune(C4, '{"curve_drop": 1, "curve_drop_frac": "x", "curve_drop_lat": %s, "urgent": false}' % ("9" * 400))
    self.assertEqual(err.call_count, 3)
    self.assertEqual(out, dataclasses.replace(C4, urgent=False))  # the other keys still work beside them


class TestCurveSpeedKeys(unittest.TestCase):
  """the planner's curve speed rule: "curve_speed" (off by default), "curve_speed_lat", "curve_speed_cap", "curve_speed_jerk",
  "curve_speed_share", "curve_speed_tol" (clamped by the planner), "curve_speed_steer" (on by default)"""

  def test_defaults_are_off(self):
    for text in (None, "", b"", "{}", '{"net_mode": 2}', "not json", "[1, 2]", "null", "NaN", b"\xff\xfe", "{" * 5000):
      self.assertEqual(curve_speed_from_tune(text), (False, 1.8, 2.0, 1.0, 0.80, 0.10, True, []), repr(text)[:40])

  def test_values_clamps_and_wrong_types(self):
    self.assertEqual(curve_speed_from_tune('{"curve_speed": true}'), (True, 1.8, 2.0, 1.0, 0.80, 0.10, True, []))
    self.assertEqual(curve_speed_from_tune(b'{"curve_speed": true, "curve_speed_lat": 2, "curve_speed_cap": 1.5, "curve_speed_jerk": 0.5}'),
                     (True, 2.0, 1.5, 0.5, 0.80, 0.10, True, []))
    on, lat, cap, jerk, *_, problems = curve_speed_from_tune('{"curve_speed_lat": 9, "curve_speed_cap": 0.1, "curve_speed_jerk": %s}' % ("9" * 400))
    self.assertEqual((on, lat, cap, jerk, len(problems)), (False, 2.4, 0.5, 1.5, 3))
    on, lat, cap, jerk, *_, problems = curve_speed_from_tune('{"curve_speed": 1, "curve_speed_lat": "2", "curve_speed_cap": true, "curve_speed_jerk": []}')
    self.assertEqual((on, lat, cap, jerk, len(problems)), (False, 1.8, 2.0, 1.0, 4))
    for text, want in (('{"curve_speed_share": 0.9, "curve_speed_tol": 0, "curve_speed_steer": false}', (0.9, 0.0, False, 0)),
                       ('{"curve_speed_share": 0.5, "curve_speed_tol": 0.3}', (0.60, 0.20, True, 2)),
                       ('{"curve_speed_share": 1, "curve_speed_tol": -1}', (0.95, 0.0, True, 2)),
                       ('{"curve_speed_share": "x", "curve_speed_tol": true, "curve_speed_steer": 0}', (0.80, 0.10, True, 3))):
      *_, share, tol, steer, problems = curve_speed_from_tune(text)
      self.assertEqual((share, tol, steer, len(problems)), want, text)

  def test_the_card_side(self):
    for text in ('{"curve_speed": true}', '{"curve_speed": true, "curve_speed_lat": 2.0, "curve_speed_cap": 9, "curve_speed_jerk": 0.1}',
                 '{"curve_speed_share": 0.1, "curve_speed_tol": 5, "curve_speed_steer": false}'):
      with mock.patch.object(P.carlog, 'error') as err:
        out = apply_live_tune(C4, text)
      err.assert_not_called()  # (out of range: the planner clamps and logs it)
      self.assertEqual(out, C4)  # the car controller's parameter set does not change
    with mock.patch.object(P.carlog, 'error') as err:
      out = apply_live_tune(C4, '{"curve_speed": "yes", "curve_speed_lat": "x", "urgent": false, "curve_speed_steer": 1}')
    self.assertEqual(err.call_count, 3)
    self.assertEqual(out, dataclasses.replace(C4, urgent=False))


class TestGlideKeys(unittest.TestCase):
  """the planner's glide before a planned slowdown: "glide" (on by default) and "glide_a" (0.2 to 0.6, else the default)"""

  def test_the_reader(self):
    for text in (None, "", b"", "{}", "not json", "[1, 2]", "null", "NaN", b"\xff\xfe", "{" * 5000, 5, '{"glide": 0}', '{"glide": "false"}',
                 '{"glide_a": 0.19}', '{"glide_a": 0.61}', '{"glide_a": true}', '{"glide_a": "0.4"}', '{"glide_a": null}', '{"glide_a": NaN}',
                 '{"glide_a": %s}' % ("9" * 400)):
      self.assertEqual(glide_from_tune(text), (True, 0.30), repr(text)[:40])
    self.assertEqual(glide_from_tune('{"glide": false, "net_mode": 2}'), (False, 0.30))
    self.assertEqual(glide_from_tune(b'{"glide": true, "glide_a": 0.6}'), (True, 0.6))
    self.assertEqual(glide_from_tune('{"glide": 1, "glide_a": 0.2}'), (True, 0.2))

  def test_the_card_side(self):
    with mock.patch.object(P.carlog, 'error') as err:
      self.assertEqual(apply_live_tune(C4, '{"glide": false, "glide_a": 0.4}'), C4)  # the car controller's parameter set does not change
    err.assert_not_called()
    with mock.patch.object(P.carlog, 'error') as err:
      self.assertEqual(apply_live_tune(C4, '{"glide": 1, "glide_a": 0.9}'), C4)
    self.assertEqual(err.call_count, 2)


if __name__ == "__main__":
  unittest.main()
