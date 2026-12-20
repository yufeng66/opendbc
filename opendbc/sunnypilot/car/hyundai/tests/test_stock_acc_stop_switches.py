"""
The two planner-only keys of the live tune HyundaiStockAccTune: "stop_target" and "early_brake" (controller 4's stop-point target and gentle early
braking, in the superproject's planner). The planner reads them with planner_switches_from_tune at its start. The card side must accept them
without an error line (and without a change of its own parameters); a wrong type is an error line.
"""
import dataclasses
import unittest
from unittest import mock

from opendbc.sunnypilot.car.hyundai.stock_acc import params as P
from opendbc.sunnypilot.car.hyundai.stock_acc.params import TUNED_PARAMS, apply_live_tune, planner_switches_from_tune, urgent_from_tune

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
    for text in ('{"stop_target": false}', '{"early_brake": false}', '{"stop_target": true, "early_brake": false, "net_mode": 2}'):
      with mock.patch.object(P.carlog, 'error') as err:
        out = apply_live_tune(C4, text)
      err.assert_not_called()
      self.assertEqual(out, apply_live_tune(C4, '{"net_mode": 2}') if "net_mode" in text else C4)  # nothing of its own changes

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


if __name__ == "__main__":
  unittest.main()
