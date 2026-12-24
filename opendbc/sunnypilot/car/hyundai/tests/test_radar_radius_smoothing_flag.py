"""
fork (pal23sp): the param HyundaiRadarRadiusSmoothing sets HyundaiFlagsSP.RADAR_RADIUS_SMOOTHING, only on the CAN/CAN FD blended car under
openpilot longitudinal control.
"""
import unittest

from opendbc.car.car_helpers import interfaces
from opendbc.car.hyundai.values import CAR, HyundaiFlags
from opendbc.sunnypilot.car.hyundai.tests.test_stock_like_acc import palisade_fingerprint
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP
from opendbc.sunnypilot.car.interfaces import setup_interfaces


def params_of(value, alpha_long=True, candidate=CAR.HYUNDAI_PALISADE_2023, force_long=False):
  fp = palisade_fingerprint(False, True)
  CarInterface = interfaces[candidate]
  CP = CarInterface.get_params(candidate, fp, [], alpha_long, False, False)
  CP_SP = CarInterface.get_params_sp(CP, candidate, fp, [], alpha_long, False, False)
  if force_long:
    CP.openpilotLongitudinalControl = True
  plist = [] if value is None else [{"HyundaiRadarRadiusSmoothing": value}]
  setup_interfaces(CarInterface, CP, CP_SP, plist, None, None)
  return CP, CP_SP


class TestRadarRadiusSmoothingFlag(unittest.TestCase):
  def test_param_sets_only_the_flag(self):
    _, ref = params_of(None)
    for value, on in ((True, True), ("1", True), (b"1", True), (False, False), ("0", False), (None, False), ("x", False)):
      with self.subTest(value=value):
        CP, CP_SP = params_of(value)
        self.assertTrue(CP.flags & HyundaiFlags.CAN_CANFD_BLENDED and CP.openpilotLongitudinalControl)
        self.assertEqual(CP_SP.flags, ref.flags | (HyundaiFlagsSP.RADAR_RADIUS_SMOOTHING if on else 0))
        self.assertEqual(CP_SP.safetyParam, ref.safetyParam)

  def test_needs_openpilot_longitudinal(self):
    CP, CP_SP = params_of(True, alpha_long=False)
    self.assertFalse(CP.openpilotLongitudinalControl)
    self.assertFalse(CP_SP.flags & HyundaiFlagsSP.RADAR_RADIUS_SMOOTHING)

  def test_needs_blended_car(self):
    CP, CP_SP = params_of(True, candidate=CAR.HYUNDAI_IONIQ_5, force_long=True)
    self.assertTrue(CP.openpilotLongitudinalControl)
    self.assertFalse(CP.flags & HyundaiFlags.CAN_CANFD_BLENDED)
    self.assertFalse(CP_SP.flags & HyundaiFlagsSP.RADAR_RADIUS_SMOOTHING)

  def test_bit_free(self):
    others = [f for f in HyundaiFlagsSP if f is not HyundaiFlagsSP.RADAR_RADIUS_SMOOTHING]
    self.assertFalse(any(f & HyundaiFlagsSP.RADAR_RADIUS_SMOOTHING for f in others))


if __name__ == "__main__":
  unittest.main()
