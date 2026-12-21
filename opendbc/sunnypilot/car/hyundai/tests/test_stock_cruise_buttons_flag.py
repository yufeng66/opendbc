"""
fork (pal23sp): the param StockCruiseButtons sets HyundaiFlagsSP.STOCK_CRUISE_BUTTONS (openpilot) and HyundaiSafetyFlagsSP.STOCK_CRUISE_BUTTONS
(the panda) together, and only on the CAN/CAN FD blended car under openpilot longitudinal control.
"""
import unittest

from opendbc.car.car_helpers import interfaces
from opendbc.car.hyundai.values import CAR, HyundaiFlags
from opendbc.sunnypilot.car.hyundai.tests.test_stock_like_acc import palisade_fingerprint
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP, HyundaiSafetyFlagsSP
from opendbc.sunnypilot.car.interfaces import setup_interfaces


def params_of(value, alpha_long=True, candidate=CAR.HYUNDAI_PALISADE_2023):
  fp = palisade_fingerprint(False, True)
  CarInterface = interfaces[candidate]
  CP = CarInterface.get_params(candidate, fp, [], alpha_long, False, False)
  CP_SP = CarInterface.get_params_sp(CP, candidate, fp, [], alpha_long, False, False)
  plist = [] if value is None else [{"StockCruiseButtons": value}]
  setup_interfaces(CarInterface, CP, CP_SP, plist, None, None)
  return CP, CP_SP


class TestStockCruiseButtonsFlag(unittest.TestCase):
  def test_param_sets_both_bits_together(self):
    for value, on in ((True, True), ("1", True), (b"1", True), (False, False), ("0", False), (None, False), ("x", False)):
      with self.subTest(value=value):
        CP, CP_SP = params_of(value)
        self.assertTrue(CP.flags & HyundaiFlags.CAN_CANFD_BLENDED and CP.openpilotLongitudinalControl)
        self.assertEqual(on, bool(CP_SP.flags & HyundaiFlagsSP.STOCK_CRUISE_BUTTONS))
        self.assertEqual(on, bool(CP_SP.safetyParam & HyundaiSafetyFlagsSP.STOCK_CRUISE_BUTTONS))

  def test_needs_openpilot_longitudinal(self):
    CP, CP_SP = params_of(True, alpha_long=False)
    self.assertFalse(CP.openpilotLongitudinalControl)
    self.assertFalse(CP_SP.flags & HyundaiFlagsSP.STOCK_CRUISE_BUTTONS)
    self.assertFalse(CP_SP.safetyParam & HyundaiSafetyFlagsSP.STOCK_CRUISE_BUTTONS)

  def test_needs_blended_car(self):
    CP, CP_SP = params_of(True, candidate=CAR.HYUNDAI_IONIQ_5)
    self.assertFalse(CP.flags & HyundaiFlags.CAN_CANFD_BLENDED)
    self.assertFalse(CP_SP.flags & HyundaiFlagsSP.STOCK_CRUISE_BUTTONS)
    self.assertFalse(CP_SP.safetyParam & HyundaiSafetyFlagsSP.STOCK_CRUISE_BUTTONS)

  def test_bits_free(self):
    sp_bits = [v for k, v in vars(HyundaiSafetyFlagsSP).items() if k.isupper() and k != "STOCK_CRUISE_BUTTONS"]
    self.assertFalse(any(b & HyundaiSafetyFlagsSP.STOCK_CRUISE_BUTTONS for b in sp_bits))
    self.assertTrue(HyundaiSafetyFlagsSP.STOCK_CRUISE_BUTTONS < 2 ** 16)  # the panda's param is a uint16
    others = [f for f in HyundaiFlagsSP if f is not HyundaiFlagsSP.STOCK_CRUISE_BUTTONS]
    self.assertFalse(any(f & HyundaiFlagsSP.STOCK_CRUISE_BUTTONS for f in others))
    self.assertTrue(HyundaiFlagsSP.STOCK_CRUISE_BUTTONS < 2 ** 32)  # CarParamsSP.flags is a UInt32


if __name__ == "__main__":
  unittest.main()
