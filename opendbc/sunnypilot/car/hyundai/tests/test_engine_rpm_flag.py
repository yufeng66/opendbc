"""
fork (pal23sp): the param RoundGauges sets HyundaiFlagsSP.ENGINE_RPM, only on the 2023 Palisade: EMS_366 is read into
carState.deprecated.engineRpm, and it can not make canValid false.
"""
import unittest

from opendbc.car import Bus
from opendbc.car.car_helpers import interfaces
from opendbc.car.hyundai.values import CAR
from opendbc.sunnypilot.car.hyundai.tests.test_stock_like_acc import palisade_fingerprint
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP
from opendbc.sunnypilot.car.interfaces import setup_interfaces

EMS_366 = 0x366


def make_ci(value, candidate=CAR.HYUNDAI_PALISADE_2023):
  fp = palisade_fingerprint(False, True)
  CarInterface = interfaces[candidate]
  CP = CarInterface.get_params(candidate, fp, [], True, False, False)
  CP_SP = CarInterface.get_params_sp(CP, candidate, fp, [], True, False, False)
  setup_interfaces(CarInterface, CP, CP_SP, [] if value is None else [{"RoundGauges": value}], None, None)
  return CarInterface(CP, CP_SP)


class TestEngineRpmFlag(unittest.TestCase):
  def test_param_sets_only_the_flag(self):
    ref = make_ci(None)
    for value, on in ((True, True), ("1", True), (b"1", True), (False, False), ("0", False), ("x", False)):
      with self.subTest(value=value):
        CI = make_ci(value)
        self.assertEqual(CI.CP_SP.flags, ref.CP_SP.flags | (HyundaiFlagsSP.ENGINE_RPM if on else 0))
        self.assertEqual(CI.CP_SP.safetyParam, ref.CP_SP.safetyParam)
        self.assertEqual(repr(CI.CP), repr(ref.CP))

  def test_no_effect_on_other_platforms(self):
    for candidate in CAR:
      if candidate != CAR.HYUNDAI_PALISADE_2023:
        with self.subTest(candidate=candidate):
          self.assertEqual(repr(make_ci(True, candidate).CP_SP), repr(make_ci(None, candidate).CP_SP))

  def test_message_and_value(self):
    for on in (False, True):
      with self.subTest(on=on):
        CI = make_ci(on)
        ret, _ = CI.update([(1, [(EMS_366, bytes.fromhex("01e01501003500"), 1)])])  # a frame from a drive log, 7 bytes
        states = CI.can_parsers[Bus.pt].message_states
        self.assertEqual(EMS_366 in states, on)
        self.assertEqual(ret.deprecated.engineRpm, 1400. if on else 0.)
        if on:  # never seen or gone for long: still valid, unlike the messages the car needs
          self.assertTrue(states[EMS_366].valid(int(1e12), False))
          self.assertEqual([EMS_366], [a for a, s in states.items() if s.ignore_alive])

  def test_bit_free(self):
    others = [f for f in HyundaiFlagsSP if f is not HyundaiFlagsSP.ENGINE_RPM]
    self.assertFalse(any(f & HyundaiFlagsSP.ENGINE_RPM for f in others))
    self.assertLess(HyundaiFlagsSP.ENGINE_RPM, 2 ** 32)  # CarParamsSP.flags is a UInt32


if __name__ == "__main__":
  unittest.main()
