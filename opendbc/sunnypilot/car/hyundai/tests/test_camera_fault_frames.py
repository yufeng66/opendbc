"""
fork (pal23sp), test switches: two frames of the muted driving unit that the front camera of the CAN/CAN FD blended car misses under openpilot
longitudinal control. HyundaiSendFcaIdle: the idle front collision frame 0x38d on bus 1. HyundaiSendCameraMotion: the motion frame 0x51 also on bus 2.
"""
import unittest

from opendbc.car import structs
from opendbc.car.car_helpers import interfaces
from opendbc.car.hyundai.hyundaican import create_fca11_idle_can_canfd_blended
from opendbc.car.hyundai.hyundaicanfd import CanBus
from opendbc.car.hyundai.values import CAR, HyundaiFlags
from opendbc.sunnypilot.car.hyundai.tests.test_stock_like_acc import palisade_fingerprint
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP
from opendbc.sunnypilot.car.interfaces import setup_interfaces

FCA, MOTION = "HyundaiSendFcaIdle", "HyundaiSendCameraMotion"
FLAGS = {FCA: HyundaiFlagsSP.SEND_FCA_IDLE, MOTION: HyundaiFlagsSP.SEND_CAMERA_MOTION}

# The driving unit's own idle 0x38d for counter 0-14, received on bus 1 with the unit alive: the same 15 frames on a 2023 Palisade and a 2023 Telluride
REAL_IDLE_FRAMES = ("8d000000c03f7f00", "34100000c03f7f00", "e2200000c03f7f00", "5b300000c03f7f00", "53400000c03f7f00",
                    "ea500000c03f7f00", "3c600000c03f7f00", "85700000c03f7f00", "2c800000c03f7f00", "95900000c03f7f00",
                    "43a00000c03f7f00", "fab00000c03f7f00", "f2c00000c03f7f00", "4bd00000c03f7f00", "9de00000c03f7f00")


def make_car(params, mode="0", alpha_long=True, candidate=CAR.HYUNDAI_PALISADE_2023, escc=False, force_long=False):
  fp = palisade_fingerprint(False, True)
  CarInterface = interfaces[candidate]
  CP = CarInterface.get_params(candidate, fp, [], alpha_long, False, False)
  CP_SP = CarInterface.get_params_sp(CP, candidate, fp, [], alpha_long, False, False)
  if escc:
    CP_SP.flags |= HyundaiFlagsSP.ENHANCED_SCC.value
  if force_long:
    CP.openpilotLongitudinalControl = True
  setup_interfaces(CarInterface, CP, CP_SP, [{"RadarTracks": "2"}, {"HyundaiStockLikeAcc": mode}] + [{k: v} for k, v in params.items()], None, None)
  return CarInterface(CP, CP_SP)


def drive(CI, n=300):
  frames = []
  for i in range(n):
    t = int((i + 1) * 1e7)
    CI.update([(t, [])])
    _, sends = CI.apply(structs.CarControl(enabled=i > 100).as_reader(), structs.CarControlSP(), t)
    CI.update_after_send()
    frames.append([(m[0], bytes(m[1]), m[2]) for m in sends])
  return frames


class TestCameraFaultFrames(unittest.TestCase):
  def test_idle_frame_is_the_cars_own(self):
    CAN = CanBus(make_car({}).CP)
    for idx in range(40):
      self.assertEqual(create_fca11_idle_can_canfd_blended(CAN, idx), (0x38D, bytes.fromhex(REAL_IDLE_FRAMES[idx % 15]), 1))

  def test_params_set_only_their_flag(self):
    ref = make_car({}).CP_SP
    for param, flag in FLAGS.items():
      for value, on in ((True, True), ("1", True), (b"1", True), (False, False), ("0", False), ("x", False), (None, False)):
        with self.subTest(param=param, value=value):
          CP_SP = make_car({param: value}).CP_SP
          self.assertEqual(CP_SP.flags, ref.flags | (flag if on else 0))
          self.assertEqual(CP_SP.safetyParam, ref.safetyParam)
      self.assertFalse(any(f & flag for f in HyundaiFlagsSP if f is not flag))

  def test_sent_frames(self):
    # in every cruise controller mode: all other frames stay as they are, in the same order
    for mode in ("0", "1", "3"):
      off = drive(make_car({}, mode))
      self.assertFalse(any(m[0] == 0x38D or (m[0] == 0x51 and m[2] != 0) for step in off for m in step))
      for fca, motion in ((True, False), (False, True), (True, True)):
        with self.subTest(mode=mode, fca=fca, motion=motion):
          on = drive(make_car({FCA: fca, MOTION: motion}, mode))
          for i, (a, b) in enumerate(zip(off, on, strict=True)):
            self.assertEqual(a, [m for m in b if m[0] != 0x38D and (m[0], m[2]) != (0x51, 2)])
            # 0x38d: 50 Hz from the first control frame on, counter in sequence
            self.assertEqual([m for m in b if m[0] == 0x38D],
                             [(0x38D, bytes.fromhex(REAL_IDLE_FRAMES[i // 2 % 15]), 1)] if fca and i % 2 == 0 else [])
            # 0x51: the bytes of the bus 0 frame, at 100 Hz
            radar = [m[1] for m in b if (m[0], m[2]) == (0x51, 0)]
            self.assertEqual(len(radar), 1)
            self.assertEqual([m[1] for m in b if (m[0], m[2]) == (0x51, 2)], radar if motion else [])

  def test_never_with_the_unit_alive(self):
    # the car's own cruise, an ESCC board (the unit is not muted), another car: neither frame, even with both params on
    both = {FCA: True, MOTION: True}
    for name, kwargs in (("stock longitudinal", {"alpha_long": False}), ("ESCC", {"escc": True}),
                         ("not blended", {"candidate": CAR.HYUNDAI_IONIQ_5, "force_long": True})):
      with self.subTest(name):
        CI = make_car(both, **kwargs)
        self.assertEqual(CI.CP.openpilotLongitudinalControl, name != "stock longitudinal")
        self.assertEqual(bool(CI.CP.flags & HyundaiFlags.CAN_CANFD_BLENDED), name != "not blended")
        self.assertEqual(drive(CI, 100), drive(make_car({}, **kwargs), 100))


if __name__ == "__main__":
  unittest.main()
