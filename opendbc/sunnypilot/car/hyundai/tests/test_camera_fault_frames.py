"""
fork (pal23sp), test switches: two frames of the muted driving unit that the front camera of the CAN/CAN FD blended car misses under openpilot
longitudinal control. HyundaiSendFcaIdle: the idle front collision frame 0x38d on bus 1. HyundaiSendCameraMotion: the motion frame 0x51 also on bus 2.
"""
import math
import unittest
from unittest import mock

from opendbc.car import Bus, structs
from opendbc.car.car_helpers import interfaces
from opendbc.car.hyundai.hyundaican import create_fca11_idle_can_canfd_blended
from opendbc.car.hyundai.hyundaicanfd import CanBus
from opendbc.car.hyundai.values import CAR, HyundaiFlags
from opendbc.sunnypilot.car.hyundai.tests.test_stock_like_acc import palisade_fingerprint
from opendbc.sunnypilot.car.hyundai.values import CAMERA_FAULT_TEST_FLAGS, HyundaiFlagsSP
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


def drive(CI, n=300, received=None):
  # received: {step: [(address, data, bus)]} from the CAN bus
  frames = []
  for i in range(n):
    t = int((i + 1) * 1e7)
    CI.update([(t, (received or {}).get(i, []))])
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
        if name != "ESCC":  # the param side already refuses; with ESCC the car controller does
          self.assertFalse(CI.CP_SP.flags & CAMERA_FAULT_TEST_FLAGS)

  def test_params_ignored_on_another_brand(self):
    CI = make_car({})
    CP, CP_SP = CI.CP, CI.CP_SP
    CP.brand = "toyota"  # all other conditions are met
    setup_interfaces(CI, CP, CP_SP, [{FCA: True}, {MOTION: True}], None, None)
    self.assertFalse(CP_SP.flags & CAMERA_FAULT_TEST_FLAGS)

  def _unit_frames(self, steps, bus=1, idle=False):
    dat = bytes.fromhex(REAL_IDLE_FRAMES[3] if idle else "00000900c03f7f42")
    return {i: [(0x38D, dat, bus)] for i in steps}

  def test_stops_when_the_unit_is_alive(self):
    # received later than 50 control frames after the first one, one frame is enough: both test frames stop for the rest of the drive, also after
    # the unit falls silent again. All other frames go on as before
    off = drive(make_car({}))
    for fca, motion in ((True, False), (False, True), (True, True)):
      for first, idle in ((51, False), (52, True), (150, False)):
        with self.subTest(fca=fca, motion=motion, first=first), mock.patch("opendbc.car.hyundai.carcontroller.carlog") as log:
          params = {FCA: fca, MOTION: motion}
          free = drive(make_car(params))
          self.assertEqual(log.error.call_count, 0)
          on = drive(make_car(params), received=self._unit_frames([first, first + 1, first + 7], idle=idle))
          self.assertEqual(on[:first], free[:first])
          self.assertEqual(on[first:], off[first:])
          self.assertEqual(log.error.call_count, 1)

  def test_goes_on_without_the_unit(self):
    # no latch: the unit's last frames in the first 50 control frames, our own sent frames (bus + 128, or + 192 when the panda blocks them),
    # 0x38d on another bus
    both = {FCA: True, MOTION: True}
    free = drive(make_car(both))
    self.assertEqual(sum(m[0] == 0x38D for step in free for m in step), 150)
    for name, received in (("first 0.5 s", self._unit_frames(range(51))), ("sent", self._unit_frames(range(300), 129)),
                           ("blocked", self._unit_frames(range(300), 193)), ("bus 0", self._unit_frames(range(300), 0)),
                           ("bus 2", self._unit_frames(range(300), 2))):
      with self.subTest(name):
        self.assertEqual(drive(make_car(both), received=received), free)

  def test_parser_entry(self):
    # 0x38d is in the parser only with a test switch on, without the alive check; nothing else is added, also not while driving
    def messages(params, received=None):
      CI = make_car(params)
      lists = [{bus: dict.fromkeys(cp.message_states) for bus, cp in CI.can_parsers.items()}]
      drive(CI, 120, received)
      return CI, lists + [{bus: dict.fromkeys(cp.message_states) for bus, cp in CI.can_parsers.items()}]

    _, off = messages({})
    self.assertFalse(any(0x38D in msgs for step in off for msgs in step.values()))
    for param in FLAGS:
      CI, on = messages({param: True}, self._unit_frames(range(60, 120)))
      for a, b in zip(off, on, strict=True):
        self.assertEqual(b[Bus.pt].keys() - a[Bus.pt].keys(), {0x38D})
        self.assertEqual(a[Bus.pt].keys() - b[Bus.pt].keys(), set())
        self.assertEqual(a[Bus.cam], b[Bus.cam])
      state = CI.can_parsers[Bus.pt].message_states[0x38D]
      self.assertTrue(state.ignore_alive)
      self.assertEqual(state.counter_fail, 0)  # no counter check in this DBC: the repeated counter is no error
      self.assertTrue(state.valid(math.inf, True))


if __name__ == "__main__":
  unittest.main()
