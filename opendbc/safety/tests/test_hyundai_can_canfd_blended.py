#!/usr/bin/env python3
"""Tests of the CAN/CAN FD blended paths of the Hyundai safety mode (2023 Palisade HDA2, safety param CAN_CANFD_BLENDED).

The blended car steers with the CAN FD LKAS message 0x50 on bus 0 and reads the classic powertrain messages
(EMS16, MDPS12, WHL_SPD11, TCS13, CLU11, BCM_PO_11, SCC12) on bus 1.

Tests marked "pins present behavior" assert what the safety code does today where it is questionable.
They are listed in the message of the commit that added this file; a fix of the safety code must update them.
"""
import functools
import unittest

from opendbc.testing import parameterized_class
from opendbc.can.dbc import DBC, hyundai_setup_signal
from opendbc.car.hyundai.values import HyundaiSafetyFlags
from opendbc.car.structs import CarParams
from opendbc.safety import DLC_TO_LEN
import opendbc.safety.tests.common as common
import opendbc.safety.tests.hyundai_common as hyundai_common
from opendbc.safety.tests.common import CANPackerSafety, MAX_WRONG_COUNTERS, make_msg
from opendbc.safety.tests.hyundai_common import Buttons, PREV_BUTTON_SAMPLES
from opendbc.safety.tests.libsafety import libsafety_py
from opendbc.sunnypilot.car.hyundai.values import HyundaiSafetyFlagsSP

BLENDED_DBC = "hyundai_palisade_2023_generated"

# the classic Hyundai CAN messages the blended car sends on bus 1, with the classic counters and checksums
CLASSIC_PT_ADDRS = (0x260, 0x251, 0x386, 0x394, 0x4F1, 0x391)

# sunnypilot safety param of the 2023 Palisade: LONG_MAIN_CRUISE_TOGGLEABLE | HAS_LDA_BUTTON = 6
SP_PALISADE = HyundaiSafetyFlagsSP.LONG_MAIN_CRUISE_TOGGLEABLE | HyundaiSafetyFlagsSP.HAS_LDA_BUTTON
SP_VARIANTS = [
  {"SAFETY_PARAM_SP": SP_PALISADE},
  {"SAFETY_PARAM_SP": HyundaiSafetyFlagsSP.DEFAULT},
  {"SAFETY_PARAM_SP": HyundaiSafetyFlagsSP.HAS_LDA_BUTTON},
]

# (addr, bus, len, frequency, ignore_checksum, ignore_counter, max_counter, ignore_quality_flag, ignore_frequency_check)
RX_GAS = ((0x260, 1, 8, 100, False, False, 3, True, False), (0x371, 0, 8, 100, True, True, 0, True, False))
RX_WHL_SPD = ((0x386, 1, 8, 50, False, False, 15, True, False),)
RX_TCS = ((0x394, 1, 8, 50, False, False, 7, True, False),)
RX_MDPS = ((0x251, 1, 8, 50, True, True, 0, True, False),)
RX_CLU11 = ((0x4F1, 1, 4, 50, True, False, 15, True, False),)
RX_SCC12 = ((0x421, 1, 8, 50, True, False, 15, True, False),)
RX_LDA_BUTTON = ((0x391, 1, 8, 50, True, True, 0, True, False),)


@functools.cache
def blended_dbc() -> DBC:
  """The Palisade DBC with the classic Hyundai CAN counters and checksums on the classic PT messages.

  The DBC parser computes no checksum for this DBC name, so the packer would send zero checksums and fixed
  counters on the classic messages. The signals are the same as in hyundai_can_generated, so the same setup is used.
  A private copy, since DBC() is cached and shared with the other tests.
  """
  dbc = DBC.__wrapped__(BLENDED_DBC)
  for addr in CLASSIC_PT_ADDRS:
    for sig in dbc.addr_to_msg[addr].sigs.values():
      hyundai_setup_signal(sig, dbc.name, 0)
  return dbc


class BlendedPacker(CANPackerSafety):
  def __init__(self):
    # no super().__init__(): it would load the shared, cached DBC instead of the copy above
    self.dbc = blended_dbc()
    self.counters = {}


def noisy(msg, keep_bits):
  """The frame with every bit set except keep_bits"""
  length = DLC_TO_LEN[msg[0].data_len_code]
  dat = bytearray(bytes(msg[0].data)[:length])
  for bit in range(length * 8):
    if bit not in keep_bits:
      dat[bit // 8] |= 1 << (bit % 8)
  return libsafety_py.make_CANPacket(msg[0].addr, msg[0].bus, bytes(dat))


class TestHyundaiCanCanfdBlendedBase(hyundai_common.HyundaiButtonBase, common.CarSafetyTest, common.DriverTorqueSteeringSafetyTest,
                                     common.SteerRequestCutSafetyTest):
  DBC = BLENDED_DBC
  SAFETY_MODEL = CarParams.SafetyModel.hyundai
  SAFETY_PARAM = HyundaiSafetyFlags.CAN_CANFD_BLENDED
  SAFETY_PARAM_SP: int = SP_PALISADE

  PT_BUS = 1  # the classic PT messages
  SCC_BUS = 1  # SCC12, read for the stock cruise state
  BUTTONS_TX_BUS = 1  # CLU11 button spam

  TX_MSGS = [[0x50, 0], [0x4F1, 1], [0x2A4, 0]]
  TX_CONFIG = [(0x50, 0, 16, True), (0x4F1, 1, 4, False), (0x2A4, 0, 24, True)]
  RX_CONFIG = [RX_GAS, RX_WHL_SPD, RX_TCS, RX_MDPS, RX_CLU11, RX_SCC12, RX_LDA_BUTTON]
  RELAY_MALFUNCTION_ADDRS = {0: (0x50, 0x2A4)}  # LKAS, CAM_0x2a4
  FWD_BLACKLISTED_ADDRS = {2: [0x50, 0x2A4]}
  STANDSTILL_THRESHOLD = 12  # 0.375 kph

  # HYUNDAI_LIMITS(384, 2, 3, 250)
  MAX_RATE_UP = 2
  MAX_RATE_DOWN = 3
  MAX_TORQUE_LOOKUP = [0], [384]
  MAX_RT_DELTA = 112
  DRIVER_TORQUE_ALLOWANCE = 250
  DRIVER_TORQUE_FACTOR = 2

  # safety around the steer request bit
  MIN_VALID_STEERING_FRAMES = 89
  MAX_INVALID_STEERING_FRAMES = 2

  def setUp(self):
    self._safety_param_sp = self.SAFETY_PARAM_SP
    super().setUp()
    self.packer = BlendedPacker()

  def _msg(self, name, bus, values):
    return self.packer.make_can_msg_safety(name, bus, values)

  def _torque_driver_msg(self, torque):
    return self._msg("MDPS12", self.PT_BUS, {"CR_Mdps_StrColTq": torque})

  def _torque_cmd_msg(self, torque, steer_req=1):
    return self._msg("LKAS", 0, {"StrTqReqVal": torque, "ActToiSta": steer_req})

  def _speed_msg(self, speed):
    # the safety reads two wheels, unscaled
    return self._msg("WHL_SPD11", self.PT_BUS, {f"WHL_SPD_{s}": speed * 0.03125 for s in ("FL", "RR")})

  def _user_brake_msg(self, brake):
    return self._msg("TCS13", self.PT_BUS, {"DriverOverride": 2 if brake else 0})

  def _user_gas_msg(self, gas):
    return self._msg("EMS16", self.PT_BUS, {"CF_Ems_AclAct": gas})

  def _pcm_status_msg(self, enable):
    # cruise engaged implies main on
    return self._msg("SCC12", self.SCC_BUS, {"ACCMode": 1 if enable else 0, "MainMode_ACC": 1})

  def _acc_state_msg(self, enable):
    return self._msg("SCC12", self.SCC_BUS, {"MainMode_ACC": enable})

  def _button_msg(self, buttons, main_button=0, bus=None):
    values = {"CF_Clu_CruiseSwState": buttons, "CF_Clu_CruiseSwMain": main_button}
    return self._msg("CLU11", self.PT_BUS if bus is None else bus, values)

  def _lkas_button_msg(self, enabled):
    return self._msg("BCM_PO_11", self.PT_BUS, {"LDA_BTN": enabled})

  def _main_cruise_button_msg(self, enabled):
    return self._button_msg(0, enabled)

  def _scc12_frame(self, data3=0, bus=None):
    """SCC12 with a valid counter and byte 3 (ACCMode bits 28-29, MainMode_ACC bit 27) as given"""
    msg = self._msg("SCC12", self.SCC_BUS if bus is None else bus, {})
    msg[0].data[3] = data3
    return msg

  def _tx_config(self):
    cfg = self.safety.safety_a.setup.current_safety_config
    return [(m.addr, m.bus, m.len, bool(m.check_relay)) for m in (cfg.tx_msgs[i] for i in range(cfg.tx_msgs_len))]

  def _rx_config(self):
    cfg = self.safety.safety_a.setup.current_safety_config
    return [tuple((m.addr, m.bus, m.len, m.frequency, bool(m.ignore_checksum), bool(m.ignore_counter), m.max_counter,
                   bool(m.ignore_quality_flag), bool(m.ignore_frequency_check)) for m in cfg.rx_checks[i].msg if m.addr != 0)
            for i in range(cfg.rx_checks_len)]

  def _set_param(self, param, sp):
    self._safety_param_sp = sp
    self.safety.set_current_safety_param_sp(sp)
    self.assertEqual(0, self.safety.set_safety_hooks(self.SAFETY_MODEL, param))
    self.safety.init_tests()

  # ***** configuration *****

  def test_safety_setup_flags(self):
    # the param selects the blended mode, and no other Hyundai variant
    setup = self.safety.safety_a.setup
    self.assertTrue(setup.hyundai_can_canfd_blended)
    self.assertEqual(bool(self.SAFETY_PARAM & HyundaiSafetyFlags.LONG), setup.hyundai_longitudinal)
    for flag in ("hyundai_camera_scc", "hyundai_escc", "hyundai_fcev_gas_signal", "hyundai_ev_gas_signal", "hyundai_hybrid_gas_signal",
                 "hyundai_alt_limits", "hyundai_alt_limits_2", "hyundai_non_scc", "hyundai_legacy"):
      self.assertFalse(getattr(setup, flag), flag)

  def test_tx_config(self):
    # the TX list is exactly this: address, bus, length and relay check
    self.assertEqual(self.TX_CONFIG, self._tx_config())
    self.assertEqual(sorted([a, b] for a, b, _, _ in self.TX_CONFIG), sorted(self.TX_MSGS))

  def test_rx_config(self):
    # the RX checks are exactly these: each message on its bus, with its length, rate, counter and checksum rules
    self.assertEqual(self.RX_CONFIG, self._rx_config())

  def test_rx_check_tests_use_bus_1(self):
    # the common RX tests (checksum, counter, signal bits) build their frames for the bus 1 PT messages.
    # E_EMS11 0x371 is not in the Palisade DBC, so they never send it
    built = {(m.addr, m.bus) for _, m, _ in self._rx_check_builders()}
    expected = {(alts[0][0], alts[0][1]) for alts in self.RX_CONFIG}
    self.assertEqual(expected, built)
    self.assertTrue(all(bus == 1 for _, bus in built))

  # ***** RX: the classic PT messages are read on bus 1 only *****

  def test_pt_msgs_read_on_bus_1_only(self):
    # gas, brake, wheel speed, driver torque, cruise buttons and the LDA button change the state only from bus 1
    checks = (
      ("gas", lambda: self._user_gas_msg(1), self.safety.get_gas_pressed_prev),
      ("brake", lambda: self._user_brake_msg(True), self.safety.get_brake_pressed_prev),
      ("moving", lambda: self._speed_msg(100), self.safety.get_vehicle_moving),
      ("driver torque max", lambda: self._torque_driver_msg(300), self.safety.get_torque_driver_max),
      ("driver torque min", lambda: self._torque_driver_msg(-300), lambda: -self.safety.get_torque_driver_min()),
      ("button", lambda: self._button_msg(Buttons.SET),
       lambda: PREV_BUTTON_SAMPLES - self.safety.safety_a.state.hyundai_last_button_interaction),
      ("main button", lambda: self._button_msg(Buttons.NONE, main_button=1),
       lambda: PREV_BUTTON_SAMPLES - self.safety.safety_a.state.hyundai_last_button_interaction),
      ("lda button", lambda: self._lkas_button_msg(True), lambda: self.safety.get_mads_button_press() == 1),
    )
    for name, build, get_state in checks:
      for bus in (0, 2, 3):
        with self.subTest(name, bus=bus):
          self.setUp()
          msg = build()
          msg[0].bus = bus
          self.assertTrue(self._rx(msg))
          self.assertFalse(get_state())
      with self.subTest(name, bus=1):
        self.setUp()
        self.assertTrue(self._rx(build()))
        self.assertTrue(get_state())

  def test_brake_pressed_values(self):
    # brake pressed is DriverOverride == 2 (TCS13 bits 45-46), any other value is released
    for override in range(4):
      self._rx(self._msg("TCS13", self.PT_BUS, {"DriverOverride": override}))
      self.assertEqual(override == 2, self.safety.get_brake_pressed_prev(), override)

  def test_other_gas_msgs_ignored(self):
    # without the EV or hybrid gas flags, E_EMS11 0x371 is no gas message, on any bus
    for bus in (0, 1, 2):
      self._rx(make_msg(bus, 0x371, dat=b"\xff" * 8))
      self.assertFalse(self.safety.get_gas_pressed_prev())

  def test_gas_rx_check_locks_to_0x371_on_bus_0(self):
    # pins present behavior: the gas RX check keeps the alternative E_EMS11 0x371 on bus 0. When that frame
    # comes first, the check locks to it, and EMS16 0x260 on bus 1 is no longer read, so a gas press is missed.
    # The 2023 Palisade sends no 0x371 on any bus (93 segments of 49 drive routes checked, 2026-09 to 2026-11)
    self.assertTrue(self._rx(make_msg(0, 0x371, dat=bytes(8))))
    self.assertTrue(self._rx(self._user_gas_msg(1)))
    self.assertFalse(self.safety.get_gas_pressed_prev())
    # and the other way round, 0x260 on bus 1 first keeps the check on EMS16
    self.setUp()
    self.assertTrue(self._rx(self._user_gas_msg(0)))
    self._rx(make_msg(0, 0x371, dat=bytes(8)))
    self.assertTrue(self._rx(self._user_gas_msg(1)))
    self.assertTrue(self.safety.get_gas_pressed_prev())

  def test_lda_button_read_without_has_lda_button_flag(self):
    # present behavior: the blended RX checks always hold the LDA button (BCM_PO_11 0x391 on bus 1), so the MADS
    # button works whatever HAS_LDA_BUTTON says. The non-blended radar-SCC modes read it only with the flag
    for sp in (HyundaiSafetyFlagsSP.DEFAULT, HyundaiSafetyFlagsSP.HAS_LDA_BUTTON):
      with self.subTest(sp=sp):
        self._set_param(self.SAFETY_PARAM, sp)
        self.safety.set_mads_params(True, False, False)
        self._rx(self._lkas_button_msg(True))
        self._rx(self._lkas_button_msg(False))
        self.assertTrue(self.safety.get_controls_allowed_lateral())
    self._set_param(self.SAFETY_PARAM, self.SAFETY_PARAM_SP)

  # ***** TX: steering on the CAN FD LKAS message 0x50 *****

  def test_steer_req_is_bit_52(self):
    # the steer request is bit 52 alone, the low bit of ActToiSta: 2 is no request, 3 is a request
    for act_toi, requested in ((0, False), (1, True), (2, False), (3, True)):
      with self.subTest(act_toi=act_toi):
        self.safety.init_tests()
        self.safety.set_controls_allowed(True)
        self._reset_torque_driver_measurement(0)
        self._set_prev_torque(self.MAX_RATE_UP)
        self.assertEqual(requested, self._tx(self._torque_cmd_msg(self.MAX_RATE_UP, steer_req=act_toi)))

  def test_steer_reads_only_torque_and_request(self):
    # the 0x50 check reads only StrTqReqVal (bits 41-51) and bit 52: with every other bit set, each decision is the same
    keep = set(range(41, 53))
    cases = (  # controls allowed, previous torque, torque, steer request, allowed
      (False, 0, 0, 1, True), (False, 0, 1, 1, False), (False, 0, -1, 1, False), (False, 0, 0, 0, True),
      (True, 0, 2, 1, True), (True, 0, 3, 1, False), (True, 0, -2, 1, True), (True, 0, -3, 1, False),
      (True, 384, 384, 1, True), (True, 384, 385, 1, False), (True, -384, -384, 1, True), (True, -384, -385, 1, False),
      (True, 100, 100, 0, False),
    )
    for controls, prev, torque, req, allowed in cases:
      for make in (lambda m: m, lambda m: noisy(m, keep)):
        with self.subTest(controls=controls, prev=prev, torque=torque, req=req):
          self.safety.init_tests()
          self.safety.set_controls_allowed(controls)
          self._reset_torque_driver_measurement(0)
          self._set_prev_torque(prev)
          self.assertEqual(allowed, self._tx(make(self._torque_cmd_msg(torque, req))))

  def test_tx_lengths(self):
    # the TX messages pass only at their exact length
    self.safety.set_controls_allowed(True)
    self.safety.set_cruise_engaged_prev(True)
    self._reset_torque_driver_measurement(0)
    frames = {
      (0x50, 0): (16, bytes(self._torque_cmd_msg(0)[0].data[0:16])),
      (0x2A4, 0): (24, bytes(24)),
      (0x4F1, 1): (4, bytes([Buttons.CANCEL, 0, 0, 0])),
    }
    for (addr, bus), (length, dat) in frames.items():
      for test_len in (4, 8, 12, 16, 20, 24, 32, 48, 64):
        with self.subTest(addr=hex(addr), length=test_len):
          dat_len = (dat + bytes(64))[:test_len]
          self.assertEqual(test_len == length, self._tx(libsafety_py.make_CANPacket(addr, bus, dat_len)))
      for other_bus in {0, 1, 2, 3} - {bus}:
        with self.subTest(addr=hex(addr), bus=other_bus):
          self.assertFalse(self._tx(libsafety_py.make_CANPacket(addr, other_bus, dat)))

  def test_classic_lkas_msgs_not_sent_on_bus_0(self):
    # LKAS11 0x340 and LFAHDA_MFC 0x485 are not sent on bus 0 or bus 2 in blended mode, at any length
    self.safety.set_controls_allowed(True)
    for addr in (0x340, 0x485):
      for bus in (0, 2):
        for length in (4, 8):
          self.assertFalse(self._tx(make_msg(bus, addr, length)), (hex(addr), bus, length))

  def test_cam_0x2a4_content_not_checked(self):
    # CAM_0x2a4 (lane line info for the HDA2 ADAS ECU) passes with any content, also without controls
    for controls in (False, True):
      self.safety.set_controls_allowed(controls)
      for dat in (bytes(24), b"\xff" * 24):
        self.assertTrue(self._tx(libsafety_py.make_CANPacket(0x2A4, 0, dat)))

  # ***** main cruise state sync, shared by both modes *****

  def test_steering_tx_does_not_touch_main_sync(self):
    # only SCC12 0x421 feeds the TX main cruise sync: LKAS and CAM_0x2a4 frames with bit 27 clear are no main-off mismatch
    self.safety.set_acc_main_on(True)
    self.safety.set_controls_allowed(True)
    self._reset_torque_driver_measurement(0)
    for _ in range(5):
      msg = noisy(self._torque_cmd_msg(0), set(range(41, 53)) | {27})
      self.assertTrue(self._tx(msg))
      self.assertTrue(self._tx(libsafety_py.make_CANPacket(0x2A4, 0, bytes(24))))
      self.assertEqual(0, self.safety.get_acc_main_on_mismatches())
    self.assertTrue(self.safety.get_acc_main_on())


@parameterized_class(SP_VARIANTS)
class TestHyundaiCanCanfdBlended(TestHyundaiCanCanfdBlendedBase):
  """Stock longitudinal, as on the 2023 Palisade: safety param CAN_CANFD_BLENDED (1024)"""

  @classmethod
  def setUpClass(cls):
    if cls.__name__ == "TestHyundaiCanCanfdBlended":
      raise unittest.SkipTest
    super().setUpClass()

  # ***** RX: cruise state from the blended SCC12 0x421 on bus 1 *****

  def test_scc12_cruise_and_main_bits(self):
    # cruise engaged is SCC12 bits 28-29 != 0 ((data[3] >> 4) & 3), main on is bit 27; every value of byte 3
    for data3 in range(256):
      self._rx(self._scc12_frame(data3))
      self.assertEqual(((data3 >> 4) & 3) != 0, self.safety.get_cruise_engaged_prev(), hex(data3))
      self.assertEqual(bool(data3 & 0x08), self.safety.get_acc_main_on(), hex(data3))

  def test_scc12_other_buses_ignored(self):
    # SCC12 on bus 0 or bus 2 neither engages nor disengages, nor changes main on
    for bus in (0, 2):
      with self.subTest(bus=bus):
        self.setUp()
        self._rx(self._button_msg(Buttons.SET))
        self._rx(self._scc12_frame(0x18, bus=bus))
        self.assertFalse(self.safety.get_controls_allowed())
        self.assertFalse(self.safety.get_cruise_engaged_prev())
        self.assertFalse(self.safety.get_acc_main_on())

        self._rx(self._scc12_frame(0x18))
        self.assertTrue(self.safety.get_controls_allowed())
        self.assertTrue(self.safety.get_acc_main_on())
        self._rx(self._scc12_frame(0x00, bus=bus))
        self.assertTrue(self.safety.get_controls_allowed())
        self.assertTrue(self.safety.get_cruise_engaged_prev())
        self.assertTrue(self.safety.get_acc_main_on())

  def test_button_press_on_other_bus_does_not_enable(self):
    # only a cruise button on bus 1 counts as the recent user press that cruise engagement needs
    for bus in (0, 2, 1):
      with self.subTest(bus=bus):
        for _ in range(PREV_BUTTON_SAMPLES):
          self._rx(self._button_msg(Buttons.NONE))
        self._rx(self._pcm_status_msg(False))
        msg = self._button_msg(Buttons.SET)
        msg[0].bus = bus
        self._rx(msg)
        self._rx(self._pcm_status_msg(True))
        self.assertEqual(bus == 1, self.safety.get_controls_allowed())
        self.safety.set_controls_allowed(False)

  def test_scc11_does_not_set_main_on(self):
    # SCC11 0x420 carries no main cruise state on blended cars: bit 0 neither sets nor clears main on, on any bus
    for bus in (0, 1, 2):
      self.assertTrue(self._rx(make_msg(bus, 0x420, dat=b"\xff" * 8)))
      self.assertFalse(self.safety.get_acc_main_on())
    self._rx(self._acc_state_msg(True))
    for bus in (0, 1, 2):
      self.assertTrue(self._rx(make_msg(bus, 0x420, dat=bytes(8))))
      self.assertTrue(self.safety.get_acc_main_on())

  def test_main_on_source_by_longitudinal_flag(self):
    # main on follows SCC12 bit 27 with stock longitudinal, and SCC12 never sets it with openpilot longitudinal
    for long in (False, True):
      param = self.SAFETY_PARAM | (HyundaiSafetyFlags.LONG if long else 0)
      for main_on in (True, False):
        with self.subTest(long=long, main_on=main_on):
          self._set_param(param, HyundaiSafetyFlagsSP.HAS_LDA_BUTTON)
          self.safety.set_acc_main_on(not main_on)
          self._rx(self._acc_state_msg(main_on))
          self.assertEqual(not main_on if long else main_on, self.safety.get_acc_main_on())
    self._set_param(self.SAFETY_PARAM, self.SAFETY_PARAM_SP)

  def test_scc12_checksum_not_checked(self):
    # the blended SCC12 checksum (byte 0, low byte of a CAN FD CRC) is not checked: any value is valid
    idx = [alts[0][0] for alts in self.RX_CONFIG].index(0x421)
    for checksum in range(256):
      msg = self._scc12_frame()
      msg[0].data[0] = checksum
      self.assertTrue(self._rx(msg), checksum)
      self.assertTrue(self.safety.safety_a.state.rx_status[idx].valid_checksum)

  def test_scc12_counter_is_byte_1_high_nibble(self):
    # the blended SCC12 counter is the high nibble of byte 1; the classic counter place (low nibble of byte 7) is not read
    idx = [alts[0][0] for alts in self.RX_CONFIG].index(0x421)
    for n in range(40):
      msg = self._scc12_frame()
      msg[0].data[7] = 0x05
      self.assertTrue(self._rx(msg), n)
      if n > 0:  # the first frame's counter has nothing to follow
        self.assertEqual(0, self.safety.safety_a.state.rx_status[idx].wrong_counters, n)

    self._reset_safety_hooks()
    results = []
    for n in range(MAX_WRONG_COUNTERS + 2):
      dat = bytearray(8)
      dat[1], dat[7] = 0x30, n & 0xF  # a stuck counter in byte 1, a counting byte 7
      results.append(self._rx(libsafety_py.make_CANPacket(0x421, 1, bytes(dat))))
    self.assertEqual([True] * (MAX_WRONG_COUNTERS - 1) + [False] * 3, results)

  # ***** TX: buttons and the messages a stock longitudinal blended car never sends *****

  def test_button_tx_values(self):
    # CLU11 on bus 1: RES (1) and SET (2) only with controls allowed, CANCEL (4) only with cruise engaged, nothing else
    for controls in (False, True):
      for cruise in (False, True):
        for button in range(8):
          for main_button in (0, 1):
            self.safety.set_controls_allowed(controls)
            self.safety.set_cruise_engaged_prev(cruise)
            expected = (button in (Buttons.RESUME, Buttons.SET) and controls) or (button == Buttons.CANCEL and cruise)
            msg = self._button_msg(button, main_button=main_button, bus=self.BUTTONS_TX_BUS)
            self.assertEqual(expected, self._tx(msg), (controls, cruise, button, main_button))

  def test_no_longitudinal_msgs(self):
    # with stock longitudinal no SCC, FCA, radar or UDS message is sent, on any bus
    self.safety.set_controls_allowed(True)
    for addr in (0x420, 0x421, 0x389, 0x38D, 0x483, 0x50A, 0x4A2, 0x51, 0x730, 0x7D0, 0x363, 0x398, 0x43A):
      for bus in range(4):
        for length in (8, 32):
          self.assertFalse(self._tx(make_msg(bus, addr, length)), (hex(addr), bus, length))


class TestHyundaiCanCanfdBlendedLong(hyundai_common.HyundaiLongitudinalBase, TestHyundaiCanCanfdBlendedBase):
  """openpilot longitudinal: safety param CAN_CANFD_BLENDED | LONG (1028). Only in a debug build (ALLOW_DEBUG),
  which the test library is. Not parameterized: two classes with this TX list would send each other's frames in
  test_tx_hook_on_wrong_safety_mode. HAS_LDA_BUTTON changes nothing in blended mode (see the stock class), and
  HyundaiLongitudinalBase sets LONG_MAIN_CRUISE_TOGGLEABLE itself where it matters"""
  SAFETY_PARAM = HyundaiSafetyFlags.CAN_CANFD_BLENDED | HyundaiSafetyFlags.LONG
  SAFETY_PARAM_SP = HyundaiSafetyFlagsSP.HAS_LDA_BUTTON

  TX_MSGS = [[0x50, 0], [0x4F1, 1], [0x2A4, 0], [0x51, 0], [0x51, 2], [0x730, 1], [0x340, 1], [0x485, 1], [0x420, 1], [0x421, 1],
             [0x389, 1], [0x38D, 1], [0x363, 1], [0x398, 1], [0x399, 1], [0x39A, 1], [0x39B, 1], [0x39C, 1], [0x43A, 1]]
  TX_CONFIG = [(0x50, 0, 16, True), (0x4F1, 1, 4, False), (0x2A4, 0, 24, True), (0x51, 0, 32, False), (0x51, 2, 32, False), (0x730, 1, 8, False),
               (0x340, 1, 8, False), (0x485, 1, 8, False), (0x420, 1, 8, False), (0x421, 1, 8, False), (0x389, 1, 8, False),
               (0x38D, 1, 8, False), (0x363, 1, 8, False), (0x398, 1, 8, False), (0x399, 1, 8, False), (0x39A, 1, 8, False),
               (0x39B, 1, 8, False), (0x39C, 1, 8, False), (0x43A, 1, 8, False)]
  # no SCC12 check: openpilot sends SCC12
  RX_CONFIG = [RX_GAS, RX_WHL_SPD, RX_TCS, RX_MDPS, RX_CLU11, RX_LDA_BUTTON]

  DISABLED_ECU_UDS_MSG = (0x730, 1)

  def _accel_msg(self, accel, accel_value=None):
    values = {"aReqRaw": accel, "aReqValue": accel if accel_value is None else accel_value}
    return self._msg("SCC11", 1, values)

  def _tx_acc_state_msg(self, enable):
    return self._msg("SCC12", 1, {"MainMode_ACC": enable})

  def test_button_sends(self):
    # buttons are not restricted with openpilot longitudinal
    for controls in (False, True):
      self.safety.set_controls_allowed(controls)
      for button in range(8):
        self.assertTrue(self._tx(self._button_msg(button, bus=self.BUTTONS_TX_BUS)))

  def test_lda_button_read_without_has_lda_button_flag(self):
    # present behavior: the blended long RX checks hold the LDA button too, whatever HAS_LDA_BUTTON says
    for sp in (HyundaiSafetyFlagsSP.DEFAULT, HyundaiSafetyFlagsSP.HAS_LDA_BUTTON):
      with self.subTest(sp=sp):
        self._set_param(self.SAFETY_PARAM, sp)
        self.assertEqual(self.RX_CONFIG, self._rx_config())
        self.safety.set_mads_params(True, False, False)
        self._rx(self._lkas_button_msg(True))
        self._rx(self._lkas_button_msg(False))
        self.assertTrue(self.safety.get_controls_allowed_lateral())
    self._set_param(self.SAFETY_PARAM, self.SAFETY_PARAM_SP)

  # ***** TX: acceleration on the blended SCC11 0x420 *****

  def test_accel_signals_checked_independently(self):
    # aReqRaw (bits 27-37) and aReqValue (bits 16-26) are each checked against the limits
    self.safety.set_controls_allowed(True)
    self.assertTrue(self._tx(self._accel_msg(0, accel_value=0)))
    for accel, accel_value in ((0, 2.01), (2.01, 0), (0, -3.51), (-3.51, 0), (2.0, 2.0), (-3.5, -3.5)):
      expected = -3.5 <= accel <= 2.0 and -3.5 <= accel_value <= 2.0
      self.assertEqual(expected, self._tx(self._accel_msg(accel, accel_value=accel_value)), (accel, accel_value))

  def test_accel_reads_only_accel_bits(self):
    # the 0x420 check reads only aReqValue and aReqRaw: the other bits, among them the classic SCC12 AEB places
    # (byte 2, bits 54-55), change no decision
    keep = set(range(16, 38))
    for controls in (False, True):
      for accel in (-3.6, -3.5, -1.0, 0.0, 0.01, 1.0, 2.0, 2.01):
        with self.subTest(controls=controls, accel=accel):
          self.safety.set_controls_allowed(controls)
          expected = accel == 0.0 or (controls and -3.5 <= accel <= 2.0)
          self.assertEqual(expected, self._tx(self._accel_msg(accel)))
          self.assertEqual(expected, self._tx(noisy(self._accel_msg(accel), keep)))

  def test_no_aeb_bits_on_blended_scc11(self):
    # the classic AEB bits are not read on the blended SCC11: ComfortBandUpper over bits 54-55 and a nonzero byte 2
    # (the low byte of aReqValue) pass
    self.safety.set_controls_allowed(True)
    for comfort_raw in (0, 4, 8, 12, 63):
      msg = self._msg("SCC11", 1, {"aReqRaw": 0.5, "aReqValue": 0.5, "ComfortBandUpper": comfort_raw * 0.02})
      self.assertNotEqual(0, msg[0].data[2])
      self.assertTrue(self._tx(msg), comfort_raw)

  def test_scc12_tx_not_accel_checked(self):
    # the blended SCC12 0x421 carries no acceleration: it passes with any content, also without controls,
    # including bytes that read as a large accel or AEB in the classic SCC12 layout
    for controls in (False, True):
      self.safety.set_controls_allowed(controls)
      for dat in (bytes(8), b"\xff" * 8, bytes([0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xC0, 0])):
        self.assertTrue(self._tx(libsafety_py.make_CANPacket(0x421, 1, dat)), (controls, dat.hex()))

  # ***** TX: main cruise sync *****

  def test_scc11_tx_does_not_sync_main(self):
    # only SCC12 bit 27 feeds the TX main cruise sync on blended cars: SCC11 bit 0 (a checksum bit) is not read
    self.safety.set_acc_main_on(True)
    self.safety.set_controls_allowed(True)
    self.assertTrue(self._tx(self._tx_acc_state_msg(True)))
    for _ in range(5):
      msg = self._accel_msg(0.5)
      self.assertEqual(0, msg[0].data[0] & 1)
      self.assertTrue(self._tx(msg))
      self.assertTrue(self.safety.get_acc_main_on())
      self.assertEqual(0, self.safety.get_acc_main_on_mismatches())

  # ***** RX: openpilot owns the cruise state *****

  def test_scc12_rx_ignored(self):
    # with openpilot longitudinal SCC12 on bus 1 is not read: it neither disengages nor changes main on
    self.safety.set_controls_allowed(True)
    self.safety.set_acc_main_on(True)
    for data3 in (0x00, 0x08, 0x18, 0x30):
      self.assertTrue(self._rx(self._scc12_frame(data3)))
      self.assertTrue(self.safety.get_controls_allowed())
      self.assertTrue(self.safety.get_acc_main_on())
      self.assertFalse(self.safety.get_cruise_engaged_prev())

  # ***** TX: the other messages of the long TX list *****

  def test_uds_only_tester_present(self):
    # 0x730 on bus 1 carries only tester present; 0x7D0, the classic radar UDS address, is not sent
    tester_present = b"\x02\x3E\x80\x00\x00\x00\x00\x00"
    self.assertTrue(self._tx(libsafety_py.make_CANPacket(0x730, 1, tester_present)))
    for dat in (b"\x02\x10\x03\x00\x00\x00\x00\x00", b"\x02\x3E\x00\x00\x00\x00\x00\x00", b"\x02\x3E\x80\x00\x00\x00\x00\x01"):
      self.assertFalse(self._tx(libsafety_py.make_CANPacket(0x730, 1, dat)))
    for bus in range(4):
      self.assertFalse(self._tx(libsafety_py.make_CANPacket(0x7D0, bus, tester_present)))
      if bus != 1:
        self.assertFalse(self._tx(libsafety_py.make_CANPacket(0x730, bus, tester_present)))

  def test_hud_and_radar_msgs_not_checked(self):
    # the HUD, radar replacement and ADRV messages pass with any content, also without controls
    self.safety.set_controls_allowed(False)
    for addr, bus, length in ((0x485, 1, 8), (0x389, 1, 8), (0x363, 1, 8), (0x398, 1, 8), (0x399, 1, 8), (0x39A, 1, 8),
                              (0x39B, 1, 8), (0x39C, 1, 8), (0x43A, 1, 8), (0x51, 0, 32), (0x51, 2, 32)):
      for dat in (bytes(length), b"\xff" * length):
        self.assertTrue(self._tx(libsafety_py.make_CANPacket(addr, bus, dat)), hex(addr))

  def test_following_distance_bar_fields_not_checked(self):
    # the bar is in SCC12 TauGapSet (4 bits, bits 37-40: byte 4 bits 5-7 and byte 5 bit 0; the car's own cruise sends bar + 5 = 6-9, openpilot too)
    # and in the gap field of the radar's 0x398 (byte 5 = 0x45 | bar << 3, bars 1-4, 0x4d 0x55 0x5d 0x65 in the car's own frames): neither is looked
    # at, with or without controls (the stock-like cruise sends bar 4 in the second)
    for controls in (False, True):
      self.safety.set_controls_allowed(controls)
      for tau_gap in range(16):
        dat = bytearray(8)
        dat[4] = (tau_gap & 7) << 5
        dat[5] = tau_gap >> 3
        self.assertTrue(self._tx(libsafety_py.make_CANPacket(0x421, 1, bytes(dat))), (controls, tau_gap))
      for bar in range(8):
        dat = bytearray(8)
        dat[4], dat[5] = 0x80, 0x45 | bar << 3
        self.assertTrue(self._tx(libsafety_py.make_CANPacket(0x398, 1, bytes(dat))), (controls, bar))

  def test_fca11_only_idle(self):
    # FCA11 0x38D can command emergency braking: only the idle frame of the car's own unit passes (bytes 2-7 are 00 00 c0 3f 7f 00, byte 1 is
    # the counter in the high nibble), on bus 1 with 8 bytes. The decision does not depend on controls
    def tx(dat, bus=1):
      return self._tx(libsafety_py.make_CANPacket(0x38D, bus, bytes(dat)))

    idle = bytes.fromhex("8d000000c03f7f00")
    for controls in (False, True):
      self.safety.set_controls_allowed(controls)
      for byte_0 in (0x00, 0x8D, 0xFF):  # the checksum is not checked
        for counter in range(16):
          self.assertTrue(tx([byte_0, counter << 4, *idle[2:]]))
      for bit in list(range(8, 12)) + list(range(16, 64)):  # each single bit outside the checksum and the counter
        dat = bytearray(idle)
        dat[bit // 8] ^= 1 << (bit % 8)
        self.assertFalse(tx(dat), bit)
      for byte in range(2, 8):  # each byte with every other value
        for value in set(range(256)) - {idle[byte]}:
          dat = bytearray(idle)
          dat[byte] = value
          self.assertFalse(tx(dat), (byte, value))
      for hexdat in ("0000000000000000", "ffffffffffffffff",
                     "8d000000c03f7f10",  # the car's own frame with the side object bit 60
                     "00000900c03f7f42", "00000800c03f7f40",  # byte 2 and byte 7 as in the car's own braking events
                     "8d000000c03f7e00"):  # get_fca11_values() in hyundaican.py
        self.assertFalse(tx(bytes.fromhex(hexdat)), hexdat)
      for bus in (0, 2, 3):
        self.assertFalse(tx(idle, bus))
      for length in (4, 16, 32):
        self.assertFalse(tx((idle + bytes(32))[:length]))
    self.assertFalse(self._tx(self._msg("FCA11", 1, {"aeb_cmd_act": 1, "fca_cmd_act": 1, "cr_vsm_deccmd": 255})))

  def test_adrv_0x51_to_the_camera(self):
    # openpilot sends 0x51 on bus 0 (radar) and bus 2 (front camera), 32 bytes only; stock longitudinal: test_no_longitudinal_msgs
    for bus in range(4):
      for length in (8, 24, 32, 48):
        self.assertEqual(bus in (0, 2) and length == 32, self._tx(make_msg(bus, 0x51, length)), (bus, length))

  def test_adrv_0x51_is_forwarded_and_no_relay_malfunction(self):
    # the TX entry on bus 2 blocks no forwarding, and 0x51 on any bus is no relay malfunction, with and without openpilot longitudinal
    for param in (HyundaiSafetyFlags.CAN_CANFD_BLENDED, self.SAFETY_PARAM):
      with self.subTest(param=param):
        self._set_param(param, self.SAFETY_PARAM_SP)
        self.safety.set_timer(0)
        for _ in range(3):  # past the relay transition time
          self.safety.safety_tick()
        for bus, dest in ((0, 2), (2, 0), (1, -1)):
          self.assertEqual(dest, self.safety.safety_fwd_hook(bus, 0x51))
          self._rx(make_msg(bus, 0x51, 32))
          self.assertFalse(self.safety.get_relay_malfunction())
        self._rx(make_msg(0, 0x50, 16))  # the relay check itself is live
        self.assertTrue(self.safety.get_relay_malfunction())
    self._set_param(self.SAFETY_PARAM, self.SAFETY_PARAM_SP)

  def test_lkas11_bus_1_not_checked(self):
    # pins present behavior: LKAS11 0x340 on bus 1 is not torque-checked in blended mode (`&& !blended`).
    # It passes without controls with a steer request and a torque far above the limit
    self.safety.set_controls_allowed(False)
    dat = bytearray(8)
    raw = 1024 + 1000  # CR_Lkas_StrToqReq, bits 16-26
    dat[2], dat[3] = raw & 0xFF, (raw >> 8) | 0x08  # CF_Lkas_ActToi, bit 27
    self.assertTrue(self._tx(libsafety_py.make_CANPacket(0x340, 1, bytes(dat))))
    self.assertFalse(self._tx(libsafety_py.make_CANPacket(0x340, 0, bytes(dat))))


class TestHyundaiCanCanfdBlendedStockButtons(unittest.TestCase):
  """fork (pal23sp): cruise buttons like the car's own cruise under openpilot longitudinal (SP bit STOCK_CRUISE_BUTTONS).
  A plain TestCase, not a SafetyTest: a second class with the long TX list would fail test_tx_hook_on_wrong_safety_mode.
  The scenarios match openpilot/sunnypilot/selfdrive/selfdrived/tests/test_stock_cruise_buttons.py (S1 to S8)."""
  SAFETY_PARAM = HyundaiSafetyFlags.CAN_CANFD_BLENDED | HyundaiSafetyFlags.LONG
  SP_ON = HyundaiSafetyFlagsSP.LONG_MAIN_CRUISE_TOGGLEABLE | HyundaiSafetyFlagsSP.HAS_LDA_BUTTON | HyundaiSafetyFlagsSP.STOCK_CRUISE_BUTTONS
  SP_OFF = HyundaiSafetyFlagsSP.LONG_MAIN_CRUISE_TOGGLEABLE | HyundaiSafetyFlagsSP.HAS_LDA_BUTTON

  def setUp(self):
    self.safety = libsafety_py.libsafety
    self.packer = BlendedPacker()
    self._setup(self.SP_ON)

  def tearDown(self):
    self.assertFalse(self.safety.safety_redundancy_fault)
    self.assertEqual(common.state_buffer("safety_a")[:], common.state_buffer("safety_b")[:])

  def _setup(self, sp):
    self.safety.set_current_safety_param_sp(sp)
    self.assertEqual(0, self.safety.set_safety_hooks(CarParams.SafetyModel.hyundai, self.SAFETY_PARAM))
    self.safety.init_tests()
    self.safety.safety_heartbeat(False)

  def _btn(self, button=Buttons.NONE, main=0):
    msg = self.packer.make_can_msg_safety("CLU11", 1, {"CF_Clu_CruiseSwState": button, "CF_Clu_CruiseSwMain": main})
    self.assertTrue(self.safety.safety_rx_hook(msg))

  def _main_press(self):
    self._btn(main=1)
    self._btn()

  def _allowed(self):
    return self.safety.get_controls_allowed()

  def _engaged(self):
    """openpilot engaged: controls allowed and the heartbeat says engaged"""
    self.safety.set_controls_allowed(True)
    self.safety.safety_heartbeat(True)

  def _paused(self):
    self.safety.set_controls_allowed(False)
    self.safety.safety_heartbeat(False)

  def test_s1_main_on_engages_main_off_exits(self):
    self._btn()
    self.assertFalse(self.safety.get_acc_main_on())
    self.safety.set_heartbeat_engaged_mismatches(2)
    self._btn(main=1)  # press edge
    self.assertTrue(self.safety.get_acc_main_on())
    self.assertTrue(self._allowed())
    self.assertEqual(0, self.safety.get_heartbeat_engaged_mismatches())
    for _ in range(5):  # held: no second toggle
      self._btn(main=1)
    self._btn()
    self.assertTrue(self._allowed() and self.safety.get_acc_main_on())
    self._btn(main=1)  # main off
    self.assertFalse(self.safety.get_acc_main_on())
    self.assertFalse(self._allowed())
    self._btn()
    self.assertFalse(self._allowed())

  def test_s2_pause_while_engaged_exits_no_reentry(self):
    self._main_press()
    self._engaged()
    self._btn(Buttons.CANCEL)
    self.assertFalse(self._allowed())
    self._btn(Buttons.NONE)
    self.assertFalse(self._allowed())

  def test_s3_resume_while_paused_enters_on_release(self):
    self._main_press()
    self._paused()
    self.safety.set_heartbeat_engaged_mismatches(2)
    self._btn(Buttons.CANCEL)
    self.assertFalse(self._allowed())
    self._btn(Buttons.NONE)
    self.assertTrue(self._allowed())
    self.assertEqual(0, self.safety.get_heartbeat_engaged_mismatches())

  def test_s4_allowed_without_heartbeat_enters_on_release(self):
    # the panda still allows (heartbeat window), openpilot is not engaged: the press is a resume
    self.safety.set_controls_allowed(True)
    self.safety.safety_heartbeat(False)
    self._btn(Buttons.CANCEL)
    self.assertFalse(self._allowed())
    self._btn(Buttons.NONE)
    self.assertTrue(self._allowed())

  def test_s5_held_press_stays_exited(self):
    for engaged in (True, False):
      with self.subTest(engaged=engaged):
        self._engaged() if engaged else self._paused()
        self._btn(Buttons.CANCEL)
        for _ in range(100):  # 2 s held; the heartbeat state does not change the latch while held
          self.safety.safety_heartbeat(not engaged)
          self._btn(Buttons.CANCEL)
          self.assertFalse(self._allowed())
          self.safety.set_controls_allowed(True)  # anything that allows meanwhile is cleared by the held button
          self._btn(Buttons.CANCEL)
          self.assertFalse(self._allowed())
        self._btn(Buttons.NONE)
        self.assertEqual(not engaged, self._allowed())
        self._btn(Buttons.NONE)
        self.assertEqual(not engaged, self._allowed())

  def test_s5_release_into_another_button(self):
    # CANCEL straight into SET or RESUME (one stalk value): the release still resumes, the other button's own release enters as before
    for nxt in (Buttons.SET, Buttons.RESUME):
      with self.subTest(nxt=nxt):
        self._paused()
        self._btn(Buttons.CANCEL)
        self._btn(nxt)
        self.assertTrue(self._allowed())
        self._btn(Buttons.NONE)
        self.assertTrue(self._allowed())

  def test_s6_brake_while_moving_after_resume_exits(self):
    speed = self.packer.make_can_msg_safety("WHL_SPD11", 1, {"WHL_SPD_FL": 10, "WHL_SPD_RR": 10})
    self.assertTrue(self.safety.safety_rx_hook(speed))
    self.assertTrue(self.safety.get_vehicle_moving())
    self._paused()
    self._btn(Buttons.CANCEL)
    self._btn(Buttons.NONE)
    self.assertTrue(self._allowed())
    brake = self.packer.make_can_msg_safety("TCS13", 1, {"DriverOverride": 2})
    self.assertTrue(self.safety.safety_rx_hook(brake))
    self.assertFalse(self._allowed())

  def test_s7_bit_off_is_today(self):
    self._setup(self.SP_OFF)
    self._btn()
    self._btn(main=1)
    self.assertTrue(self.safety.get_acc_main_on())
    self.assertFalse(self._allowed())  # main only toggles
    self._btn()
    self._paused()
    self._btn(Buttons.CANCEL)
    self._btn(Buttons.NONE)
    self.assertFalse(self._allowed())  # pause/resume never enters
    self.safety.set_controls_allowed(True)
    self._btn(main=1)
    self.assertFalse(self.safety.get_acc_main_on())
    self.assertTrue(self._allowed())  # main off does not exit (the heartbeat does)

  def test_s8_main_not_toggleable_nothing(self):
    self._setup(HyundaiSafetyFlagsSP.STOCK_CRUISE_BUTTONS)
    self._btn()
    self._btn(main=1)
    self.assertFalse(self.safety.get_acc_main_on())
    self.assertFalse(self._allowed())

  def test_latch_reset_by_safety_mode_init(self):
    self._paused()
    self._btn(Buttons.CANCEL)
    self._setup(self.SP_ON)  # a new safety mode while the button is held
    self._btn(Buttons.NONE)
    self.assertFalse(self._allowed())


if __name__ == "__main__":
  unittest.main()
