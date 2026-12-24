#!/usr/bin/env python3
import math
import unittest
from types import SimpleNamespace
import numpy as np
from collections.abc import Callable

from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, HondaSafetyFlags
from opendbc.car.lateral import AngleSteeringLimitsVM, apply_steer_angle_limits_vm, get_max_angle_delta_vm, get_max_angle_vm
from opendbc.car.vehicle_model import VehicleModel
from opendbc.safety.tests.libsafety import libsafety_py
import opendbc.safety.tests.common as common
from opendbc.car.structs import CarParams
from opendbc.safety.tests.common import MAX_SAMPLE_VALS, MAX_WRONG_COUNTERS, RT_INTERVAL
from opendbc.safety.tests.gas_interceptor_common import GasInterceptorSafetyTest

from opendbc.sunnypilot.car.honda.values_ext import HondaSafetyFlagsSP

HONDA_N_COMMON_TX_MSGS = [[0xE4, 0], [0x194, 0], [0x1FA, 0], [0x30C, 0], [0x33D, 0]]
class Btn:
  NONE = 0
  MAIN = 1
  CANCEL = 2
  SET = 3
  RESUME = 4

# Honda safety has several different configurations tested here:
#  * Nidec
#    * normal (PCM-enable)
#    * alt SCM messages  (PCM-enable)
#    * gas interceptor (button-enable)
#    * gas interceptor with alt SCM messages (button-enable)
#  * Bosch
#    * Bosch with Longitudinal Support
#  * Bosch Radarless
#    * Bosch Radarless with Longitudinal Support
class HondaButtonEnableBase(common.CarSafetyTest):
  _acc_state_msg: Callable[..., libsafety_py.CANPacket]
  _button_msg: Callable[..., libsafety_py.CANPacket]

  # override these inherited tests since we're using button enable
  def test_disable_control_allowed_from_cruise(self):
    pass

  def test_enable_control_allowed_from_cruise(self):
    pass

  def test_cruise_engaged_prev(self):
    pass

  def test_buttons_with_main_off(self):
    for btn in (Btn.SET, Btn.RESUME, Btn.CANCEL):
      self.safety.set_controls_allowed(1)
      self._rx(self._acc_state_msg(False))
      self._rx(self._button_msg(btn, main_on=False))
      self.assertFalse(self.safety.get_controls_allowed())

  def test_set_resume_buttons(self):
    """
      Both SET and RES should enter controls allowed on their falling edge.
    """
    for main_on in (True, False):
      self._rx(self._acc_state_msg(main_on))
      for btn_prev in range(8):
        for btn_cur in range(8):
          self._rx(self._button_msg(Btn.NONE))
          self.safety.set_controls_allowed(0)
          for _ in range(10):
            self._rx(self._button_msg(btn_prev))
            self.assertFalse(self.safety.get_controls_allowed())

          # should enter controls allowed on falling edge and not transitioning to cancel or main
          should_enable = (main_on and
                           btn_cur != btn_prev and
                           btn_prev in (Btn.RESUME, Btn.SET) and
                           btn_cur not in (Btn.CANCEL, Btn.MAIN))

          self._rx(self._button_msg(btn_cur, main_on=main_on))
          self.assertEqual(should_enable, self.safety.get_controls_allowed(), msg=f"{main_on=} {btn_prev=} {btn_cur=}")

  def test_main_cancel_buttons(self):
    """
      Both MAIN and CANCEL should exit controls immediately.
    """
    for btn in (Btn.MAIN, Btn.CANCEL):
      self.safety.set_controls_allowed(1)
      self._rx(self._button_msg(btn, main_on=True))
      self.assertFalse(self.safety.get_controls_allowed())


class HondaPcmEnableBase(common.CarSafetyTest):
  _acc_state_msg: Callable[..., libsafety_py.CANPacket]
  _button_msg: Callable[..., libsafety_py.CANPacket]

  def test_buttons(self):
    """
      Buttons should only cancel in this configuration,
      since our state is tied to the PCM's cruise state.
    """
    for controls_allowed in (True, False):
      for main_on in (True, False):
        # not a valid state
        if controls_allowed and not main_on:
          continue

        for btn in (Btn.SET, Btn.RESUME, Btn.CANCEL):
          self.safety.set_controls_allowed(controls_allowed)
          self._rx(self._acc_state_msg(main_on))

          # btn + none for falling edge
          self._rx(self._button_msg(btn, main_on=main_on))
          self._rx(self._button_msg(Btn.NONE, main_on=main_on))

          if btn == Btn.CANCEL:
            self.assertFalse(self.safety.get_controls_allowed())
          else:
            self.assertEqual(controls_allowed, self.safety.get_controls_allowed())
class HondaBase(common.CarSafetyTest):
  MAX_BRAKE = 255
  PT_BUS: int  # must be set when inherited
  STEER_BUS: int  # must be set when inherited
  BUTTONS_BUS: int  # must be set when inherited, tx on this bus, rx on PT_BUS

  RELAY_MALFUNCTION_ADDRS = {0: (0xE4, 0x194)}  # STEERING_CONTROL

  cnt_speed = 0
  cnt_button = 0
  cnt_brake = 0
  cnt_powertrain_data = 0
  cnt_acc_state = 0

  def _powertrain_data_msg(self, cruise_on=None, brake_pressed=None, gas_pressed=None):
    # preserve the state
    if cruise_on is None:
      # or'd with controls allowed since the tests use it to "enable" cruise
      cruise_on = self.safety.get_cruise_engaged_prev() or self.safety.get_controls_allowed()
    if brake_pressed is None:
      brake_pressed = self.safety.get_brake_pressed_prev()
    if gas_pressed is None:
      gas_pressed = self.safety.get_gas_pressed_prev()

    values = {
      "ACC_STATUS": cruise_on,
      "BRAKE_PRESSED": brake_pressed,
      "PEDAL_GAS": gas_pressed,
    }
    return self.packer.make_can_msg_safety("POWERTRAIN_DATA", self.PT_BUS, values)

  def _pcm_status_msg(self, enable):
    return self._powertrain_data_msg(cruise_on=enable)

  def _speed_msg(self, speed):
    values = {"XMISSION_SPEED": speed}
    return self.packer.make_can_msg_safety("ENGINE_DATA", self.PT_BUS, values)

  def _acc_state_msg(self, main_on):
    values = {"MAIN_ON": main_on}
    return self.packer.make_can_msg_safety("SCM_FEEDBACK", self.PT_BUS, values)

  def _button_msg(self, buttons, main_on=False, bus=None):
    bus = self.PT_BUS if bus is None else bus
    values = {"CRUISE_BUTTONS": buttons}
    return self.packer.make_can_msg_safety("SCM_BUTTONS", bus, values)

  def _user_brake_msg(self, brake):
    return self._powertrain_data_msg(brake_pressed=brake)

  def _user_gas_msg(self, gas):
    return self._powertrain_data_msg(gas_pressed=gas)

  def _lateral_steer_msg(self):
    return self._send_steer_msg(1)

  def _send_steer_msg(self, steer):
    values = {"STEER_TORQUE": steer}
    return self.packer.make_can_msg_safety("STEERING_CONTROL", self.STEER_BUS, values)

  def test_disengage_on_main(self):
    self.safety.set_controls_allowed(1)
    self._rx(self._acc_state_msg(True))
    self.assertTrue(self.safety.get_controls_allowed())
    self._rx(self._acc_state_msg(False))
    self.assertFalse(self.safety.get_controls_allowed())

  def test_steer_safety_check(self):
    for controls_allowed in (False, True):
      self.safety.set_controls_allowed(controls_allowed)
      self.assertTrue(self._tx(self._send_steer_msg(0x0000)))
      self.assertEqual(controls_allowed, self._tx(self._send_steer_msg(0x1000)))
      self.assertEqual(controls_allowed, self._tx(self._send_steer_msg(1)))

  def test_vehicle_moving(self):
    # XMISSION_SPEED is 0.01 kph per bit: 0.01 sets only the low byte, 2.56 only the high byte
    for speed in (0.01, 2.56):
      # a brake press that was already pressed only disengages while moving
      self._rx(self._speed_msg(0))
      self._rx(self._user_brake_msg(1))
      self.safety.set_controls_allowed(1)
      self._rx(self._speed_msg(speed))
      self._rx(self._user_brake_msg(1))
      self.assertFalse(self.safety.get_controls_allowed())

  def _lkas_button_msg(self, lkas_button=False, setting_btn=0):
    values = {"CRUISE_SETTING": 1 if lkas_button else setting_btn, "COUNTER": self.cnt_button % 4}
    self.__class__.cnt_button += 1
    return self.packer.make_can_msg_safety("SCM_BUTTONS", self.PT_BUS, values)

  def test_enable_control_allowed_with_mads_button(self):
    """Tests MADS button state transitions and internal button press state."""
    for enable_mads in (True, False):
      with self.subTest("enable_mads", mads_enabled=enable_mads):
        self.safety.set_mads_params(enable_mads, False, False)

        # Verify initial state
        self._rx(self._lkas_button_msg(False, 0))
        self.assertEqual(0, self.safety.get_mads_button_press())  # NOT_PRESSED
        self.assertFalse(self.safety.get_controls_allowed_lateral())

        # Verify press sets correct internal state
        self._rx(self._lkas_button_msg(False, 1))
        self.assertEqual(1, self.safety.get_mads_button_press())  # PRESSED
        self.assertEqual(enable_mads, self.safety.get_controls_allowed_lateral())

        # Verify release sets correct internal state
        self._rx(self._lkas_button_msg(False, 0))
        self.assertEqual(0, self.safety.get_mads_button_press())  # NOT_PRESSED
        self.assertEqual(enable_mads, self.safety.get_controls_allowed_lateral())

        # Test invalid values - should not change button press state
        for invalid_setting in (2, 3):
          self._rx(self._lkas_button_msg(False, invalid_setting))
          self.assertEqual(0, self.safety.get_mads_button_press())  # Should remain NOT_PRESSED
          self.assertEqual(enable_mads, self.safety.get_controls_allowed_lateral())

        # Verify we can still transition after invalid values
        self._rx(self._lkas_button_msg(False, 1))
        self.assertEqual(1, self.safety.get_mads_button_press())
        self._rx(self._lkas_button_msg(False, 0))
        self.assertEqual(0, self.safety.get_mads_button_press())
# ********************* Honda Nidec **********************
class TestHondaNidecSafetyBase(HondaBase):
  DBC = "honda_civic_touring_2016_can_generated"
  SAFETY_MODEL = CarParams.SafetyModel.hondaNidec

  TX_MSGS = HONDA_N_COMMON_TX_MSGS
  FWD_BLACKLISTED_ADDRS = {2: [0xE4, 0x194, 0x33D, 0x30C]}
  RELAY_MALFUNCTION_ADDRS = {0: (0xE4, 0x194, 0x33D, 0x30C)}

  PT_BUS = 0
  STEER_BUS = 0
  BUTTONS_BUS = 0

  MAX_GAS = 198

  BRAKE_SIG = "COMPUTER_BRAKE"

  def _send_brake_msg(self, brake, aeb_req=0, bus=0):
    values = {self.BRAKE_SIG: brake, "AEB_REQ_1": aeb_req}
    return self.packer.make_can_msg_safety("BRAKE_COMMAND", bus, values)

  def _rx_brake_msg(self, brake, aeb_req=0):
    return self._send_brake_msg(brake, aeb_req, bus=2)

  def _send_acc_hud_msg(self, pcm_gas, pcm_speed):
    # Used to control ACC on Nidec without pedal
    values = {"PCM_GAS": pcm_gas, "PCM_SPEED": pcm_speed}
    return self.packer.make_can_msg_safety("ACC_HUD", 0, values)

  def test_alt_steer_safety_check(self):
    # CR-V and RDX steer with 0x194
    self.safety.set_controls_allowed(False)
    self.assertFalse(self._tx(common.make_msg(0, 0x194, dat=b'\x10\x00\x00\x00')))

  def test_brake_switch_debounce(self):
    # brake switch alone counts as brake pressed once set for two frames
    self._rx(self.packer.make_can_msg_safety("POWERTRAIN_DATA", self.PT_BUS, {"BRAKE_SWITCH": 1}))
    self.assertFalse(self.safety.get_brake_pressed_prev())
    self._rx(self.packer.make_can_msg_safety("POWERTRAIN_DATA", self.PT_BUS, {"BRAKE_SWITCH": 1}))
    self.assertTrue(self.safety.get_brake_pressed_prev())

  def test_acc_hud_safety_check(self):
    for controls_allowed in [True, False]:
      self.safety.set_controls_allowed(controls_allowed)
      for pcm_gas in range(255):
        for pcm_speed in range(100):
          send = (controls_allowed and pcm_gas <= self.MAX_GAS) or (pcm_gas == 0 and pcm_speed == 0)
          self.assertEqual(send, self._tx(self._send_acc_hud_msg(pcm_gas, pcm_speed)))

  def test_fwd_hook(self):
    # normal operation, not forwarding AEB
    self.FWD_BLACKLISTED_ADDRS[2].append(0x1FA)
    self.safety.set_honda_fwd_brake(False)
    super().test_fwd_hook()

    # forwarding AEB brake signal
    self.FWD_BLACKLISTED_ADDRS = {2: [0xE4, 0x194, 0x33D, 0x30C]}
    self.safety.set_honda_fwd_brake(True)
    super().test_fwd_hook()

  def test_honda_fwd_brake_latching(self):
    # Shouldn't fwd stock Honda requesting brake without AEB
    self.assertTrue(self._rx(self._rx_brake_msg(self.MAX_BRAKE, aeb_req=0)))
    self.assertFalse(self.safety.get_honda_fwd_brake())

    # Now allow controls and request some brake
    openpilot_brake = round(self.MAX_BRAKE / 2.0)
    self.safety.set_controls_allowed(True)
    self.assertTrue(self._tx(self._send_brake_msg(openpilot_brake)))

    # Still shouldn't fwd stock Honda brake until it's more than openpilot's
    for stock_honda_brake in range(self.MAX_BRAKE + 1):
      self.assertTrue(self._rx(self._rx_brake_msg(stock_honda_brake, aeb_req=1)))
      should_fwd_brake = stock_honda_brake >= openpilot_brake
      self.assertEqual(should_fwd_brake, self.safety.get_honda_fwd_brake())

    # Shouldn't stop fwding until AEB event is over
    for stock_honda_brake in range(self.MAX_BRAKE + 1)[::-1]:
      self.assertTrue(self._rx(self._rx_brake_msg(stock_honda_brake, aeb_req=1)))
      self.assertTrue(self.safety.get_honda_fwd_brake())

    self.assertTrue(self._rx(self._rx_brake_msg(0, aeb_req=0)))
    self.assertFalse(self.safety.get_honda_fwd_brake())

  def test_brake_safety_check(self):
    for fwd_brake in [False, True]:
      self.safety.set_honda_fwd_brake(fwd_brake)
      for brake in np.arange(0, self.MAX_BRAKE + 10, 1):
        for controls_allowed in [True, False]:
          self.safety.set_controls_allowed(controls_allowed)
          if fwd_brake:
            send = False  # block openpilot brake msg when fwd'ing stock msg
          elif controls_allowed:
            send = self.MAX_BRAKE >= brake >= 0
          else:
            send = brake == 0
          self.assertEqual(send, self._tx(self._send_brake_msg(brake)))

  def test_block_aeb(self):
    for controls_allowed in [True, False]:
      self.safety.set_controls_allowed(controls_allowed)
      for aeb_signals in ({"AEB_REQ_1": 1}, {"AEB_REQ_2": 1}, {"AEB_STATUS": 1}):
        values = {"COMPUTER_BRAKE": 0, **aeb_signals}
        msg = self.packer.make_can_msg_safety("BRAKE_COMMAND", self.PT_BUS, values)
        self.assertFalse(self._tx(msg), msg=aeb_signals)
      self.assertTrue(self._tx(self._send_brake_msg(0)))
class TestHondaNidecPcmSafety(HondaPcmEnableBase, TestHondaNidecSafetyBase):
  """
    Covers the Honda Nidec safety mode
  """

  # Nidec doesn't disengage on falling edge of cruise. See comment in safety_honda.h
  def test_disable_control_allowed_from_cruise(self):
    pass
class TestHondaNidecGasInterceptorSafety(GasInterceptorSafetyTest, HondaButtonEnableBase, TestHondaNidecSafetyBase):
  """
    Covers the Honda Nidec safety mode with a gas interceptor, switches to a button-enable car
  """

  TX_MSGS = HONDA_N_COMMON_TX_MSGS + [[0x200, 0]]
  INTERCEPTOR_THRESHOLD = 492
  GAS_PRESSED_THRESHOLD = 492

  def setUp(self):
    self._safety_param_sp = HondaSafetyFlagsSP.GAS_INTERCEPTOR
    super().setUp()
class TestHondaNidecPcmAltSafety(TestHondaNidecPcmSafety):
  """
    Covers the Honda Nidec safety mode with alt SCM messages
  """
  DBC = "acura_ilx_2016_can_generated"

  SAFETY_PARAM = HondaSafetyFlags.NIDEC_ALT

  def _acc_state_msg(self, main_on):
    values = {"MAIN_ON": main_on}
    return self.packer.make_can_msg_safety("SCM_BUTTONS", self.PT_BUS, values)

  def _button_msg(self, buttons, main_on=False, bus=None):
    bus = self.PT_BUS if bus is None else bus
    values = {"CRUISE_BUTTONS": buttons, "MAIN_ON": main_on}
    return self.packer.make_can_msg_safety("SCM_BUTTONS", bus, values)
class TestHondaNidecAltGasInterceptorSafety(GasInterceptorSafetyTest, HondaButtonEnableBase, TestHondaNidecSafetyBase):
  """
    Covers the Honda Nidec safety mode with alt SCM messages and gas interceptor, switches to a button-enable car
  """
  DBC = "acura_ilx_2016_can_generated"
  SAFETY_PARAM = HondaSafetyFlags.NIDEC_ALT

  TX_MSGS = HONDA_N_COMMON_TX_MSGS + [[0x200, 0]]
  INTERCEPTOR_THRESHOLD = 492
  GAS_PRESSED_THRESHOLD = 492

  def setUp(self):
    self._safety_param_sp = HondaSafetyFlagsSP.GAS_INTERCEPTOR
    super().setUp()

  def _acc_state_msg(self, main_on):
    values = {"MAIN_ON": main_on, "COUNTER": self.cnt_acc_state % 4}
    self.__class__.cnt_acc_state += 1
    return self.packer.make_can_msg_safety("SCM_BUTTONS", self.PT_BUS, values)

  def _button_msg(self, buttons, main_on=False, bus=None):
    bus = self.PT_BUS if bus is None else bus
    values = {"CRUISE_BUTTONS": buttons, "MAIN_ON": main_on, "COUNTER": self.cnt_button % 4}
    self.__class__.cnt_button += 1
    return self.packer.make_can_msg_safety("SCM_BUTTONS", bus, values)
# ********************* Honda Bosch **********************
class TestHondaBoschSafetyBase(HondaBase):
  DBC = "honda_civic_hatchback_ex_2017_can_generated"
  SAFETY_MODEL = CarParams.SafetyModel.hondaBosch

  PT_BUS = 1
  STEER_BUS = 0
  BUTTONS_BUS = 1

  TX_MSGS = [[0xE4, 0], [0xE5, 0], [0x296, 1], [0x33D, 0], [0x33DA, 0], [0x33DB, 0]]
  FWD_BLACKLISTED_ADDRS = {2: [0xE4, 0xE5, 0x33D, 0x33DA, 0x33DB]}
  RELAY_MALFUNCTION_ADDRS = {0: (0xE4, 0xE5, 0x33D, 0x33DA, 0x33DB)}  # STEERING_CONTROL, BOSCH_SUPPLEMENTAL_1

  def _alt_brake_msg(self, brake):
    values = {"BRAKE_PRESSED": brake}
    return self.packer.make_can_msg_safety("BRAKE_MODULE", self.PT_BUS, values)

  def test_spam_cancel_safety_check(self):
    self.safety.set_controls_allowed(0)
    self.assertTrue(self._tx(self._button_msg(Btn.CANCEL, bus=self.BUTTONS_BUS)))
    self.assertFalse(self._tx(self._button_msg(Btn.RESUME, bus=self.BUTTONS_BUS)))
    self.assertFalse(self._tx(self._button_msg(Btn.SET, bus=self.BUTTONS_BUS)))
    # do not block resume if we are engaged already
    self.safety.set_controls_allowed(1)
    self.assertTrue(self._tx(self._button_msg(Btn.RESUME, bus=self.BUTTONS_BUS)))
class TestHondaBoschAltBrakeSafetyBase(TestHondaBoschSafetyBase):
  """
    Base Bosch safety test class with an alternate brake message
  """
  SAFETY_PARAM = HondaSafetyFlags.ALT_BRAKE

  def _user_brake_msg(self, brake):
    return self._alt_brake_msg(brake)

  def test_alt_brake_rx_hook(self):
    self.safety.set_honda_alt_brake_msg(1)
    self.safety.set_controls_allowed(1)
    msg = self._alt_brake_msg(0)
    self.assertTrue(self._rx(msg))
    msg[0].data[2] = msg[0].data[2] & 0xF0  # invalidate checksum
    self.assertFalse(self._rx(msg))
    self.assertFalse(self.safety.get_controls_allowed())

  def test_alt_disengage_on_brake(self):
    self.safety.set_honda_alt_brake_msg(1)
    self.safety.set_controls_allowed(1)
    self._rx(self._alt_brake_msg(1))
    self.assertFalse(self.safety.get_controls_allowed())

    self.safety.set_honda_alt_brake_msg(0)
    self.safety.set_controls_allowed(1)
    self._rx(self._alt_brake_msg(1))
    self.assertTrue(self.safety.get_controls_allowed())
class TestHondaBoschSafety(HondaPcmEnableBase, TestHondaBoschSafetyBase):
  """
    Covers the Honda Bosch safety mode with stock longitudinal
  """

  def test_supplemental_control(self):
    self.assertTrue(self._tx(common.make_msg(0, 0xE5, dat=(0x10800004).to_bytes(8, "little"))))


class TestHondaBoschAltBrakeSafety(HondaPcmEnableBase, TestHondaBoschAltBrakeSafetyBase):
  """
    Covers the Honda Bosch safety mode with stock longitudinal and an alternate brake message
  """

# ********************* Honda Accord, angle-loop EPS firmware **********************

class AngleLoopParams:
  """openpilot's limits for the angle setpoint. The panda check mirrors them"""
  STEER_STEP = 1
  ANGLE_LIMITS = AngleSteeringLimitsVM(400, MAX_ANGLE_RATE=2.5)  # deg, deg per frame
  ANGLE_ERROR_MAX_BP = [3.1, 8.0, 10.0, 11.75, 17.5, 26.9]  # m/s
  ANGLE_ERROR_MAX_V = [35.4, 23.4, 45.0, 61.0, 25.0, 12.2]  # deg


def accord_angle_loop_vm():
  CP = CarInterface.get_non_essential_params(CAR.HONDA_ACCORD)
  CP.steerRatio = 16.84  # on-centre ratio on the angle-loop EPS
  return VehicleModel(CP)


def angle_to_can(angle: float) -> int:
  # the 0xE4 setpoint and STEERING_SENSORS.STEER_ANGLE: -0.1 deg per count, rounded half up as carcontroller.py does
  return math.floor(-10.0 * angle + 0.5)


class AccordAngleLoopWheel:
  """The wheel on the angle-loop EPS: it moves towards the setpoint at a bounded rate, or wherever the driver puts it."""
  def __init__(self, angle=0.0, gain=0.25, max_rate=4.0):
    self.angle, self.gain, self.max_rate = angle, gain, max_rate  # deg, per frame, deg/frame

  def step(self, setpoint, driver=None):
    if driver is not None:
      self.angle = driver
    elif setpoint is not None:
      self.angle += float(np.clip(self.gain * (setpoint - self.angle), -self.max_rate, self.max_rate))
    self.angle = float(np.clip(self.angle, -500., 500.))
    return self.angle


class AngleLoopOpenpilot:
  """Model of openpilot's side: the angle limiter with its error clip, the wait for 6 valid angle samples, and the
  steer fault that releases the EPS after 4 rejected steering requests in a row, held for 1 s after the last one"""
  VALID_SAMPLES = 6
  REJECTED_REQUESTS = 4
  REJECTED_HOLD_FRAMES = 100

  def __init__(self, VM):
    self.VM = VM
    self.apply_angle_last = None
    self.valid_samples = 0
    self.rejected_in_row = 0
    self.fault_until = 0
    self.frame = 0

  @property
  def rejected_fault(self) -> bool:
    return self.frame < self.fault_until

  def update_echoes(self, frame: int, echoes: list[tuple[bool, bool]]) -> None:
    # echoes: (accepted by the panda, steering request) of the frames sent
    self.frame = frame
    for accepted, req in echoes:
      if accepted or not req:
        self.rejected_in_row = 0
        continue
      self.rejected_in_row += 1
      if self.rejected_in_row >= self.REJECTED_REQUESTS or self.rejected_fault:
        self.fault_until = frame + self.REJECTED_HOLD_FRAMES

  def update_sensor_status(self, valid: bool) -> None:
    self.valid_samples = min(self.valid_samples + 1, self.VALID_SAMPLES) if valid else 0

  def update_angle(self, desired: float, steering_angle: float, v_ego_raw: float, lat_active: bool) -> tuple[float, int, bool]:
    """The setpoint in deg, the 0xE4 field and the request bit"""
    lat_active = lat_active and self.valid_samples >= self.VALID_SAMPLES
    angle_last = steering_angle if self.apply_angle_last is None else self.apply_angle_last
    self.apply_angle_last = apply_steer_angle_limits_vm(desired, angle_last, v_ego_raw, steering_angle, lat_active, AngleLoopParams, self.VM)
    if not lat_active:
      return self.apply_angle_last, 0, False
    # the clip bounds only what is sent, it is not stored back into the limiter
    error_max = float(np.interp(v_ego_raw, AngleLoopParams.ANGLE_ERROR_MAX_BP, AngleLoopParams.ANGLE_ERROR_MAX_V))
    angle_max = AngleLoopParams.ANGLE_LIMITS.STEER_ANGLE_MAX
    apply_angle = float(np.clip(self.apply_angle_last, steering_angle - error_max, steering_angle + error_max))
    apply_angle = float(np.clip(apply_angle, -angle_max, angle_max))
    return apply_angle, angle_to_can(apply_angle), True


class TestHondaBoschAngleLoopSafety(HondaPcmEnableBase, TestHondaBoschSafetyBase):
  """
    Covers the Honda Bosch safety mode with stock longitudinal on the Accord's angle-loop EPS firmware:
    0xE4 carries an angle setpoint, checked against the vehicle model limits openpilot applies
  """
  SAFETY_PARAM = HondaSafetyFlags.EPS_ANGLE_LOOP
  LATERAL_FREQUENCY = 100  # Hz
  MIN_ERROR_CAN = 122  # the smallest error band (12.2 deg) in 0xE4 units
  MAX_ANGLE_CAN = 4000  # openpilot's 400 deg setpoint limit
  MAX_DELTA_CAN = 26  # openpilot's 2.5 deg per frame + 1 count
  XMISSION_SCALE = 1.028  # XMISSION_SPEED reads this much below the wheel speeds; the panda compares it scaled

  cnt_angle = 0
  cnt_steer = 0

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.VM = accord_angle_loop_vm()

  # *** messages ***

  def _angle_meas_msg(self, angle_can: int, status: int = 1):
    values = {"STEER_ANGLE": angle_can * -0.1, "COUNTER": self.cnt_angle % 4,
              **{f"STEER_SENSOR_STATUS_{i}": status for i in (1, 2, 3)}}
    self.__class__.cnt_angle += 1
    return self.packer.make_can_msg_safety("STEERING_SENSORS", self.PT_BUS, values)

  def _wheel_speed_msg(self, speed: float):
    values = {f"WHEEL_SPEED_{wheel}": speed * 3.6 for wheel in ("FL", "FR", "RL", "RR")}
    return self.packer.make_can_msg_safety("WHEEL_SPEEDS", self.PT_BUS, values)

  def _steer_msg(self, angle_can: int, req: bool = True, arm: int = 2, increment_timer: bool = True):
    if increment_timer:
      self.safety.set_timer((self.cnt_steer * int(1e6 / self.LATERAL_FREQUENCY)) % 2**32)
      self.__class__.cnt_steer += 1
    return self._set_arm(self.packer.make_can_msg_safety("STEERING_CONTROL", self.STEER_BUS, {"STEER_TORQUE": angle_can, "STEER_TORQUE_REQUEST": req}), arm)

  @staticmethod
  def _set_arm(msg, arm: int = 2):
    msg[0].data[2] |= arm << 2  # STEER_CONTROL_ARM. The panda does not read the checksum of the frames it sends
    return msg

  def _lateral_steer_msg(self):
    self._engage(10.)
    return self._steer_msg(-1)

  def _set_speed(self, speed: float):
    for _ in range(MAX_SAMPLE_VALS):
      self.assertTrue(self._rx(self._wheel_speed_msg(speed)))
    self.assertTrue(self._rx(self._speed_msg(speed / self.XMISSION_SCALE * 3.6)))  # XMISSION_SPEED, reading low as on the car

  def _set_angle(self, angle_can: int, status: int = 1):
    for _ in range(MAX_SAMPLE_VALS):
      self.assertTrue(self._rx(self._angle_meas_msg(angle_can, status)))

  def _engage(self, speed: float, angle_can: int = 0):
    self._set_speed(speed)
    self._set_angle(angle_can)
    self.safety.set_controls_allowed(True)
    self.assertTrue(self._tx(self._steer_msg(0, req=False)))  # an idle frame restarts the limiter range at the wheel

  # *** openpilot's limits, at the speed the panda allows (its measured speed - 1 m/s, as Tesla) ***

  def _limit_speed(self):
    return max(self.safety.get_vehicle_speed_min() - 1., 1.)

  def _max_angle_can(self):
    return get_max_angle_vm(self._limit_speed(), self.VM, AngleLoopParams) * 10

  def _max_angle_delta_can(self):
    return get_max_angle_delta_vm(self._limit_speed(), self.VM, AngleLoopParams) * 10

  def _delta_can(self):
    # the panda's step: the jerk step rounded up + 1 count, at most 2.5 deg (openpilot's MAX_ANGLE_RATE) + 1 count
    return min(math.floor(self._max_angle_delta_can()) + 1, self.MAX_DELTA_CAN)

  # *** frame layout, inputs ***

  def test_steer_safety_check(self):
    # with the flag the setpoint and the request bit are checked, and the arm value of a steering frame
    self._engage(10.0)
    for allowed in (False, True):
      self.safety.set_controls_allowed(allowed)
      self.assertTrue(self._tx(self._steer_msg(0, req=False)))           # idle frame
      self.assertTrue(self._tx(self._steer_msg(0, req=False, arm=0)))    # idle frame, stock layout
      self.assertFalse(self._tx(self._steer_msg(-12, req=False)))        # a setpoint without the request
      self.assertEqual(allowed, self._tx(self._steer_msg(0)))           # the request alone
      self.assertEqual(allowed, self._tx(self._steer_msg(-12)))
      for arm in (0, 1, 3):
        self.assertFalse(self._tx(self._steer_msg(-12, arm=arm)))       # a setpoint for an EPS loop that is not armed

  def test_steering_angle_measurements(self):
    for angle_can in (-5000, -1234, -1, 0, 1, 99, 4990):
      for i in range(MAX_SAMPLE_VALS):
        self.assertTrue(self._rx(self._angle_meas_msg(angle_can + i)))
      self.assertEqual(angle_can, self.safety.get_angle_meas_min())
      self.assertEqual(angle_can + MAX_SAMPLE_VALS - 1, self.safety.get_angle_meas_max())

  def test_vehicle_speed_measurements(self):
    for speed in (0., 0.5, 7.3, 21.11, 44.44):
      for i in range(MAX_SAMPLE_VALS):
        self.assertTrue(self._rx(self._wheel_speed_msg(speed + i * 0.1)))
      self.assertAlmostEqual(speed, self.safety.get_vehicle_speed_min(), delta=0.01)
      self.assertAlmostEqual(speed + 0.5, self.safety.get_vehicle_speed_max(), delta=0.01)

  def test_angle_and_speed_inputs_rx_checks(self):
    # counter (angle) and checksum (angle, wheel speeds) checks
    for msg_func in (lambda: self._angle_meas_msg(100), lambda: self._wheel_speed_msg(10.)):
      self._engage(10.)
      msg = msg_func()
      msg[0].data[7] ^= 0x01  # invalidate the checksum
      self.assertFalse(self._rx(msg))
      self.assertFalse(self.safety.get_controls_allowed())
    self._engage(10.)
    for _ in range(MAX_WRONG_COUNTERS + 1):
      self.__class__.cnt_angle -= 1  # a static counter
      self._rx(self._angle_meas_msg(100))
    self.assertFalse(self.safety.get_controls_allowed())

  def test_inputs_only_with_the_flag(self):
    # without the flag the Bosch mode reads neither input, as before
    self.safety.set_safety_hooks(CarParams.SafetyModel.hondaBosch, 0)
    self.safety.init_tests()
    for _ in range(MAX_SAMPLE_VALS):
      self._rx(self._angle_meas_msg(1234))
      self._rx(self._wheel_speed_msg(20.))
    self.assertEqual(0, self.safety.get_angle_meas_max())
    self.assertEqual(0, self.safety.get_vehicle_speed_max())

  def test_speed_mismatch(self):
    # XMISSION_SPEED x 1.028 against the wheel-speed average, 2 m/s apart at most
    for speed in (20., 75.):
      for xmission_delta in (-4., -2.05, -1.95, -1., 0., 1., 1.95, 2.05, 4.):  # off the 0.01 kph rounding at 2 m/s
        self._engage(speed)
        self._rx(self._speed_msg((speed + xmission_delta) / self.XMISSION_SCALE * 3.6))
        self.assertEqual(abs(xmission_delta) <= common.MAX_SPEED_DELTA, self.safety.get_controls_allowed(), (speed, xmission_delta))

  def test_steer_sensor_status(self):
    # the EPS angle is a valid absolute angle only while all three status bits are 1: no steering otherwise
    self._engage(10.)
    self._set_angle(0, status=0)
    self.assertTrue(self.safety.get_controls_allowed())
    self.assertFalse(self._tx(self._steer_msg(0)))
    self.assertTrue(self._tx(self._steer_msg(0, req=False)))
    self._set_angle(0, status=1)
    self.assertTrue(self._tx(self._steer_msg(0)))

  def test_rx_checks_invalid_blocks_steering(self):
    # lagging inputs block steering even if lateral control is allowed again before the next safety tick
    self._engage(10.)
    self.assertTrue(self._tx(self._steer_msg(0)))
    self.safety.set_timer(self.safety_timer_after_lag())
    self.safety.safety_tick()
    self.assertFalse(self.safety.get_controls_allowed())
    self.safety.set_controls_allowed(True)
    self.assertFalse(self._tx(self._steer_msg(0, increment_timer=False)))
    self.assertTrue(self._tx(self._steer_msg(0, req=False, increment_timer=False)))

  def safety_timer_after_lag(self):
    return (self.cnt_steer * int(1e6 / self.LATERAL_FREQUENCY) + int(3e6)) % 2**32

  def test_radarless_canfd_never_steer_by_angle(self):
    # the angle inputs are on the Accord's powertrain bus 1 only: with any other layout the angle never becomes valid
    for param in (HondaSafetyFlags.RADARLESS, HondaSafetyFlags.BOSCH_CANFD):
      self.safety.set_safety_hooks(CarParams.SafetyModel.hondaBosch, self.SAFETY_PARAM | param)
      self.safety.init_tests()
      for bus in (0, 1):
        self._rx(self.packer.make_can_msg_safety("STEERING_SENSORS", bus, {"STEER_SENSOR_STATUS_1": 1, "STEER_SENSOR_STATUS_2": 1,
                                                                             "STEER_SENSOR_STATUS_3": 1}))
      self.safety.set_controls_allowed(True)
      self.assertFalse(self._tx(self._steer_msg(0)))
      self.assertTrue(self._tx(self._steer_msg(0, req=False)))

  # *** Tesla-type limits (as test_tesla.py, with openpilot's Accord vehicle model) ***

  @staticmethod
  def _near_integer(x):
    # the panda computes in float32: skip limits that fall within float error of an integer count
    return abs(x - round(x)) < 1e-3

  def test_lateral_accel_limit(self):
    for speed in np.linspace(0, 40, 81):
      for sign in (-1, 1):
        self._engage(speed + 1)  # the panda fudges the speed by 1 m/s
        max_angle = self._max_angle_can()
        if self._near_integer(max_angle):
          continue
        at_limit = min(math.floor(max_angle) + 1, self.MAX_ANGLE_CAN)
        # from a limiter range at the limit, with the wheel there: the limit passes
        self.safety.set_honda_angle_limiter(sign * at_limit, sign * at_limit)
        self._set_angle(sign * at_limit)
        self.assertTrue(self._tx(self._steer_msg(sign * at_limit)), (speed, sign, max_angle))
        # one count beyond fails (at low speed the 400 deg setpoint limit is the one that binds)
        self.safety.set_honda_angle_limiter(sign * at_limit, sign * at_limit)
        self.assertFalse(self._tx(self._steer_msg(sign * (at_limit + 1))), (speed, sign, max_angle))

  def test_lateral_jerk_limit(self):
    for speed in np.linspace(0, 40, 81):
      for sign in (-1, 1):
        self._engage(speed + 1)
        max_delta = self._max_angle_delta_can()
        if self._near_integer(max_delta) and max_delta < self.MAX_DELTA_CAN:
          continue
        delta = self._delta_can()
        # up, hold, down: within limits
        self.assertTrue(self._tx(self._steer_msg(sign * delta)), (speed, sign, max_delta))
        self.assertTrue(self._tx(self._steer_msg(sign * delta)))
        self.assertTrue(self._tx(self._steer_msg(0)))
        # one count more: too fast up
        self.assertFalse(self._tx(self._steer_msg(sign * (delta + 1))), (speed, sign, max_delta))
        # hold from there, then too fast down
        self.safety.set_honda_angle_limiter(sign * (delta + 1), sign * (delta + 1))
        self.assertTrue(self._tx(self._steer_msg(sign * (delta + 1))))
        self.assertFalse(self._tx(self._steer_msg(-sign)))
        # recover: an idle frame restarts at the wheel
        self.assertTrue(self._tx(self._steer_msg(0, req=False)))
        self.assertTrue(self._tx(self._steer_msg(0)))

  def test_rt_limits(self):
    # the per-frame limits hold per 0xE4 frame: frames beyond 100 Hz (+20%) per 250 ms window are blocked
    self._engage(20.)
    self.safety.set_timer(0)
    max_rt_msgs = int(self.LATERAL_FREQUENCY * RT_INTERVAL / 1e6 * 1.2 + 1)
    for i in range(max_rt_msgs * 2):
      self.assertEqual(i <= max_rt_msgs, self._tx(self._steer_msg(0, increment_timer=False)))
    self.safety.set_timer(RT_INTERVAL - 1)
    self.assertFalse(self._tx(self._steer_msg(0, increment_timer=False)))
    # an expired window restarts before the count is compared (unlike rt_angle_rate_limit_check alone): the first
    # request of a new window passes, also after an idle period
    self.safety.set_timer(RT_INTERVAL)
    for _ in range(5):
      self.assertTrue(self._tx(self._steer_msg(0, increment_timer=False)))
    for _ in range(max_rt_msgs * 2):
      self._tx(self._steer_msg(0, increment_timer=False))
    self.assertFalse(self._tx(self._steer_msg(0, increment_timer=False)))
    self.assertTrue(self._tx(self._steer_msg(0, req=False, increment_timer=False)))
    self.safety.set_timer(10 * RT_INTERVAL)
    self.assertTrue(self._tx(self._steer_msg(0, increment_timer=False)))

  def _limiter(self):
    return self.safety.get_honda_angle_limiter_min(), self.safety.get_honda_angle_limiter_max()

  def test_angle_violation_restarts_from_the_wheel(self):
    # a blocked steering request carries the prediction (openpilot's limiter runs on, and the radar repeats the last
    # accepted frame to the EPS); the range restarts at the wheel on the 5th blocked request in a row
    for speed in (5., 20., 30.):
      self._engage(speed, angle_can=-100)
      delta = self._delta_can()
      for blocked in range(1, 7):
        self.assertFalse(self._tx(self._steer_msg(-100 + 2 * self.MIN_ERROR_CAN)))  # away from the wheel, too fast
        if blocked <= 4:
          self.assertEqual((-100 - blocked * delta, -100 + blocked * delta), self._limiter(), (speed, blocked))
        else:
          self.assertEqual((-100, -100), self._limiter(), (speed, blocked))
      self.assertTrue(self._tx(self._steer_msg(-100)))

  def test_blocked_requests_carry_the_prediction(self):
    # openpilot's ramp goes on through 1-4 blocked frames: the next frame of the ramp passes. After 5 the range is at
    # the wheel. Blocked by the arm value, by lateral control not allowed, and by an invalid angle sample; after an
    # invalid sample the range restarts at the wheel anyway once the window is valid again (openpilot, which sees the
    # sample, pauses and restarts from the wheel too)
    for cause in ("arm", "not allowed", "sensor"):
      for blocked in range(1, 6):
        self._engage(25.)
        delta = self._delta_can()
        ramp = 0
        for _ in range(3):
          ramp += delta
          self.assertTrue(self._tx(self._steer_msg(ramp)))
        if cause == "sensor":
          self._rx(self._angle_meas_msg(0, status=0))
        for _ in range(blocked):
          ramp += delta
          if cause == "not allowed":
            self.safety.set_controls_allowed(False)
          self.assertFalse(self._tx(self._steer_msg(ramp, arm=0 if cause == "arm" else 2)), (cause, blocked))
        self.safety.set_controls_allowed(True)
        if cause == "sensor":
          self._set_angle(0)
        ramp += delta
        if cause == "sensor":
          self.assertEqual((0, 0), self._limiter(), (cause, blocked))
          self.assertFalse(self._tx(self._steer_msg(ramp)), (cause, blocked))
          self.assertTrue(self._tx(self._steer_msg(delta)), (cause, blocked))
        elif blocked <= 4:
          self.assertTrue(self._tx(self._steer_msg(ramp)), (cause, blocked))
        else:
          self.assertEqual((0, 0), self._limiter(), (cause, blocked))
          self.assertFalse(self._tx(self._steer_msg(ramp)), (cause, blocked))

  def test_blocked_frames_do_not_widen_the_envelope(self):
    # a hostile sender that mixes blocked frames in gets no further in n frames than one that sends every frame:
    # n jerk steps from where it started
    rng = np.random.default_rng(1)
    for speed in (5., 15., 30.):
      for trial in range(20):
        self._engage(speed)
        delta = self._delta_can()
        reach = 0
        for frame in range(1, 61):
          choice = rng.integers(3)
          if choice == 0:
            sent = reach + int(rng.integers(delta + 1, 4 * delta))  # beyond one step from the last accepted frame
          elif choice == 1:
            sent = frame * delta + 1  # just beyond the envelope
          else:
            sent = frame * delta  # at the envelope
          if self._tx(self._steer_msg(sent, arm=2 if rng.random() > 0.2 else 0)):
            reach = sent
          self.assertLessEqual(reach, frame * delta, (speed, trial, frame))

  def test_idle_restarts_from_the_wheel(self):
    # not steering: the limiter range follows the wheel's last 6 samples, as openpilot seeds its limiter from the wheel
    self._engage(25.)
    for i in range(MAX_SAMPLE_VALS):
      self._rx(self._angle_meas_msg(500 + i))
    self.assertTrue(self._tx(self._steer_msg(0, req=False)))
    self.assertEqual((500, 505), (self.safety.get_honda_angle_limiter_min(), self.safety.get_honda_angle_limiter_max()))
    self.safety.set_controls_allowed(False)
    self.assertTrue(self._tx(self._steer_msg(0, req=False)))
    self.assertEqual((500, 505), (self.safety.get_honda_angle_limiter_min(), self.safety.get_honda_angle_limiter_max()))

  def test_step_cap_at_low_speed(self):
    # openpilot steps at most 2.5 deg per frame (MAX_ANGLE_RATE): below ~6 m/s the jerk limit is looser, the cap binds
    for speed in (0., 1., 2., 4.):
      for sign in (-1, 1):
        self._engage(speed)
        self.assertGreater(self._max_angle_delta_can(), 26)
        self.assertTrue(self._tx(self._steer_msg(sign * 26)), speed)
        self.assertTrue(self._tx(self._steer_msg(sign * 52)), speed)
        self.assertFalse(self._tx(self._steer_msg(sign * 79)), speed)
    # a jump by 98 deg at 2 m/s is within the accel limit, the cap blocks it
    self._engage(2.)
    self.assertFalse(self._tx(self._steer_msg(-980)))

  def test_full_valid_angle_window(self):
    # steering only with 6 valid samples in a row: a sample from an invalid state may carry any angle
    self._engage(20.)
    for _ in range(5):
      self._rx(self._angle_meas_msg(3000, status=0))
      self.assertFalse(self._tx(self._steer_msg(0)))
    for valid in range(1, 7):
      self._rx(self._angle_meas_msg(0))
      self.assertEqual(valid == 6, self._tx(self._steer_msg(0)), valid)
    # each status bit on its own makes a sample invalid
    for status in (0b110, 0b101, 0b011, 0b000):
      self._engage(20.)
      self.assertTrue(self._tx(self._steer_msg(0)))
      self._rx(self.packer.make_can_msg_safety("STEERING_SENSORS", self.PT_BUS, {
        "STEER_SENSOR_STATUS_1": (status >> 2) & 1, "STEER_SENSOR_STATUS_2": (status >> 1) & 1, "STEER_SENSOR_STATUS_3": status & 1,
        "COUNTER": self.cnt_angle % 4}))
      self.__class__.cnt_angle += 1
      self.assertFalse(self._tx(self._steer_msg(0)), bin(status))

  def test_window_turning_valid_restarts_the_range(self):
    # a request blocked while invalid samples are in the window restarts the range there (here at the 5th blocked
    # request in a row); when the window turns fully valid the range restarts at the valid samples, even if no frame
    # comes in between
    self._engage(20.)
    for _ in range(5):
      self._rx(self._angle_meas_msg(3000, status=0))
      self.assertFalse(self._tx(self._steer_msg(0)))
    self.assertEqual((0, 3000), self._limiter())
    for valid in range(1, 7):
      self._rx(self._angle_meas_msg(0))
      self.assertEqual((0, 0) if valid == 6 else (0, 3000), self._limiter(), valid)
    max_angle = math.floor(self._max_angle_can())
    self.assertFalse(self._tx(self._steer_msg(max_angle)))
    self.assertTrue(self._tx(self._steer_msg(0, req=False)))
    self.assertTrue(self._tx(self._steer_msg(3)))
    # more valid samples do not restart it again while steering
    self.assertTrue(self._tx(self._steer_msg(6)))
    self._rx(self._angle_meas_msg(0))
    self.assertEqual((6, 6), self._limiter())

  def test_restart_clamps_to_the_setpoint_limit(self):
    self._engage(1., angle_can=4500)
    self.assertTrue(self._tx(self._steer_msg(0, req=False)))
    self.assertEqual((4000, 4000), self._limiter())
    self._set_angle(-4500)
    self.assertTrue(self._tx(self._steer_msg(0, req=False)))
    self.assertEqual((-4000, -4000), self._limiter())

  def test_wheel_speed_average(self):
    values = {"WHEEL_SPEED_FL": 36., "WHEEL_SPEED_FR": 72., "WHEEL_SPEED_RL": 108., "WHEEL_SPEED_RR": 144.}  # kph
    for _ in range(MAX_SAMPLE_VALS):
      self.assertTrue(self._rx(self.packer.make_can_msg_safety("WHEEL_SPEEDS", self.PT_BUS, values)))
    self.assertAlmostEqual(25., self.safety.get_vehicle_speed_min(), delta=0.01)
    self.assertAlmostEqual(25., self.safety.get_vehicle_speed_max(), delta=0.01)

  def test_controls_allowed_lateral_steering(self):
    # OVERRIDDEN: the lateral-only MADS permission does not allow steering on the angle-loop EPS
    self.safety.set_mads_params(True, False, False)
    for controls_allowed, controls_allowed_lateral in ((True, False), (True, True), (False, True), (False, False)):
      msg = self._lateral_steer_msg()
      self.safety.set_controls_allowed(controls_allowed)
      self.safety.set_controls_allowed_lateral(controls_allowed_lateral)
      self.assertEqual(controls_allowed, self._tx(msg), (controls_allowed, controls_allowed_lateral))
      self.assertTrue(self._tx(self._steer_msg(0, req=False)))

  def test_mads_engagement_does_not_steer(self):
    # the same with a real MADS engagement by the main button, with the cruise off
    self.safety.set_mads_params(True, False, False)
    self._engage(20.)
    self.safety.set_controls_allowed(False)
    self._rx(self._acc_state_msg(True))
    self.assertTrue(self.safety.get_controls_allowed_lateral())
    self.assertFalse(self.safety.get_controls_allowed())
    for angle_can in (0, 1, -1):
      self.assertFalse(self._tx(self._steer_msg(angle_can)))
      self.assertTrue(self._tx(self._steer_msg(0, req=False)))

  def test_both_copies_count_each_frame_once(self):
    # the safety runs on two copies of the state: 6 valid samples are 6 real frames, one blocked request counts once,
    # and the copies stay equal, with a clock that moves between two reads
    self.safety.set_timer_step(7)
    self._set_speed(20.)
    self.safety.set_controls_allowed(True)
    for frame in range(1, 10):
      self._rx(self._angle_meas_msg(frame))
      for copy in (self.safety.safety_a, self.safety.safety_b):
        self.assertEqual(min(frame, MAX_SAMPLE_VALS + 1), copy.state.honda_angle_valid_samples)
      self.assertEqual(frame >= MAX_SAMPLE_VALS, self._tx(self._steer_msg(2)), frame)
    for blocked in range(1, 8):
      self.assertFalse(self._tx(self._steer_msg(2, arm=0)))
      for copy in (self.safety.safety_a, self.safety.safety_b):
        self.assertEqual(min(blocked, 5), copy.state.honda_angle_blocked_frames)
      self.assertEqual(common.state_buffer("safety_a")[:], common.state_buffer("safety_b")[:])
    self.assertTrue(self.safety.safety_a.setup.honda_angle_loop and self.safety.safety_b.setup.honda_angle_loop)
    self.assertFalse(self.safety.safety_redundancy_fault)

  def test_reinit_to_nidec_clears_the_flag(self):
    # Nidec never takes the flag: the request bit alone is not checked there, as before
    self.safety.set_safety_hooks(CarParams.SafetyModel.hondaNidec, self.SAFETY_PARAM)
    self.safety.init_tests()
    self.assertTrue(self._tx(self._steer_msg(0)))

  # *** design note: the error clip pulls the sent setpoint towards the wheel ***

  def test_error_clip_pulls_towards_the_wheel(self):
    for speed in (2., 10., 20., 30.):
      for sign in (-1, 1):
        self._engage(speed)
        max_angle = int(self._max_angle_can())
        wheel = sign * min(max_angle + 3 * self.MIN_ERROR_CAN, 3800)  # the driver holds the wheel far from the limiter
        self._set_angle(wheel)
        # the sent setpoint may jump towards the wheel, to the smallest error band from it or farther
        self.assertTrue(self._tx(self._steer_msg(wheel - sign * self.MIN_ERROR_CAN)), (speed, sign))
        self.assertTrue(self._tx(self._steer_msg(wheel - sign * 3 * self.MIN_ERROR_CAN // 2)))
        # ...and follow the wheel at any rate while the driver moves it
        self._set_angle(wheel - sign * 200)
        self.assertTrue(self._tx(self._steer_msg(wheel - sign * (200 + self.MIN_ERROR_CAN))))
        self._set_angle(wheel)
        self.assertTrue(self._tx(self._steer_msg(wheel - sign * self.MIN_ERROR_CAN)))
        # but not closer to the wheel than the smallest error band, nor past it
        for close in (self.MIN_ERROR_CAN - 2, 0, -self.MIN_ERROR_CAN):
          self.safety.set_honda_angle_limiter(0, 0)
          self.assertFalse(self._tx(self._steer_msg(wheel - sign * close)), (speed, sign, close))
        # nor away from it beyond one jerk step
        self.safety.set_honda_angle_limiter(0, 0)
        self.assertFalse(self._tx(self._steer_msg(-sign * (math.floor(self._max_angle_delta_can()) + 2))))

  def test_pull_towards_the_wheel_keeps_the_limiter_range(self):
    # a pulled setpoint says the limiter is at or beyond it, so the far side of the range keeps its jerk limit
    self._engage(25.)
    delta = math.floor(self._max_angle_delta_can()) + 1
    self._set_angle(1000)
    self.assertTrue(self._tx(self._steer_msg(1000 - self.MIN_ERROR_CAN)))
    self.assertEqual((-delta, delta), (self.safety.get_honda_angle_limiter_min(), self.safety.get_honda_angle_limiter_max()))
    self._set_angle(-1000)
    self.assertTrue(self._tx(self._steer_msg(-1000 + self.MIN_ERROR_CAN)))
    self.assertEqual((-2 * delta, 2 * delta), (self.safety.get_honda_angle_limiter_min(), self.safety.get_honda_angle_limiter_max()))
    # back inside the band: the limiter setpoint is the sent one again, within the jerk limit of the range
    self._set_angle(0)
    self.assertFalse(self._tx(self._steer_msg(3 * delta + 1)))
    self.safety.set_honda_angle_limiter(-2 * delta, 2 * delta)
    self.assertTrue(self._tx(self._steer_msg(3 * delta)))
    self.assertEqual((3 * delta, 3 * delta), (self.safety.get_honda_angle_limiter_min(), self.safety.get_honda_angle_limiter_max()))

  def test_adversarial_setpoint_cannot_outrun_the_jerk_limit(self):
    # a setpoint that leads the wheel (the wheel follows it, nobody holds it) must keep to the jerk limit: the error
    # band exception only lets the setpoint trail a wheel that something else moved
    for speed in (5., 15., 30.):
      for lead in (1, 10, self.MIN_ERROR_CAN - 1, self.MIN_ERROR_CAN, 2 * self.MIN_ERROR_CAN, 1000):
        self._engage(speed)
        delta = self._delta_can()
        max_angle = min(math.floor(self._max_angle_can()) + 1, self.MAX_ANGLE_CAN)
        wheel = 0
        for frame in range(1, 101):
          setpoint = wheel + lead
          if self._tx(self._steer_msg(setpoint)):
            wheel = setpoint  # the fastest possible EPS
          self.assertLessEqual(wheel, min(frame * delta, max_angle), (speed, lead, frame))
          self._rx(self._angle_meas_msg(wheel))

  # *** design note: activation while cornering above the lateral accel limit ***

  def test_activation_above_the_accel_limit(self):
    for speed in (12., 20., 30.):
      for sign in (-1, 1):
        self._engage(speed)
        max_angle = math.floor(self._max_angle_can())
        for wheel in (max_angle + 20, max_angle + 2 * self.MIN_ERROR_CAN):
          self._set_angle(sign * wheel)
          self.assertTrue(self._tx(self._steer_msg(0, req=False)))
          # holding the wheel beyond the limit is blocked, stepping to the limit (openpilot's clip) passes
          self.assertFalse(self._tx(self._steer_msg(sign * wheel)), (speed, sign, wheel))
          self.assertTrue(self._tx(self._steer_msg(0, req=False)))
          self.assertTrue(self._tx(self._steer_msg(sign * max_angle)), (speed, sign, wheel))
          # or to the error band from the wheel, if the limit is farther than that
          self.assertTrue(self._tx(self._steer_msg(0, req=False)))
          pulled = sign * max(wheel - self.MIN_ERROR_CAN, max_angle)
          self.assertTrue(self._tx(self._steer_msg(pulled)), (speed, sign, wheel))

  def test_activation_lowest_clip_limit(self):
    # from beyond the limit, the clip may step down to the lowest limit openpilot can have (its speed + 1 m/s), no lower
    for speed in (12., 20., 30.):
      for sign in (-1, 1):
        self._engage(speed)
        lower = get_max_angle_vm(self.safety.get_vehicle_speed_max() + 1., self.VM, AngleLoopParams) * 10 - 1
        if self._near_integer(lower):
          continue
        lower = math.floor(lower)
        wheel = math.floor(self._max_angle_can()) + 30
        self._set_angle(sign * wheel)
        self.assertTrue(self._tx(self._steer_msg(0, req=False)))
        self.assertFalse(self._tx(self._steer_msg(sign * (lower - 1))), (speed, sign))
        self.assertTrue(self._tx(self._steer_msg(0, req=False)))
        self.assertTrue(self._tx(self._steer_msg(sign * lower)), (speed, sign))

  # *** openpilot's limiter against the panda ***

  def _run_openpilot(self, frames, seed, lag=0, glitches=(), python_sees_glitches=True, stall=None):
    """Closed loop: openpilot -> panda -> radar -> EPS -> STEERING_SENSORS.

    frames: per 10 ms frame (speed m/s, model angle deg, lat_active, driver angle deg or None)
    lag: frames between the panda's newest 0x14A sample and the one openpilot's carState carries
    glitches: frames at which one 0x14A sample reports an invalid sensor status
    stall: (first frame, frames) openpilot's frames are held, then reach the panda at once
    The radar relays the last frame the panda accepted, one frame late, request bit included, and repeats it while the
    panda blocks. The EPS steers to it while it requests, nobody else holds the wheel. Echoes of the frames sent come
    back to openpilot one frame later. controlsd's latActive follows the steer fault one frame later.
    """
    rng = np.random.default_rng(seed)
    op = AngleLoopOpenpilot(self.VM)
    wheel = AccordAngleLoopWheel(angle=frames[0][3] or 0.0)
    samples = [(wheel.angle, True)] * (lag + 1)  # newest first
    relayed = (0.0, False)  # what the radar gives the EPS
    accepted = (0.0, False)  # the last frame the panda accepted
    echoes, held = [], []
    fault_prev = False
    res = SimpleNamespace(blocked=[], faults=[], relayed=[], wheel=[])
    for i, (speed, desired, active, driver) in enumerate(frames):
      # the EPS gets the radar's frame, which repeats the last accepted one, one frame late
      wheel.step(relayed[0] if relayed[1] else None, driver)
      relayed = accepted
      res.relayed.append(relayed)
      res.wheel.append(wheel.angle)
      valid = i not in glitches
      samples = [(wheel.angle, valid), *samples[:lag]]
      # the panda receives the car's messages first: the angle at 100 Hz, the wheel speeds at 50 Hz, XMISSION_SPEED
      # reading 2.7 % low as on the car
      self._rx(self._angle_meas_msg(angle_to_can(round(wheel.angle, 1)), status=1 if valid else 0))
      if i % 2 == 0:
        self._rx(self._wheel_speed_msg(speed))
      self._rx(self._speed_msg(speed * 0.973 * 3.6))
      self.safety.set_controls_allowed(active)

      # openpilot: the sample `lag` frames old, the echoes of last frame
      meas, meas_valid = samples[-1]
      op.update_sensor_status(meas_valid or not python_sees_glitches)
      op.update_echoes(i, echoes)
      echoes = []
      fault = op.rejected_fault or not (meas_valid or not python_sees_glitches)
      if op.rejected_fault:
        res.faults.append(i)
      lat_active = active and not fault_prev
      fault_prev = fault
      apply_angle, angle_can, req = op.update_angle(desired, round(meas, 1), speed + float(rng.normal(0, 0.05)), lat_active)
      held.append((i, apply_angle, angle_can, req))
      if stall is not None and stall[0] <= i < stall[0] + stall[1]:
        continue
      # the panda's clock: frames held by a stall arrive together
      self.safety.set_timer((self.cnt_steer * int(1e6 / self.LATERAL_FREQUENCY)) % 2**32)
      self.__class__.cnt_steer += 1
      for k, sent_angle, sent_can, sent_req in held:
        ok = self._tx(self._steer_msg(sent_can, req=sent_req, increment_timer=False))
        echoes.append((ok, sent_req))
        if ok:
          accepted = (sent_angle, sent_req)
        else:
          res.blocked.append(k)
      held = []
    return res

  def _scenarios(self, rng):
    def drive(n, speed, desired, active=True, driver=None):
      return [(speed(i) if callable(speed) else speed, desired(i) if callable(desired) else desired,
               active(i) if callable(active) else active, driver(i) if callable(driver) else driver) for i in range(n)]

    yield "straight", drive(1000, 31., lambda i: 0.5 * math.sin(i / 50) + float(rng.normal(0, 0.2)))
    for speed in (3., 8., 11.75, 20., 30.):
      # curves up to 1.5x the accel limit, entered and left at once
      limit = get_max_angle_vm(speed, self.VM, AngleLoopParams)
      yield f"curve {speed}", drive(800, speed, lambda i, limit=limit: 1.5 * limit * (1 if 100 <= i < 500 else 0) * math.copysign(1, math.sin(i / 300)))
      yield f"noisy model {speed}", drive(800, speed, lambda i, limit=limit: float(rng.normal(0, limit / 2)))
    for speed in (2., 5., 10., 20., 30.):
      # driver override: the driver swings the wheel at up to 800 deg/s, then lets go
      amplitude = float(rng.uniform(30, 300))

      def driver(i, amp=amplitude):
        tau = max(15., amp / 8.)
        return amp * math.sin((i - 100) / tau) if 100 <= i < 100 + int(tau * math.pi * 4) else None
      yield f"override {speed}", drive(600, speed, 0.0, driver=driver)
      yield f"override hold {speed}", drive(600, speed, 5.0, driver=lambda i: 150.0 if 100 <= i < 300 else None)
    for speed in (12., 20., 30.):
      # activation while the driver corners above the accel limit, then lets go
      limit = get_max_angle_vm(speed, self.VM, AngleLoopParams)
      for wheel in (limit * 1.2, limit + 15., limit + 60., -(limit + 30.)):
        yield f"activation {speed} {wheel:.0f}", drive(500, speed, wheel, active=lambda i: i >= 100,
                                                       driver=lambda i, wheel=wheel: wheel if i < 200 else None)
    # engage and disengage at random, at random wheel angles and speeds
    toggles = np.cumsum(rng.integers(5, 150, 60))
    yield "toggles", drive(int(toggles[-1]), lambda i: 15 + 10 * math.sin(i / 400), lambda i: 40 * math.sin(i / 37),
                           active=lambda i: int(np.searchsorted(toggles, i)) % 2 == 0,
                           driver=lambda i: 60 * math.sin(i / 23) if int(np.searchsorted(toggles, i)) % 4 == 1 else None)
    # accelerating from 3 to 38 m/s while holding a curve at the accel limit: the limit shrinks under the setpoint
    yield "accelerating in a curve", drive(1200, lambda i: 3 + 35 * i / 1200, 400.0)
    yield "braking in a curve", drive(1200, lambda i: 38 - 35 * i / 1200, -400.0)
    # the model jumping across the full range
    for speed in (1., 6., 25.):
      yield f"jumps {speed}", drive(800, speed, lambda i: float(rng.choice([-400., 400., 0.])) if i % 40 == 0 else None)

  @staticmethod
  def _fill(frames):
    # carry the model angle forward where a scenario only sets it at intervals
    desired, filled = 0.0, []
    for speed, d, active, driver in frames:
      desired = desired if d is None else d
      filled.append((speed, desired, active, driver))
    return filled

  def test_openpilot_limiter_frames_pass(self):
    # every frame openpilot sends in normal operation passes, whatever the wheel does, with openpilot's angle
    # up to 5 frames older than the panda's newest sample; so no steer fault is raised
    rng = np.random.default_rng(0)
    for name, frames in self._scenarios(rng):
      for lag in (0, 1, 2, 3, 5):
        self.setUp()
        res = self._run_openpilot(self._fill(frames), seed=lag, lag=lag)
        self.assertEqual([], res.blocked[:5], f"{name}, lag {lag}: {len(res.blocked)} frames blocked")
        self.assertEqual([], res.faults[:1], f"{name}, lag {lag}")

  def test_sensor_glitch(self):
    # one 0x14A sample with an invalid status: the panda waits for 6 valid samples, openpilot sees the sample with its
    # angle and sends idle frames until it has 6 valid too. Every request sent before openpilot saw it is blocked:
    # one per frame of angle age. Up to 3 that is no fault and steering goes on; from 4 the steer fault releases it
    for lag in (0, 1, 2, 3, 4, 5):
      self.setUp()
      frames = [(25., 2.0 * math.sin(i / 40), True, None) for i in range(300)]
      res = self._run_openpilot(frames, seed=0, lag=lag, glitches=(150,))
      self.assertEqual(lag, len(res.blocked), lag)
      self.assertEqual(lag >= AngleLoopOpenpilot.REJECTED_REQUESTS, bool(res.faults), lag)
      self.assertTrue(all(r[1] for r in res.relayed[200:]) == (lag < AngleLoopOpenpilot.REJECTED_REQUESTS), lag)
    # had openpilot missed the sample, the panda would block 6 requests, and the steer fault would release the EPS
    self.setUp()
    res = self._run_openpilot(frames, seed=0, glitches=(150,), python_sees_glitches=False)
    self.assertGreaterEqual(len(res.blocked), AngleLoopOpenpilot.REJECTED_REQUESTS)
    self.assertTrue(res.faults)

  def test_override_return_with_an_old_angle(self):
    # a swerve and return at 30-35 m/s with the error clip active, openpilot's angle 6-9 frames
    # old. The panda blocks the return; after 4 rejected requests openpilot raises the steer fault, its idle frames
    # pass, the radar relays them and the EPS lets go; when the fault ends it steers again from the wheel
    def swerve(peak, t0=600, up=15, hold=60, down=30):
      def drv(i):
        if i < t0 or i > t0 + up + hold + down:
          return None
        if i < t0 + up:
          return peak * (i - t0) / up
        return peak if i < t0 + up + hold else peak * (1 - (i - t0 - up - hold) / down)
      return drv
    for speed in (30., 35.):
      for peak in (25., 40.):
        for lag in (6, 7, 9):
          self.setUp()
          drv = swerve(peak)
          res = self._run_openpilot([(speed, 0.0, True, drv(i)) for i in range(1100)], seed=0, lag=lag)
          self.assertTrue(res.blocked and res.faults, (speed, peak, lag))
          first = res.blocked[0]
          released = next(i for i in range(first, len(res.relayed)) if not res.relayed[i][1])
          self.assertLessEqual(released - first, 10, (speed, peak, lag))  # 100 ms
          # no blocked frame after the release; the fault ends, steering resumes from the wheel
          self.assertTrue(all(b < released for b in res.blocked), (speed, peak, lag, res.blocked))
          self.assertTrue(res.relayed[-1][1], (speed, peak, lag))

  def test_send_stall(self):
    # frames held by a send stall arrive together and trip the real-time count: up to 3 blocked requests in a row
    # raise no fault, 4 or more do
    seen = set()
    for stall in range(6, 30):
      self.setUp()
      frames = [(30., 1.0 * math.sin(i / 30), True, None) for i in range(400)]
      res = self._run_openpilot(frames, seed=0, stall=(117, stall))
      n = len(res.blocked)
      seen.add(min(n, 5))
      self.assertEqual(n >= AngleLoopOpenpilot.REJECTED_REQUESTS, bool(res.faults), (stall, n))
      if n:
        self.assertEqual(list(range(res.blocked[0], res.blocked[0] + n)), res.blocked, stall)
    self.assertTrue({0, 1, 5} <= seen and seen & {2, 3}, seen)

  def test_disengage_race(self):
    # the panda drops lateral control 1-3 frames before openpilot does: those steering frames are blocked, the idle
    # frames pass
    for race in (1, 2, 3):
      self.setUp()
      self._engage(20.)
      self.assertTrue(self._tx(self._steer_msg(-3)))
      self.safety.set_controls_allowed(False)
      for _ in range(race):
        self.assertFalse(self._tx(self._steer_msg(-3)))
      for _ in range(5):
        self.assertTrue(self._tx(self._steer_msg(0, req=False)))


class TestHondaBoschAngleLoopAltBrakeSafety(TestHondaBoschAngleLoopSafety):
  """
    Covers the Honda Bosch safety mode on the Accord's angle-loop EPS firmware with the alternate brake message
  """
  SAFETY_PARAM = HondaSafetyFlags.EPS_ANGLE_LOOP | HondaSafetyFlags.ALT_BRAKE

  def _user_brake_msg(self, brake):
    return self._alt_brake_msg(brake)

  # the brake message does not take part in the closed loops: run them once, in the class above
  def test_openpilot_limiter_frames_pass(self):
    raise unittest.SkipTest("same as TestHondaBoschAngleLoopSafety")

  def test_override_return_with_an_old_angle(self):
    raise unittest.SkipTest("same as TestHondaBoschAngleLoopSafety")

  def test_send_stall(self):
    raise unittest.SkipTest("same as TestHondaBoschAngleLoopSafety")


class TestHondaBoschLongSafety(HondaButtonEnableBase, TestHondaBoschSafetyBase):
  """
    Covers the Honda Bosch safety mode with longitudinal control
  """
  SAFETY_PARAM = HondaSafetyFlags.BOSCH_LONG

  NO_GAS = -30000
  MAX_GAS = 2000
  MAX_ACCEL = 2.0  # accel is used for brakes, but openpilot can set positive values
  MIN_ACCEL = -3.5

  STEER_BUS = 1
  TX_MSGS = [[0xE4, 1], [0x1DF, 1], [0x1EF, 1], [0x1FA, 1], [0x30C, 1], [0x33D, 1], [0x33DA, 1], [0x33DB, 1], [0x39F, 1], [0x18DAB0F1, 1]]
  FWD_BLACKLISTED_ADDRS = {}
  # 0x1DF is to test that radar is disabled
  RELAY_MALFUNCTION_ADDRS = {1: (0xE4, 0x1DF, 0x33D, 0x33DA, 0x33DB)}  # STEERING_CONTROL, ACC_CONTROL

  def _send_gas_brake_msg(self, gas, accel):
    values = {
      "GAS_COMMAND": gas,
      "ACCEL_COMMAND": accel,
      "BRAKE_REQUEST": accel < 0,
    }
    return self.packer.make_can_msg_safety("ACC_CONTROL", self.PT_BUS, values)

  # Longitudinal doesn't need to send buttons
  def test_spam_cancel_safety_check(self):
    pass

  def test_diagnostics(self):
    tester_present = libsafety_py.make_CANPacket(0x18DAB0F1, self.PT_BUS, b"\x02\x3E\x80\x00\x00\x00\x00\x00")
    self.assertTrue(self._tx(tester_present))

    not_tester_present = libsafety_py.make_CANPacket(0x18DAB0F1, self.PT_BUS, b"\x03\xAA\xAA\x00\x00\x00\x00\x00")
    self.assertFalse(self._tx(not_tester_present))

  def test_gas_safety_check(self):
    for controls_allowed in [True, False]:
      for gas in np.arange(self.NO_GAS, self.MAX_GAS + 2000, 100):
        accel = 0 if gas < 0 else gas / 1000
        self.safety.set_controls_allowed(controls_allowed)
        send = (controls_allowed and 0 <= gas <= self.MAX_GAS) or gas == self.NO_GAS
        self.assertEqual(send, self._tx(self._send_gas_brake_msg(gas, accel)), (controls_allowed, gas, accel))

  def test_brake_safety_check(self):
    for controls_allowed in [True, False]:
      for accel in np.arange(self.MIN_ACCEL - 1, self.MAX_ACCEL + 1, 0.01):
        accel = round(accel, 2)  # floats might not hit exact boundary conditions without rounding
        self.safety.set_controls_allowed(controls_allowed)
        send = self.MIN_ACCEL <= accel <= self.MAX_ACCEL if controls_allowed else accel == 0
        self.assertEqual(send, self._tx(self._send_gas_brake_msg(self.NO_GAS, accel)), (controls_allowed, accel))

  def test_block_aeb(self):
    for controls_allowed in [True, False]:
      self.safety.set_controls_allowed(controls_allowed)
      for aeb_signals in ({"AEB_STATUS": 1}, {"AEB_PREPARE": 1}, {"AEB_BRAKING": 1}):
        values = {"GAS_COMMAND": self.NO_GAS, "ACCEL_COMMAND": 0, **aeb_signals}
        msg = self.packer.make_can_msg_safety("ACC_CONTROL", self.PT_BUS, values)
        self.assertFalse(self._tx(msg), msg=aeb_signals)
      self.assertTrue(self._tx(self._send_gas_brake_msg(self.NO_GAS, 0)))
class TestHondaBoschRadarlessSafetyBase(TestHondaBoschSafetyBase):
  """Base class for radarless Honda Bosch"""
  DBC = "honda_bosch_radarless_generated"

  PT_BUS = 0
  STEER_BUS = 0
  BUTTONS_BUS = 2  # camera controls ACC, need to send buttons on bus 2

  TX_MSGS = [[0xE4, 0], [0x296, 2], [0x33D, 0]]
  FWD_BLACKLISTED_ADDRS = {2: [0xE4, 0x33D]}
  RELAY_MALFUNCTION_ADDRS = {0: (0xE4, 0x33D)}  # STEERING_CONTROL
class TestHondaBoschRadarlessSafety(HondaPcmEnableBase, TestHondaBoschRadarlessSafetyBase):
  """
    Covers the Honda Bosch Radarless safety mode with stock longitudinal
  """
  SAFETY_PARAM = HondaSafetyFlags.RADARLESS
class TestHondaBoschRadarlessAltBrakeSafety(HondaPcmEnableBase, TestHondaBoschRadarlessSafetyBase, TestHondaBoschAltBrakeSafetyBase):
  """
    Covers the Honda Bosch Radarless safety mode with stock longitudinal and an alternate brake message
  """
  SAFETY_PARAM = HondaSafetyFlags.RADARLESS | HondaSafetyFlags.ALT_BRAKE
class TestHondaBoschRadarlessLongSafety(common.LongitudinalAccelSafetyTest, HondaButtonEnableBase,
                                        TestHondaBoschRadarlessSafetyBase):
  """
    Covers the Honda Bosch Radarless safety mode with longitudinal control
  """
  SAFETY_PARAM = HondaSafetyFlags.RADARLESS | HondaSafetyFlags.BOSCH_LONG

  TX_MSGS = [[0xE4, 0], [0x33D, 0], [0x1C8, 0], [0x30C, 0]]
  FWD_BLACKLISTED_ADDRS = {2: [0xE4, 0x33D, 0x1C8, 0x30C]}
  RELAY_MALFUNCTION_ADDRS = {0: (0xE4, 0x1C8, 0x30C, 0x33D)}

  def _accel_msg(self, accel):
    values = {
      "ACCEL_COMMAND": accel,
    }
    return self.packer.make_can_msg_safety("ACC_CONTROL", self.PT_BUS, values)

  def test_block_aeb(self):
    for controls_allowed in [True, False]:
      self.safety.set_controls_allowed(controls_allowed)
      for aeb_signals in ({"AEB_STATUS": 1}, {"AEB_PREPARE": 1}, {"AEB_BRAKING": 1}):
        values = {"ACCEL_COMMAND": 0, **aeb_signals}
        msg = self.packer.make_can_msg_safety("ACC_CONTROL", self.PT_BUS, values)
        self.assertFalse(self._tx(msg), msg=aeb_signals)
      self.assertTrue(self._tx(self._accel_msg(0)))

  # Longitudinal doesn't need to send buttons
  def test_spam_cancel_safety_check(self):
    pass
class TestHondaBoschCANFDSafetyBase(TestHondaBoschSafetyBase):
  """Base class for CANFD Honda Bosch"""
  DBC = "honda_common_canfd_generated"

  PT_BUS = 0
  STEER_BUS = 0
  BUTTONS_BUS = 0

  TX_MSGS = [[0xE4, 0], [0x296, 0], [0x33D, 0]]
  FWD_BLACKLISTED_ADDRS = {2: [0xE4, 0x33D]}
  RELAY_MALFUNCTION_ADDRS = {0: (0xE4, 0x33D)}
class TestHondaBoschCANFDSafety(HondaPcmEnableBase, TestHondaBoschCANFDSafetyBase):
  """
    Covers the Honda Bosch CANFD safety mode with stock longitudinal
  """
  SAFETY_PARAM = HondaSafetyFlags.BOSCH_CANFD
class TestHondaBoschCANFDAltBrakeSafety(HondaPcmEnableBase, TestHondaBoschCANFDSafetyBase, TestHondaBoschAltBrakeSafetyBase):
  """
    Covers the Honda Bosch CANFD safety mode with stock longitudinal and an alternate brake message
  """
  SAFETY_PARAM = HondaSafetyFlags.BOSCH_CANFD | HondaSafetyFlags.ALT_BRAKE
class TestHondaNidecHybridSafety(TestHondaNidecPcmSafety):
  """
    Covers the Honda Nidec safety mode with hybrid brake
  """

  BRAKE_SIG = "COMPUTER_BRAKE_HYBRID"
  DBC = "honda_clarity_hybrid_2018_can_generated"

  def setUp(self):
    self._safety_param_sp = HondaSafetyFlagsSP.NIDEC_HYBRID
    super().setUp()
if __name__ == "__main__":
  unittest.main()
