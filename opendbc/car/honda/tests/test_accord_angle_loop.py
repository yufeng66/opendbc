"""Accord on the angle-loop EPS firmware (39990-TVA,A16<letter> / A34<letter>): detection, the 0xE4 frame, the setpoint limits, the rack map."""
import math
import unittest
from types import SimpleNamespace

import numpy as np

from opendbc.can import CANPacker
from opendbc.car import Bus, gen_empty_fingerprint, structs
from opendbc.car.fw_versions import match_fw_to_car
from opendbc.car.honda.carcontroller import CarController
from opendbc.car.honda.carstate import CAN_REJECTED_BUS_OFFSET, CAN_RETURNED_BUS_OFFSET, AngleLoopMonitor
from opendbc.car.honda.fingerprints import FW_VERSIONS
from opendbc.car.honda.hondacan import CanBus, create_steering_control
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.steer_ratio import ACCORD_ANGLE_LOOP_STEER_RATIO, _ACCORD_ANGLE_LOOP_RATIO, _ACCORD_ANGLE_LOOP_RATIO_BP, \
                                          get_honda_vgr_inverse, vgr_linear_to_physical, vgr_physical_to_linear
from opendbc.car.honda.values import CAR, DBC, CarControllerParams, CruiseButtons, HondaFlags, HondaSafetyFlags, \
                                      is_accord_eps_angle_loop_fw
from opendbc.car.lateral import get_max_angle_delta_vm
from opendbc.car.vehicle_model import VehicleModel, calc_slip_factor
from opendbc.sunnypilot.car.honda.values_ext import HondaFlagsSP
from opendbc.testing import parameterized

P = CarControllerParams
SteerControlType = structs.CarParams.SteerControlType
STEERING_CONTROL = 0xE4
ACCORD_DBC = DBC[CAR.HONDA_ACCORD][Bus.pt]
ANGLE_FW = (b"39990-TVA,A16A\x00\x00", b"39990-TVA,A16B\x00\x00", b"39990-TVA,A16C\x00\x00", b"39990-TVA,A34C\x00\x00",
            b"39990-TVA,A34D\x00\x00")
TORQUE_MOD_FW = (b"39990-TVA,A150\x00\x00", b"39990-TVA,A160\x00\x00", b"39990-TVA,A340\x00\x00")
SERIAL = b"\x11L-130520-03461268" + b" " * 13  # a logging-only EPS response (HONDA_ALT_VERSION_REQUEST)


def eps(version, *, logging=False, address=0x18DA30F1, sub=0):
  return structs.CarParams.CarFw(ecu="eps", address=address, subAddress=sub, fwVersion=version, brand="honda", logging=logging)


def params(candidate, firmware):
  # both steps, as get_car runs them: _get_params_sp may change the CarParams again
  fingerprint = gen_empty_fingerprint()
  fingerprint[1][0x1A3] = 8
  CP = CarInterface.get_params(candidate, fingerprint, firmware, False, False, False)
  return CP, CarInterface.get_params_sp(CP, candidate, fingerprint, firmware, False, False, False)


def accord_params(*versions):
  return params(CAR.HONDA_ACCORD, [eps(version) for version in versions])


def accord_cp(*versions):
  return accord_params(*versions)[0]


def accord_ci(*versions):
  return CarInterface(*accord_params(*versions))


def approx(a, b, tol=1e-5):
  return math.isclose(a, b, rel_tol=0.0, abs_tol=tol)


def _controller():
  return CarController({Bus.pt: ACCORD_DBC}, *accord_params(ANGLE_FW[2]))


def _cc_cs(desired, measured, v, lat_active=True, steer_ready=True):
  CC = SimpleNamespace(actuators=SimpleNamespace(steeringAngleDeg=desired), latActive=lat_active)
  CS = SimpleNamespace(out=SimpleNamespace(steeringAngleDeg=measured, vEgoRaw=v), angle_loop_steer_ready=steer_ready)
  return CC, CS


def _source_setpoint(linear_deg):
  """The source fork's setpoint: the fixed point theta = linear * R(theta) / R(0)."""
  theta = linear_deg
  for _ in range(60):
    theta = linear_deg * float(np.interp(abs(theta), _ACCORD_ANGLE_LOOP_RATIO_BP, _ACCORD_ANGLE_LOOP_RATIO)) / _ACCORD_ANGLE_LOOP_RATIO[0]
  return theta


def _steer_fault_temporary(ci, status):
  ci.update([])  # the parser subscribes to a message on its first read
  values = {f"STEER_SENSOR_STATUS_{i}": bit for i, bit in zip((1, 2, 3), status, strict=True)}
  return ci.update([(1, [CANPacker(ACCORD_DBC).make_can_msg("STEERING_SENSORS", CanBus(ci.CP).pt, values)])])[0].steerFaultTemporary


def _sensor_frames(CP, statuses, start=0):
  # STEERING_SENSORS frames with the given status bits (7 = all three set), the counter running on from `start`
  packer = CANPacker(ACCORD_DBC)
  out = []
  for i, status in enumerate(statuses, start):
    values = {"STEER_SENSOR_STATUS_1": (status >> 2) & 1, "STEER_SENSOR_STATUS_2": (status >> 1) & 1,
              "STEER_SENSOR_STATUS_3": status & 1, "COUNTER": i % 4}
    out.append(packer.make_can_msg("STEERING_SENSORS", CanBus(CP).pt, values))
  return out


def _echo(request, rejected, bus=0):
  dat = bytes([0x00, 0x05, (0x80 if request else 0) | 0x08, 0x00, 0x00])
  return (STEERING_CONTROL, dat, bus + (CAN_REJECTED_BUS_OFFSET if rejected else CAN_RETURNED_BUS_OFFSET))


class _Car:
  """CarInterface of the angle-loop Accord fed cycle by cycle with the messages the expected-rejection rule reads."""
  def __init__(self):
    self.ci = accord_ci(ANGLE_FW[2])
    self.packer = CANPacker(ACCORD_DBC)
    self.pt = CanBus(self.ci.CP).pt
    self.n = 0
    self.t = 1_000_000_000
    self.ci.update([])  # the parsers subscribe to their messages on the first read

  def cycle(self, echoes=(), cruise=True, brake=False, main=True, button=0):
    msgs = [
      self.packer.make_can_msg("POWERTRAIN_DATA", self.pt, {"ACC_STATUS": cruise, "BRAKE_PRESSED": brake, "COUNTER": self.n % 4}),
      self.packer.make_can_msg("SCM_FEEDBACK", self.pt, {"MAIN_ON": main, "COUNTER": self.n % 4}),
      self.packer.make_can_msg("SCM_BUTTONS", self.pt, {"CRUISE_BUTTONS": button, "COUNTER": self.n % 4}),
      *_sensor_frames(self.ci.CP, [7], start=self.n),
    ]
    self.n += 1
    self.t += 10_000_000
    return self.ci.update([(self.t, [*msgs, *echoes])])[0]


class TestAccordAngleLoop(unittest.TestCase):
  @parameterized("fw, expected", [
    (b"39990-TVA,A16A\x00\x00", True),   # NUL-padded as the car reports it
    (b"39990-TVA,A16B\x00\x00", True),
    (b"39990-TVA,A16C", True),
    (b"39990-TVA,A34C\x00\x00", True),   # the A340 compile
    (b"39990-TVA,A34D\x00\x00", True),
    (b"39990-TVA,A150\x00\x00", False),  # torque-map (2x) images
    (b"39990-TVA,A160\x00\x00", False),
    (b"39990-TVA,A340\x00\x00", False),
    (b"39990-TVA-A160\x00\x00", False),  # stock
    (b"39990-TVA-A340\x00\x00", False),
    (b"39990-TVA,A24C", False),          # no such family
    (b"39990-TVA,A16", False),
    (b"39990-TVA,A16AB", False),
    (b"39990-TVA,A16a", False),
    (b"39990-TVB,A16A", False),
    (b"", False),
  ])
  def test_fw_detection(self, fw, expected):
    assert is_accord_eps_angle_loop_fw(fw) is expected

  @parameterized("fw", ANGLE_FW)
  def test_angle_fw_selects_angle_control(self, fw):
    CP, CP_SP = accord_params(fw)
    assert CP.steerControlType == SteerControlType.angle
    assert not CP_SP.flags & HondaFlagsSP.EPS_MODIFIED
    assert CP.flags & HondaFlags.EPS_ANGLE_LOOP_FW
    assert not CP.dashcamOnly
    assert approx(CP.steerActuatorDelay, P.ANGLE_STEER_ACTUATOR_DELAY)
    assert approx(CP.steerRatio, ACCORD_ANGLE_LOOP_STEER_RATIO)
    # the onroad torque bar divides by CP.maxLateralAccel; the torque fit's value would peg it on every turn
    assert approx(CP.maxLateralAccel, 3.0 + 9.81 * 0.06)
    # not a torque tune: the torque learner and the torque controller extensions stay off
    assert CP.lateralTuning.which() == 'pid'
    assert get_honda_vgr_inverse(CP.flags) is not None
    assert CarController({Bus.pt: ACCORD_DBC}, CP, CP_SP).angle_mode
    # the panda checks 0xE4 as an angle setpoint
    assert CP.safetyConfigs[-1].safetyModel == structs.CarParams.SafetyModel.hondaBosch
    assert CP.safetyConfigs[-1].safetyParam & HondaSafetyFlags.EPS_ANGLE_LOOP

  def test_angle_limits_match_the_source(self):
    limits = P.ANGLE_LIMITS
    assert limits.STEER_ANGLE_MAX == 400
    assert limits.MAX_ANGLE_RATE == 2.5
    assert approx(limits.MAX_LATERAL_ACCEL, 3.0 + 9.81 * 0.06)
    assert approx(limits.MAX_LATERAL_JERK, 3.0 + 9.81 * 0.06)
    assert P.STEER_STEP == 1
    assert P.ANGLE_ERROR_MAX_BP == [3.1, 8.0, 10.0, 11.75, 17.5, 26.9]
    assert P.ANGLE_ERROR_MAX_V == [35.4, 23.4, 45.0, 61.0, 25.0, 12.2]
    assert P.ANGLE_ARM == 2
    assert P.ANGLE_STEER_ACTUATOR_DELAY == 0.15

  def test_panda_angle_check_matches_the_limiter(self):
    # opendbc/safety/modes/honda.h (honda_angle_loop_steer_check) hard-codes these: change it with them
    CP = accord_cp(ANGLE_FW[2])
    assert approx(CP.steerRatio, 16.84) and approx(CP.wheelbase, 2.83)
    assert approx(calc_slip_factor(VehicleModel(CP)), -0.0006999872680281922, 1e-10)
    # the panda takes a setpoint at least this far from the wheel as one the error clip pulled towards it
    assert min(P.ANGLE_ERROR_MAX_V) >= 12.2
    assert P.ANGLE_LIMITS.STEER_ANGLE_MAX == 400 and P.STEER_STEP == 1 and P.ANGLE_ARM == 2
    # the panda caps the step at 2.5 deg + 1 count per frame
    assert P.ANGLE_LIMITS.MAX_ANGLE_RATE == 2.5
    # the panda waits for 6 valid angle samples in a row (MAX_SAMPLE_VALS); openpilot mirrors it
    assert AngleLoopMonitor.VALID_SAMPLES == 6

  @parameterized("fw", [b"39990-TVA-A160\x00\x00", *TORQUE_MOD_FW])
  def test_other_fw_keeps_torque_control(self, fw):
    CP, CP_SP = accord_params(fw)
    stock = accord_cp()
    assert CP.steerControlType == SteerControlType.torque
    assert not CP.flags & HondaFlags.EPS_ANGLE_LOOP_FW and not CP.dashcamOnly
    # sunnypilot: a torque-mod image takes the modified-EPS PID tune
    assert bool(CP_SP.flags & HondaFlagsSP.EPS_MODIFIED) == (fw in TORQUE_MOD_FW)
    assert CP.lateralTuning.which() == 'pid'
    assert approx(CP.lateralTuning.pid.kpV[0], 0.3 if fw in TORQUE_MOD_FW else 0.6)
    assert (CP.steerRatio, CP.steerActuatorDelay, CP.maxLateralAccel) == (stock.steerRatio, stock.steerActuatorDelay, stock.maxLateralAccel)
    assert get_honda_vgr_inverse(CP.flags) is None
    assert not CarController({Bus.pt: ACCORD_DBC}, CP, CP_SP).angle_mode
    assert CP.safetyConfigs[-1].safetyParam == stock.safetyConfigs[-1].safetyParam
    assert not CP.safetyConfigs[-1].safetyParam & HondaSafetyFlags.EPS_ANGLE_LOOP

  @parameterized("firmware", [
    ([structs.CarParams.CarFw(ecu="srs", address=0x18DA53F1, fwVersion=b"77959-TVA-A460\x00\x00", brand="honda")],),
    ([eps(ANGLE_FW[2], logging=True)],),  # a logging-only response is not a firmware image, so the EPS did not answer
    ([eps(TORQUE_MOD_FW[0], logging=True)],),
  ])
  def test_accord_without_eps_answer_is_dashcam_only(self, firmware):
    # the stock torque path would engage while an angle-loop EPS gives no output
    CP, CP_SP = params(CAR.HONDA_ACCORD, firmware)
    assert CP.dashcamOnly and CP.steerControlType == SteerControlType.torque
    assert not CP.flags & HondaFlags.EPS_ANGLE_LOOP_FW and not CP_SP.flags & HondaFlagsSP.EPS_MODIFIED
    # the Accord only
    assert not params(CAR.HONDA_CIVIC_BOSCH, firmware)[0].dashcamOnly

  @parameterized("candidate, live, locked", [
    (CAR.HONDA_ACCORD, True, True),         # selected by hand, every firmware query silent
    (CAR.HONDA_ACCORD, False, False),       # no car: tests
    (CAR.HONDA_CIVIC_BOSCH, True, False),   # the Accord only
    (CAR.HONDA_CIVIC_BOSCH, False, False),
  ])
  def test_empty_firmware_list_locks_a_live_accord(self, candidate, live, locked):
    fingerprint = gen_empty_fingerprint()
    if live:
      fingerprint[1][0x1A3] = 8
    CP = CarInterface.get_params(candidate, fingerprint, [], False, False, False)
    assert CP.dashcamOnly == locked
    CP_SP = CarInterface.get_params_sp(CP, candidate, fingerprint, [], False, False, False)
    assert CP.dashcamOnly == locked
    assert CP.steerControlType == SteerControlType.torque
    assert not CP.flags & HondaFlags.EPS_ANGLE_LOOP_FW and not CP_SP.flags & HondaFlagsSP.EPS_MODIFIED

  def test_docs_placeholder_firmware_does_not_lock(self):
    # the docs and car list generators pass one entry of an unknown ECU
    args = (CAR.HONDA_ACCORD, gen_empty_fingerprint(), [structs.CarParams.CarFw(ecu="unknown")], False, False, True)
    CP = CarInterface.get_params(*args)
    CarInterface.get_params_sp(CP, *args)
    assert not CP.dashcamOnly

  @parameterized("candidate, firmware", [
    (CAR.HONDA_CIVIC_BOSCH, [eps(ANGLE_FW[2])]),                                # not an Accord
    (CAR.HONDA_CRV_5G, [eps(ANGLE_FW[3])]),
    (CAR.ACURA_RDX_3G_MMR, [eps(ANGLE_FW[2])]),                                 # sets dashcamOnly itself
    (CAR.HONDA_ACCORD, [eps(ANGLE_FW[2], address=0x18DA31F1)]),
    (CAR.HONDA_ACCORD, [eps(ANGLE_FW[2], sub=1)]),
    (CAR.HONDA_ACCORD, [eps(ANGLE_FW[2]), eps(b"39990-TVA-A160\x00\x00")]),  # mixed with stock
    (CAR.HONDA_ACCORD, [eps(ANGLE_FW[2]), eps(TORQUE_MOD_FW[0])]),            # mixed with the torque mod
    (CAR.HONDA_ACCORD, [eps(ANGLE_FW[2]), eps(SERIAL)]),                      # mixed with an unknown non-logging response
  ])
  def test_inconsistent_angle_fw_is_dashcam_only(self, candidate, firmware):
    CP, CP_SP = params(candidate, firmware)
    assert CP.dashcamOnly
    assert not CP_SP.flags & HondaFlagsSP.EPS_MODIFIED
    assert CP.steerControlType == SteerControlType.torque
    assert not CP.flags & HondaFlags.EPS_ANGLE_LOOP_FW
    assert not CP.safetyConfigs[-1].safetyParam & HondaSafetyFlags.EPS_ANGLE_LOOP

  def test_angle_loop_eps_ignores_logged_diagnostic_response(self):
    CP, _ = params(CAR.HONDA_ACCORD, [eps(ANGLE_FW[2]), eps(SERIAL, logging=True)])
    assert CP.flags & HondaFlags.EPS_ANGLE_LOOP_FW and not CP.dashcamOnly
    assert CP.to_dict() == accord_cp(ANGLE_FW[2]).to_dict()

  @parameterized("fw", ANGLE_FW + TORQUE_MOD_FW)
  def test_exact_fw_match(self, fw):
    # one known image per Accord ECU, with the EPS replaced by the modified image
    cohort = {key: versions[0] for key, versions in FW_VERSIONS[CAR.HONDA_ACCORD].items()}
    cohort[(structs.CarParams.Ecu.eps, 0x18da30f1, None)] = fw
    firmware = [structs.CarParams.CarFw(ecu=ecu, address=address, subAddress=0, fwVersion=value, brand="honda")
                for (ecu, address, _), value in cohort.items()]
    exact, matches = match_fw_to_car(firmware, "", allow_exact=True, allow_fuzzy=False, log=False)
    assert exact and matches == {CAR.HONDA_ACCORD}

  def test_torque_frame_leaves_the_arm_bits_clear(self):
    _, dat, _ = create_steering_control(CANPacker(ACCORD_DBC), CanBus(accord_cp()), -1, True, True)
    assert dat[:2] == b"\xff\xff" and (dat[2] >> 2) & 0x3 == 0

  def test_angle_frame_differs_from_the_torque_frame_only_in_the_arm_bits(self):
    packer, CAN = CANPacker(ACCORD_DBC), CanBus(accord_cp())
    for value, active in ((0, False), (123, True), (-4000, True)):
      _, torque, _ = create_steering_control(packer, CAN, value, active, False)
      _, angle, _ = create_steering_control(packer, CAN, value, active, False, angle_arm=P.ANGLE_ARM)
      assert torque[:2] == angle[:2] and (angle[2] >> 2) & 0x3 == P.ANGLE_ARM
      assert torque[2] == angle[2] & ~0x0C & 0xFF and torque[3] == angle[3]

  @parameterized("active", [False, True])
  def test_angle_frame_from_the_controller(self, active):
    # the real update(): ARM on every frame; the setpoint and the request only while lateral is active
    ci = accord_ci(ANGLE_FW[2])
    ci.update([])  # the parser subscribes to a message on its first read
    ci.update([(1, _sensor_frames(ci.CP, [7] * AngleLoopMonitor.VALID_SAMPLES))])  # a full window of valid angles
    assert ci.CS.angle_loop_steer_ready
    ci.CS.out = structs.CarState(vEgo=15.0, vEgoRaw=15.0, steeringAngleDeg=-12.3).as_reader()
    cc = structs.CarControl(latActive=active)
    cc.actuators.steeringAngleDeg = -40.0
    for tick in range(3):
      actuators, frames = ci.apply(cc.as_reader(), structs.CarControlSP(), 1_000_000_000 + tick * 10_000_000)
      dat = next(frame for frame in frames if frame[0] == STEERING_CONTROL)[1]
      raw = int.from_bytes(dat[0:2], "big", signed=True)
      assert (dat[2] >> 2) & 0x3 == P.ANGLE_ARM   # byte 2 bits 3:2
      assert bool(dat[2] & 0x80) == active        # STEER_TORQUE_REQUEST
      assert raw == actuators.torqueOutputCan == (math.floor(-10.0 * actuators.steeringAngleDeg + 0.5) if active else 0)
      assert actuators.torque == 0.0
    assert (raw > 123) == active  # right of the wheel (-12.3 deg = raw 123) and moving towards -40 deg

  def test_rate_limit_then_error_clip(self):
    cc = _controller()
    v, measured = 20.0, 0.0
    err = float(np.interp(v, P.ANGLE_ERROR_MAX_BP, P.ANGLE_ERROR_MAX_V))
    previous = measured  # the first frame seeds the limiter from the wheel
    # at this speed the lateral jerk limit binds, well below MAX_ANGLE_RATE
    step_max = get_max_angle_delta_vm(v, cc.VM, cc.params)
    assert 0 < step_max < 0.2 * P.ANGLE_LIMITS.MAX_ANGLE_RATE
    for _ in range(200):
      apply_angle, raw = cc._update_angle(*_cc_cs(90.0, measured, v))
      assert 0 <= cc.apply_angle_last - previous <= step_max + 1e-9
      assert raw == math.floor(-10.0 * apply_angle + 0.5)
      previous = cc.apply_angle_last
    assert approx(apply_angle, measured + err)  # the wheel never moved: the clip holds the send at +err
    assert cc.apply_angle_last > measured + err         # while the limiter state ran on

  def test_lateral_accel_limit_caps_the_setpoint(self):
    # at highway speed the vehicle model accel limit binds well inside the 400 deg setpoint limit
    cc = _controller()
    for _ in range(500):
      cc._update_angle(*_cc_cs(90.0, 0.0, 30.0))
    max_curvature = P.ANGLE_LIMITS.MAX_LATERAL_ACCEL / 30.0 ** 2
    assert approx(cc.apply_angle_last, math.degrees(cc.VM.get_steer_from_curvature(max_curvature, 30.0, 0)))
    assert cc.apply_angle_last < 20.0

  def test_wheel_motion_does_not_feed_the_limiter_state(self):
    # same command, different wheel paths: while lateral is active the limiter state must not depend on the wheel
    rng = np.random.default_rng(0)
    a, b = _controller(), _controller()
    a.apply_angle_last = b.apply_angle_last = 0.0
    for i in range(300):
      desired = 60.0 * math.sin(i / 20.0)
      a._update_angle(*_cc_cs(desired, 0.0, 12.0))
      b._update_angle(*_cc_cs(desired, float(rng.normal(0.0, 15.0)), 12.0))
      assert a.apply_angle_last == b.apply_angle_last

  def test_first_frame_seeds_from_the_wheel(self):
    apply_angle, _ = _controller()._update_angle(*_cc_cs(30.0, 25.0, 10.0))
    assert 25.0 < apply_angle <= 25.0 + P.ANGLE_LIMITS.MAX_ANGLE_RATE

  def test_inactive_limiter_follows_the_wheel_and_sends_zero(self):
    cc = _controller()
    cc.apply_angle_last = 50.0
    apply_angle, raw = cc._update_angle(*_cc_cs(50.0, -12.34, 15.0, lat_active=False))
    assert apply_angle == cc.apply_angle_last == -12.34
    assert raw == 0  # no idle hold at the wheel angle: the panda would drop the frame

  def test_setpoint_limit_outranks_the_error_clip(self):
    cc = _controller()
    cc.apply_angle_last = 400.0
    # a wheel past the limit: the error clip alone would send 404.6 deg
    assert cc._update_angle(*_cc_cs(400.0, 440.0, 1.0)) == (P.ANGLE_LIMITS.STEER_ANGLE_MAX, -4000)

  def test_rack_map_is_the_source_fixed_point(self):
    linear_bp, angle_bp = inverse = get_honda_vgr_inverse(HondaFlags.EPS_ANGLE_LOOP_FW)
    assert angle_bp[-1] >= P.ANGLE_LIMITS.STEER_ANGLE_MAX and set(_ACCORD_ANGLE_LOOP_RATIO_BP) <= set(angle_bp)
    assert all(b > a for a, b in zip(linear_bp, linear_bp[1:], strict=False))
    for linear in np.arange(0.0, linear_bp[-1], 0.37):
      for signed in (float(linear), -float(linear)):
        physical = vgr_linear_to_physical(signed, inverse)
        assert approx(physical, _source_setpoint(signed), 0.02)
        assert approx(vgr_physical_to_linear(physical, inverse), signed, 1e-9)
        if abs(signed) <= 31.0:
          assert approx(physical, signed, 1e-12)  # flat on centre: the map is the identity there

  def test_no_rack_map_without_the_flag(self):
    assert get_honda_vgr_inverse(0) is None
    assert vgr_linear_to_physical(123.4, None) == 123.4
    assert vgr_physical_to_linear(-123.4, None) == -123.4

  @parameterized("status, fault", [((1, 1, 1), False), ((0, 1, 1), True), ((1, 0, 1), True), ((1, 1, 0), True)])
  def test_steer_sensor_status_fault(self, status, fault):
    assert _steer_fault_temporary(accord_ci(ANGLE_FW[2]), status) == fault
    assert not _steer_fault_temporary(accord_ci(), status)  # only the angle-loop EPS servoes from this angle

  @parameterized("race", [1, 2, 3])
  def test_disengagement_raises_no_steer_fault(self, race):
    # the panda drops lateral control 1-3 frames before openpilot does: those requests are rejected, then idle frames pass
    m = AngleLoopMonitor(0)
    m.update_can([(0, [_echo(True, False)] * 10 + [_echo(True, True)] * race + [_echo(False, False)] * 5)])
    assert not m.rejected_fault
    # the same with the idle frames arriving in the next cycles
    m = AngleLoopMonitor(0)
    for k in range(race):
      m.update_can([(k, [_echo(True, True)])])
    m.update_can([(race, [_echo(False, False)])])
    m.update_can([(race + 1, [_echo(True, True)] * (AngleLoopMonitor.REJECTED_REQUESTS - 1))])
    assert not m.rejected_fault

  def test_rejected_requests_raise_a_steer_fault_for_one_second(self):
    m = AngleLoopMonitor(0)
    t = 5_000_000_000
    for k in range(AngleLoopMonitor.REJECTED_REQUESTS - 1):
      m.update_can([(t + k * 10_000_000, [_echo(True, True)])])
      assert not m.rejected_fault
    last = t + 3 * 10_000_000
    m.update_can([(last, [_echo(True, True)])])
    assert m.rejected_fault
    # openpilot now sends idle frames, which pass; a request still in flight is rejected and extends the fault
    m.update_can([(last + 10_000_000, [_echo(False, False)])])
    m.update_can([(last + 20_000_000, [_echo(True, True)])])
    last += 20_000_000
    m.update_can([(last + AngleLoopMonitor.REJECTED_HOLD_NS - 1, [_echo(False, False)])])
    assert m.rejected_fault
    m.update_can([(last + AngleLoopMonitor.REJECTED_HOLD_NS, [_echo(False, False)])])
    assert not m.rejected_fault

  def test_monitor_reads_only_its_own_echoes(self):
    m = AngleLoopMonitor(0)
    frames = [(STEERING_CONTROL, _echo(True, True)[1], 1 + CAN_REJECTED_BUS_OFFSET),  # another bus
              (0x1FA, _echo(True, True)[1], CAN_REJECTED_BUS_OFFSET),  # another message
              (STEERING_CONTROL, _echo(True, True)[1], 0)]  # a frame on the bus itself
    m.update_can([(0, frames * 10)])
    assert m.rejected_in_row == 0 and not m.rejected_fault
    # a rejected idle frame (e.g. before the car's safety mode is set) restarts the count
    m.update_can([(1, [_echo(True, True)] * 3 + [_echo(False, True)] + [_echo(True, True)] * 3)])
    assert m.rejected_in_row == 3 and not m.rejected_fault

  def test_steer_fault_from_rejected_requests_in_carstate(self):
    # through the real CarInterface.update, engaged: the echoes set steerFaultTemporary and no CAN parser sees them
    car = _Car()
    car.cycle()
    nonempty = {bus: cp.last_nonempty_nanos for bus, cp in car.ci.can_parsers.items()}
    CS, _ = car.ci.update([(car.t, [_echo(True, True)] * AngleLoopMonitor.REJECTED_REQUESTS)])
    assert CS.steerFaultTemporary
    assert {bus: cp.last_nonempty_nanos for bus, cp in car.ci.can_parsers.items()} == nonempty
    car.t += 1_100_000_000
    assert not car.cycle([_echo(False, False)]).steerFaultTemporary

  def test_torque_accord_has_no_monitor(self):
    ci = accord_ci()
    assert ci.CS.angle_loop is None and ci.CS.angle_loop_steer_ready
    CS, _ = ci.update([(2_000_000_000, [_echo(True, True)] * 10)])
    assert not CS.steerFaultTemporary

  def test_glitch_in_a_cycle_raises_the_fault_and_pauses(self):
    # one invalid sample that is not the last of the cycle: a steer fault for that cycle, and no request until the
    # panda's window of 6 valid samples is full again; then the controller steers from the wheel
    ci = accord_ci(ANGLE_FW[2])
    ci.update([])
    CS, _ = ci.update([(1, _sensor_frames(ci.CP, [7] * 6))])
    assert ci.CS.angle_loop_steer_ready and not CS.steerFaultTemporary
    CS, _ = ci.update([(2, _sensor_frames(ci.CP, [7, 3, 7], start=6))])
    assert CS.steerFaultTemporary and not ci.CS.angle_loop_steer_ready
    ci.CS.out = structs.CarState(vEgo=15.0, vEgoRaw=15.0, steeringAngleDeg=-12.3).as_reader()
    cc = structs.CarControl(latActive=True)
    cc.actuators.steeringAngleDeg = -40.0
    _, frames = ci.apply(cc.as_reader(), structs.CarControlSP(), 1_000_000_000)
    dat = next(frame for frame in frames if frame[0] == STEERING_CONTROL)[1]
    assert dat[0:2] == b"\x00\x00" and not dat[2] & 0x80 and (dat[2] >> 2) & 0x3 == P.ANGLE_ARM
    ci.update([(3, _sensor_frames(ci.CP, [7] * 4, start=9))])
    assert not ci.CS.angle_loop_steer_ready  # 5 valid samples since the glitch
    ci.update([(4, _sensor_frames(ci.CP, [7], start=13))])
    assert ci.CS.angle_loop_steer_ready
    ci.CS.out = structs.CarState(vEgo=15.0, vEgoRaw=15.0, steeringAngleDeg=-12.3).as_reader()
    _, frames = ci.apply(cc.as_reader(), structs.CarControlSP(), 1_010_000_000)
    dat = next(frame for frame in frames if frame[0] == STEERING_CONTROL)[1]
    raw = int.from_bytes(dat[0:2], "big", signed=True)
    assert dat[2] & 0x80 and 123 < raw <= 123 + 25  # one step from the wheel (-12.3 deg = raw 123)

  def test_pause_seeds_the_limiter_from_the_wheel(self):
    cc = _controller()
    cc._update_angle(*_cc_cs(30.0, 0.0, 10.0))
    apply_angle, raw = cc._update_angle(*_cc_cs(30.0, 20.0, 10.0, steer_ready=False))
    assert raw == 0 and apply_angle == cc.apply_angle_last == 20.0

  @parameterized("cause, late", [(cause, late) for cause in ("brake", "cancel") for late in range(1, 7)])
  def test_slow_disengagement_raises_no_steer_fault(self, cause, late):
    # the panda drops lateral control on the brake or the cancel button; openpilot, `late` frames behind, still sends
    # requests that are rejected, then idle frames. The car state shows why: no fault, and an engagement right after
    # is not refused
    car = _Car()
    for _ in range(10):
      assert not car.cycle([_echo(True, False)]).steerFaultTemporary
    for k in range(late + 3):
      brake, button = cause == "brake", (CruiseButtons.CANCEL if cause == "cancel" and k < 3 else 0)
      echo = _echo(True, True) if k < late else _echo(False, False)
      CS = car.cycle([echo], cruise=k < 2, brake=brake, button=button)
      assert not CS.steerFaultTemporary, (cause, late, k)

  def test_requests_with_cruise_off_still_release(self):
    # requests that go on after cruise is off are rejected: from the 10th in a row the fault releases the EPS
    car = _Car()
    car.cycle([_echo(True, False)])
    for k in range(1, 13):
      CS = car.cycle([_echo(True, True)], cruise=False)
      assert CS.steerFaultTemporary == (k >= AngleLoopMonitor.REJECTED_REQUESTS_EXPECTED), k
    # the count was not reset while the rejections were expected
    assert car.ci.CS.angle_loop.rejected_in_row == 12

  @parameterized("reason", ["cruise", "brake", "main", "cancel", "main button"])
  def test_each_expected_reason(self, reason):
    # each reason alone raises the trip count from 4 to exactly 10
    state = {"cruise": {"cruise": False}, "brake": {"brake": True}, "main": {"main": False},
             "cancel": {"button": CruiseButtons.CANCEL}, "main button": {"button": CruiseButtons.MAIN}}[reason]
    car = _Car()
    car.cycle([_echo(True, False)], **state)
    assert not car.cycle([_echo(True, True)] * 9, **state).steerFaultTemporary
    assert car.cycle([_echo(True, True)], **state).steerFaultTemporary

  def test_engaged_trip_count_is_four(self):
    car = _Car()
    car.cycle([_echo(True, False)])
    for k in range(1, 6):
      assert car.cycle([_echo(True, True)]).steerFaultTemporary == (k >= AngleLoopMonitor.REJECTED_REQUESTS), k

  def test_count_resets_only_on_its_echoes(self):
    # the radar's 0xE4 on bus 1 and the camera's on bus 2 come at 100 Hz between the echoes: they must not reset the count
    m = AngleLoopMonitor(0)
    frames = []
    for _ in range(AngleLoopMonitor.REJECTED_REQUESTS):
      frames += [(STEERING_CONTROL, _echo(True, False)[1], 1), (STEERING_CONTROL, _echo(False, False)[1], 2), _echo(True, True)]
    m.update_can([(0, frames)])
    assert m.rejected_in_row == AngleLoopMonitor.REJECTED_REQUESTS and m.rejected_fault
    m = AngleLoopMonitor(0)
    m.update_can([(0, [_echo(True, True), _echo(True, True), _echo(True, False), _echo(True, True)])])
    assert m.rejected_in_row == 1

  def test_bad_sample_every_five_frames_is_never_silent(self):
    # the reviewer's pattern: one bad status every 5 frames, never the last frame of a cycle. The gate stays closed,
    # and the fault is raised; the gate and the fault never disagree for more than the 6-sample wait
    ci = accord_ci(ANGLE_FW[2])
    ci.update([])
    n, silent, longest, faults = 0, 0, 0, 0
    for _ in range(40):
      for cycle in ([3, 7], [7], [7], [7]):  # 5 frames in 4 cycles, the bad one first in its cycle
        CS, _ = ci.update([(n, _sensor_frames(ci.CP, cycle, start=n))])
        n += len(cycle)
        faults += CS.steerFaultTemporary
        silent = silent + len(cycle) if (not ci.CS.angle_loop_steer_ready and not CS.steerFaultTemporary) else 0
        longest = max(longest, silent)
    assert faults >= 40 and not ci.CS.angle_loop_steer_ready
    assert longest <= AngleLoopMonitor.VALID_SAMPLES
