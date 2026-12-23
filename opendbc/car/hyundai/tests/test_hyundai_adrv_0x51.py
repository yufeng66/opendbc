import math
import unittest

from opendbc.can import CANPacker
from opendbc.car import Bus, gen_empty_fingerprint, structs
from opendbc.car.hyundai import hyundaicanfd
from opendbc.car.hyundai.hyundaicanfd import CanBus, adrv_0x51_can_canfd_blended_data, hkg_can_fd_checksum
from opendbc.car.hyundai.interface import CarInterface
from opendbc.car.hyundai.values import CAR, DBC, HyundaiFlags
from opendbc.sunnypilot.car.hyundai.escc import ESCC_MSG
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP

GearShifter = structs.CarState.GearShifter

# Frames the 2023 Palisade's own ADRV sent (stock cruise, comma 3X rlogs of 2026-12), with the car state at that moment:
# (route--segment, frame index), gear, ACC engaged (SCC12 ACCMode != 0), and the inputs the frame itself carries.
# The builder must give back every byte, the CRC included. None of these frames has an ADRV target in it.
REAL_FRAMES = [
  # parked, standing (path radius -8192 = stopped)
  ('000001c8--a5d42c8a7b--57 #997', GearShifter.park, False, 0.0, -0.07, 63.0,
   '385dfd08f9ff7602000000000020ffff000080ff03e0ff0000401f0010000000'),
  # reversing at full right lock: drive-state byte 0x08, radius -10 m (shortest the ADRV sends)
  ('000001e0--849b6a2c47--0 #1994', GearShifter.reverse, False, 0.90, 9.66, -526.9,
   '4679a108c6036beb5a000000f63fffff000080ff03e0ff0000401f0010000000'),
  # drive, standing, cruise off
  ('000001bd--122a0b9d05--4 #2991', GearShifter.drive, False, 0.0, -0.04, 4.8,
   'dec1bc09fcff3000000000000020ffff000080ff03e0ff0000401f0010000000'),
  # drive, turning out of a parking spot at walking speed (radius clamped to +10 m)
  ('000001bd--122a0b9d05--8 #0', GearShifter.drive, False, 1.41, 18.66, 520.3,
   '6a7dcc094a0753148d0000000a00ffff000081ff03e0ff0000401f0010000000'),
  # drive at 30 m/s with ACC engaged, straight (radius -8191), no lead
  ('000001be--ebd493292f--3 #2991', GearShifter.drive, True, 29.93, -0.05, 0.9,
   '03ef8109fbff0900b10b00000120ffff02009dff03e0ff0000401f0050000000'),
  ('000001c4--3ccfdbfccf--6 #2991', GearShifter.drive, True, 30.51, 0.03, 0.3,
   '67b2de0903000300eb0b0000ff1fffff02009eff03e0ff0000401f0050000000'),
]


class FakeCS:
  def __init__(self, gear=GearShifter.drive, speed=0.0, yaw=0.0, steer=0.0):
    self.out = structs.CarState(gearShifter=gear, steeringAngleDeg=steer)
    self.adrv_speed = speed
    self.adrv_yaw_rate = yaw


def palisade_fingerprint():
  fingerprint = gen_empty_fingerprint()
  fingerprint[2][0x50] = 16  # LKAS from the camera: the HDA2 harness
  return fingerprint


def palisade_cp(alpha_long: bool):
  CP = CarInterface.get_params(CAR.HYUNDAI_PALISADE_2023, palisade_fingerprint(), [], alpha_long, False, False)
  assert CP.flags & HyundaiFlags.CAN_CANFD_BLENDED and CP.flags & HyundaiFlags.CANFD_LKA_STEER_MSG
  return CP


class TestAdrv0x51CanCanfdBlended(unittest.TestCase):
  def test_real_frames(self):
    for name, gear, acc, speed, yaw, steer, hexframe in REAL_FRAMES:
      with self.subTest(frame=name):
        car = bytes.fromhex(hexframe)
        built = adrv_0x51_can_canfd_blended_data(car[2], gear in hyundaicanfd.ADRV_0x51_FORWARD_GEARS, gear == GearShifter.reverse,
                                                 speed, yaw, steer, acc)
        self.assertEqual(built.hex(), hexframe)
        # the CRC of the car's own frame, recomputed
        self.assertEqual(hkg_can_fd_checksum(0x51, None, bytearray(car)), int.from_bytes(car[0:2], 'little'))

  def test_field_packing(self):
    dat = adrv_0x51_can_canfd_blended_data(0x5A, True, False, 12.345, -3.21, 123.4, True)
    self.assertEqual(len(dat), 32)
    self.assertEqual(int.from_bytes(dat[0:2], 'little'), hkg_can_fd_checksum(0x51, None, bytearray(dat)))
    self.assertEqual(dat[2], 0x5A)
    self.assertEqual(dat[3], 0x09)
    self.assertEqual(int.from_bytes(dat[4:6], 'little', signed=True), -321)
    self.assertEqual(int.from_bytes(dat[6:8], 'little', signed=True), 1234)
    self.assertEqual(int.from_bytes(dat[8:10], 'little'), 1234)  # 12.345 m/s -> 12.34 (round half to even) or 12.35
    radius = int.from_bytes(dat[12:14], 'little')
    radius = radius - 0x4000 if radius >= 0x2000 else radius
    self.assertEqual(radius, round(12.34 / math.radians(-3.21)))
    self.assertEqual(dat[16], 0x02)
    self.assertEqual(dat[18], 0x80 | 12)
    self.assertEqual(dat[28], 0x50)
    self.assertEqual(dat[10:12] + bytes([dat[23]]) + dat[29:32], bytes(6))

  def test_acc_bit_cleared_at_a_stop(self):
    # the ADRV clears byte 16 bit 1 below 0.30 m/s while ACC stays engaged; byte 28 keeps showing ACC
    for speed, expected in ((0.0, 0x00), (0.29, 0x00), (0.30, 0x02), (5.0, 0x02)):
      dat = adrv_0x51_can_canfd_blended_data(0, True, False, speed, 0.0, 0.0, True)
      self.assertEqual(dat[16], expected, speed)
      self.assertEqual(dat[28], 0x50)
    self.assertEqual(adrv_0x51_can_canfd_blended_data(0, True, False, 5.0, 0.0, 0.0, False)[16], 0x00)

  def test_radius(self):
    def radius(speed, yaw, reverse=False):
      dat = adrv_0x51_can_canfd_blended_data(0, not reverse, reverse, speed, yaw, 0.0, False)
      r = int.from_bytes(dat[12:14], 'little')
      self.assertEqual(dat[13] & 0xC0, 0)
      return r - 0x4000 if r >= 0x2000 else r

    self.assertEqual(radius(0.0, 5.0), -8192)  # stopped
    self.assertEqual(radius(20.0, 0.0), 8191)  # straight
    self.assertEqual(radius(30.0, 0.01), 8191)  # clamped
    self.assertEqual(radius(30.0, -0.01), -8191)
    self.assertEqual(radius(1.0, 30.0), 10)  # shortest
    self.assertEqual(radius(1.0, 30.0, reverse=True), -10)
    self.assertEqual(radius(20.0, 5.73), round(20.0 / math.radians(5.73)))  # left turn, R about 200 m
    self.assertEqual(radius(20.0, -5.73), -round(20.0 / math.radians(5.73)))

  def test_limits(self):
    dat = adrv_0x51_can_canfd_blended_data(300, True, False, 1000.0, 1e6, -1e6, False)
    self.assertEqual(dat[2], 300 & 0xFF)
    self.assertEqual(int.from_bytes(dat[4:6], 'little', signed=True), 0x7FFF)
    self.assertEqual(int.from_bytes(dat[6:8], 'little', signed=True), -0x8000)
    self.assertEqual(int.from_bytes(dat[8:10], 'little'), 0xFFFF)
    self.assertEqual(dat[18], 0xFF)
    self.assertEqual(adrv_0x51_can_canfd_blended_data(0, True, False, -1.0, 0.0, 0.0, False)[8:10], bytes(2))

  def test_counter_and_crc_sequence(self):
    # the counter comes from the packer, as for the empty frame: +1 per frame, 255 wraps to 0
    CP = palisade_cp(True)
    CAN = CanBus(CP)
    packer = CANPacker(DBC[CP.carFingerprint][Bus.pt])
    CS = FakeCS(GearShifter.drive, 25.0, 1.5, -12.0)
    counters = []
    for _ in range(600):
      addr, dat, bus = hyundaicanfd.create_adrv_0x51_can_canfd_blended(packer, CAN, CS, True)
      self.assertEqual((addr, bus, len(dat)), (0x51, CAN.ACAN, 32))
      self.assertEqual(int.from_bytes(dat[0:2], 'little'), hkg_can_fd_checksum(0x51, None, bytearray(dat)))
      counters.append(dat[2])
    self.assertEqual(counters, [i % 256 for i in range(600)])

  def test_other_cars_keep_the_empty_frame(self):
    # not blended (or no CarState given): byte for byte the frame of the packer, as before
    for car in (CAR.KIA_EV6, CAR.HYUNDAI_IONIQ_5, CAR.HYUNDAI_PALISADE_2023):
      fingerprint = palisade_fingerprint()
      fingerprint[6][0x50] = 16
      CP = CarInterface.get_params(car, fingerprint, [], True, False, False)
      CAN = CanBus(CP)
      p_old, p_new = CANPacker(DBC[CP.carFingerprint][Bus.pt]), CANPacker(DBC[CP.carFingerprint][Bus.pt])
      blended = bool(CP.flags & HyundaiFlags.CAN_CANFD_BLENDED)
      for frame in range(300):
        ref = p_old.make_can_msg("ADRV_0x51", CAN.ACAN, {})
        if blended:
          msgs = hyundaicanfd.create_adrv_messages(p_new, CAN, frame, blended)  # no CarState: old frame
        else:
          msgs = hyundaicanfd.create_adrv_messages(p_new, CAN, frame, blended, FakeCS(speed=10.0), True)
        self.assertEqual(msgs[0], ref)

  def test_car_controller_sends_ego_data(self):
    # end to end: CarState parses ESP12 / WHL_SPD11 / LVR12 / SAS11, the controller sends the filled frame
    CP = palisade_cp(True)
    CP_SP = CarInterface.get_params_sp(CP, CAR.HYUNDAI_PALISADE_2023, palisade_fingerprint(), [], True, False, False)
    CI = CarInterface(CP, CP_SP)
    packer = CANPacker(DBC[CP.carFingerprint][Bus.pt])
    CAN = CanBus(CP)
    gear_d = next(k for k, v in CI.CS.shifter_values.items() if v == 'D')
    kph = 20.0 * 3.6
    msgs = [
      packer.make_can_msg("ESP12", CAN.ECAN, {"YAW_RATE": -2.5}),
      packer.make_can_msg("WHL_SPD11", CAN.ECAN, {"WHL_SPD_FL": kph + 1, "WHL_SPD_FR": kph + 1, "WHL_SPD_RL": kph, "WHL_SPD_RR": kph}),
      packer.make_can_msg("LVR12", CAN.ECAN, {"CF_Lvr_Gear": gear_d}),
      packer.make_can_msg("SAS11", CAN.ECAN, {"SAS_Angle": -15.3}),
    ]
    sent = []
    for i in range(10):
      CI.update([(int(i * 1e7), msgs)])
      CC = structs.CarControl(enabled=True).as_reader()
      _, sends = CI.apply(CC, structs.CarControlSP(), int(i * 1e7))
      sent += [s for s in sends if s[0] == 0x51]
    self.assertEqual(len(sent), 10)
    dat = sent[-1][1]
    self.assertEqual(sent[-1][2], CAN.ACAN)
    self.assertEqual(dat[3], 0x09)
    self.assertEqual(int.from_bytes(dat[4:6], 'little', signed=True), -250)
    self.assertEqual(int.from_bytes(dat[6:8], 'little', signed=True), -153)
    self.assertAlmostEqual(int.from_bytes(dat[8:10], 'little') / 100., 20.0, delta=0.01)
    self.assertEqual(dat[16], 0x02)
    self.assertEqual(int.from_bytes(dat[0:2], 'little'), hkg_can_fd_checksum(0x51, None, bytearray(dat)))

  def test_escc_keeps_the_empty_frame(self):
    # with an ESCC board the car's ADRV is not muted and sends its own 0x51: openpilot keeps the empty frame, byte for byte
    fingerprint = palisade_fingerprint()
    fingerprint[1][ESCC_MSG] = 8
    CP = CarInterface.get_params(CAR.HYUNDAI_PALISADE_2023, fingerprint, [], True, False, False)
    CP_SP = CarInterface.get_params_sp(CP, CAR.HYUNDAI_PALISADE_2023, fingerprint, [], True, False, False)
    self.assertTrue(CP.openpilotLongitudinalControl and CP.flags & HyundaiFlags.CAN_CANFD_BLENDED and CP_SP.flags & HyundaiFlagsSP.ENHANCED_SCC)
    CI = CarInterface(CP, CP_SP)
    CAN = CanBus(CP)
    packer = CANPacker(DBC[CP.carFingerprint][Bus.pt])
    kph = 20.0 * 3.6
    msgs = [
      packer.make_can_msg("ESP12", CAN.ECAN, {"YAW_RATE": -2.5}),
      packer.make_can_msg("WHL_SPD11", CAN.ECAN, {"WHL_SPD_FL": kph, "WHL_SPD_FR": kph, "WHL_SPD_RL": kph, "WHL_SPD_RR": kph}),
      packer.make_can_msg("SAS11", CAN.ECAN, {"SAS_Angle": -15.3}),
    ]
    ref_packer = CANPacker(DBC[CP.carFingerprint][Bus.pt])
    for i in range(300):
      CI.update([(int(i * 1e7), msgs)])
      _, sends = CI.apply(structs.CarControl(enabled=True).as_reader(), structs.CarControlSP(), int(i * 1e7))
      sent = [s for s in sends if s[0] == 0x51]
      self.assertEqual(sent, [ref_packer.make_can_msg("ADRV_0x51", CAN.ACAN, {})])
    self.assertNotEqual(CI.CS.adrv_speed, 0.0)  # the ego data was there; only the ESCC gate kept it out of the frame

  def test_stock_long_sends_no_0x51(self):
    CP = palisade_cp(False)
    CP_SP = CarInterface.get_params_sp(CP, CAR.HYUNDAI_PALISADE_2023, palisade_fingerprint(), [], False, False, False)
    CI = CarInterface(CP, CP_SP)
    for i in range(200):
      CI.update([(int(i * 1e7), [])])
      _, sends = CI.apply(structs.CarControl().as_reader(), structs.CarControlSP(), int(i * 1e7))
      self.assertFalse(any(s[0] == 0x51 for s in sends))
    self.assertEqual((CI.CS.adrv_speed, CI.CS.adrv_yaw_rate), (0.0, 0.0))


if __name__ == "__main__":
  unittest.main()
