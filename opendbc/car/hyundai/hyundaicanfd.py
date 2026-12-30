import math

import numpy as np
from opendbc.car import CanBusBase, structs
from opendbc.car.crc import CRC16_XMODEM
from opendbc.car.hyundai.values import HyundaiFlags
from opendbc.car.hyundai.hyundaican import hyundai_checksum
from opendbc.sunnypilot.car.hyundai.lead_data_ext import LeadData


class CanBus(CanBusBase):
  def __init__(self, CP, fingerprint=None, lka_steering=None) -> None:
    super().__init__(CP, fingerprint)

    if lka_steering is None:
      lka_steering = CP.flags & HyundaiFlags.CANFD_LKA_STEER_MSG.value if CP is not None else False

    # On the CAN-FD platforms, the LKAS camera is on both A-CAN and E-CAN. LKA steering cars
    # have a different harness than the LFA steering variants in order to split
    # a different bus, since the steering is done by different ECUs.
    self._a, self._e = 1, 0
    if lka_steering:
      self._a, self._e = 0, 1

    self._a += self.offset
    self._e += self.offset
    self._cam = 2 + self.offset

  @property
  def ECAN(self):
    return self._e

  @property
  def ACAN(self):
    return self._a

  @property
  def CAM(self):
    return self._cam

def create_steering_messages(packer, CP, CAN, enabled, lat_active, apply_torque, frame, torque_fault, left_lane, right_lane, left_lane_depart, right_lane_depart, lkas_icon, vEgo):
  values = {
    "LKA_OptUsmSta": 2,
    "LKA_SysIndReq": lkas_icon,
    "StrTqReqVal": apply_torque,
    "LKA_SysWrn": 0,
    "ActToiSta": 1 if lat_active else 0,
    "LKA_UsmMod": 0,  # hide LKAS settings
    "LKA_RcgSta": 0,
    "Damping_Gain": 50 if vEgo < 29.0576 else 85,  # can potentially tuned for better perf [3, 200]
  }

  ret = []
  if CP.flags & HyundaiFlags.CANFD_LKA_STEER_MSG:
    lkas_msg = "LKAS_ALT" if CP.flags & HyundaiFlags.CANFD_LKA_STEER_MSG_ALT else "LKAS"
    if CP.openpilotLongitudinalControl:
      if CP.flags & HyundaiFlags.CAN_CANFD_BLENDED:
        ret.append(create_lkas11_can_canfd_blended(packer, CAN, frame, apply_torque, lat_active,
                                                  torque_fault, enabled,
                                                  left_lane, right_lane,
                                                  left_lane_depart, right_lane_depart, vEgo))
      else:
        ret.append(packer.make_can_msg("LFA", CAN.ECAN, values))
    ret.append(packer.make_can_msg(lkas_msg, CAN.ACAN, values))
  else:
    ret.append(packer.make_can_msg("LFA", CAN.ECAN, values))

  return ret


def create_suppress_lfa(packer, CAN, lfa_block_msg, lka_steering_alt):
  suppress_msg = "CAM_0x362" if lka_steering_alt else "CAM_0x2a4"
  msg_bytes = 32 if lka_steering_alt else 24

  values = {f"BYTE{i}": lfa_block_msg[f"BYTE{i}"] for i in range(3, msg_bytes) if i != 7}
  values["COUNTER"] = lfa_block_msg["COUNTER"]
  values["SET_ME_0"] = 0
  values["SET_ME_0_2"] = 0
  values["LEFT_LANE_LINE"] = 0
  values["RIGHT_LANE_LINE"] = 0
  return packer.make_can_msg(suppress_msg, CAN.ACAN, values)

def create_lkas11_can_canfd_blended(packer, CAN, frame, apply_steer, steer_req,
                                   torque_fault, enabled,
                                   left_lane, right_lane,
                                   left_lane_depart, right_lane_depart, vEgo):

  values = {
    "CF_Lkas_LdwsLHWarning": left_lane_depart,
    "CF_Lkas_LdwsRHWarning": right_lane_depart,
    "CR_Lkas_StrToqReq": apply_steer,
    "CF_Lkas_ActToi": steer_req,
    "CF_Lkas_ToiFlt": torque_fault,  # seems to allow actuation on CR_Lkas_StrToqReq
    "CF_Lkas_MsgCount": frame % 0xF,
    "CF_Lkas_FcwOpt_USM": 2 if enabled else 1,
    "CF_Lkas_LdwsActivemode": int(left_lane) + (int(right_lane) << 1),
    "NEW_SIGNAL_1": 0,
    "NEW_SIGNAL_5": 100 if vEgo < 65 else 133,
  }

  checksum = create_checksum_can_canfd_blended(packer, CAN, "LKAS11", values)
  values["CF_Lkas_Chksum"] = checksum

  return packer.make_can_msg("LKAS11", CAN.ECAN, values)

def create_buttons(packer, CP, CAN, cnt, btn):
  values = {
    "COUNTER": cnt,
    "SET_ME_1": 1,
    "CRUISE_BUTTONS": btn,
  }

  bus = CAN.ECAN if CP.flags & HyundaiFlags.CANFD_LKA_STEER_MSG else CAN.CAM
  return packer.make_can_msg("CRUISE_BUTTONS", bus, values)


def create_acc_cancel(packer, CP, CAN, cruise_info_copy):
  # CAN FD camera-based SCC requires additional signals to be preserved
  # verbatim from the previous SCC_CONTROL frame to avoid checksum or
  # state validation faults. Classic CAN SCC only validates a subset.
  if CP.flags & HyundaiFlags.CANFD_CAMERA_SCC.value:
    values = {s: cruise_info_copy[s] for s in [
      "COUNTER",
      "CHECKSUM",
      "NEW_SIGNAL_1",
      "MainMode_ACC",
      "ACCMode",
      "ZEROS_9",
      "CRUISE_STANDSTILL",
      "ZEROS_5",
      "DISTANCE_SETTING",
      "VSetDis",
    ]}
  else:
    values = {s: cruise_info_copy[s] for s in [
      "COUNTER",
      "CHECKSUM",
      "ACCMode",
      "VSetDis",
      "CRUISE_STANDSTILL",
    ]}
  values.update({
    "ACCMode": 4,
    "aReqRaw": 0.0,
    "aReqValue": 0.0,
  })
  return packer.make_can_msg("SCC_CONTROL", CAN.ECAN, values)

def create_lfahda_cluster(packer, CAN, enabled, lfa_icon, can_canfd_blended):
  hda_icon = "HDA_Icon_State" if can_canfd_blended else "HDA_ICON"
  lfa_icon = "LFA_Icon_State" if can_canfd_blended else "LFA_ICON"

  values = {
    hda_icon: 1 if enabled and not can_canfd_blended else 0,
    lfa_icon: 2 if enabled else 0,
  }

  msg = "LFAHDA_MFC" if can_canfd_blended else "LFAHDA_CLUSTER"
  if can_canfd_blended:
    checksum = create_checksum_can_canfd_blended(packer, CAN, msg, values)
    values["CHECKSUM"] = checksum

  return packer.make_can_msg(msg, CAN.ECAN, values)


def create_acc_control(packer, CAN, enabled, accel_last, accel, stopping, gas_override, set_speed, hud_control,
                       lead_data: LeadData, main_cruise_enabled, tuning):
  jerk = 5
  jn = jerk / 50
  if not enabled or gas_override:
    a_val, a_raw = 0, 0
  else:
    a_raw = accel  # noqa: F841
    a_val = np.clip(accel, accel_last - jn, accel_last + jn)  # noqa: F841

  values = {
    "ACCMode": 0 if not enabled else (2 if gas_override else 1),
    "MainMode_ACC": 1 if main_cruise_enabled else 0,
    "StopReq": 1 if tuning.stopping else 0,
    "aReqValue": tuning.actual_accel,
    "aReqRaw": tuning.actual_accel,
    "VSetDis": set_speed,
    "JerkLowerLimit": tuning.jerk_lower,
    "JerkUpperLimit": tuning.jerk_upper,

    "ACC_ObjDist": int(lead_data.lead_distance),
    "ACC_ObjRelSpd": lead_data.lead_rel_speed,
    "ObjValid": int(not lead_data.lead_visible),
    "SCC_ObjSta": 0 if not (enabled and lead_data.lead_visible) else (1 if gas_override else 2),
    "SET_ME_2": 0x4,
    "SET_ME_3": 0x3,
    "SET_ME_TMP_64": 0x64,
    "DISTANCE_SETTING": hud_control.leadDistanceBars,
  }

  return packer.make_can_msg("SCC_CONTROL", CAN.ECAN, values)


def create_spas_messages(packer, CAN, left_blink, right_blink):
  ret = []

  values = {
  }
  ret.append(packer.make_can_msg("SPAS1", CAN.ECAN, values))

  blink = 0
  if left_blink:
    blink = 3
  elif right_blink:
    blink = 4
  values = {
    "BLINKER_CONTROL": blink,
  }
  ret.append(packer.make_can_msg("SPAS2", CAN.ECAN, values))

  return ret


def create_fca_warning_light(packer, CAN, frame):
  ret = []

  if frame % 2 == 0:
    values = {
      'AEB_SETTING': 0x1,  # show AEB disabled icon
      'SET_ME_2': 0x2,
      'SET_ME_FF': 0xff,
      'SET_ME_FC': 0xfc,
      'SET_ME_9': 0x9,
    }
    ret.append(packer.make_can_msg("ADRV_0x160", CAN.ECAN, values))
  return ret


# ADRV_0x51 on CAN_CANFD_BLENDED cars (2023 Palisade HDA2): the ADAS driving ECU (ADRV) sends the car's motion to
# the front radar on A-CAN at 100 Hz. Under openpilot longitudinal the ADRV is muted and openpilot sends this frame;
# an empty frame leaves the radar blind (no objects in 0x210-0x21F). Layout read from 3.1 M frames of the car's own
# ADRV (stock cruise, 2026-12), little endian:
#   0-1 CRC16, 2 counter, 3 drive state (0x09 forward gear, 0x08 otherwise), 4-5 s16 yaw rate 0.01 deg/s (= ESP12),
#   6-7 s16 steering angle 0.1 deg, 8-9 u16 speed 0.01 m/s, 12-13 14-bit signed path radius in m (+-8191 straight,
#   -8192 stopped), 16 bit 1 ACC engaged and moving (>= 0.3 m/s), 18 bits 0-6 speed in whole m/s, 28 status (0x50
#   mostly when ACC engaged, else 0x10).
#   The ADRV's own target (14, 15, 17, 18 bit 7 - 21 bits 0-4, 22, 24-27) is sent as "no target", as the ADRV sends
#   it when it tracks nothing: openpilot does not replace the ADRV's target selection.
ADRV_0x51_RADIUS_MIN = 10
ADRV_0x51_RADIUS_STRAIGHT = 8191
ADRV_0x51_RADIUS_STOPPED = -8192
ADRV_0x51_ACC_MOVING_SPEED = 30  # 0.01 m/s
# The ADRV smooths the yaw rate behind its path radius (bytes 12-13). A 0.2 s low-pass on ESP12 YAW_RATE came closer to the ADRV's own
# radius in every speed band (stock cruise drives, 2026-12-23; median curvature error in curves: above 8 m/s 4.2e-4 -> 2.4e-4 1/m,
# below 8 m/s 40e-4 -> 13e-4 1/m)
ADRV_0x51_RADIUS_YAW_TAU = 0.2  # s
ADRV_0x51_FORWARD_GEARS = (structs.CarState.GearShifter.drive, structs.CarState.GearShifter.sport,
                           structs.CarState.GearShifter.low, structs.CarState.GearShifter.manumatic)


def _clip_int(x: float, lo: int, hi: int) -> int:
  return max(lo, min(hi, int(round(x))))


def adrv_0x51_can_canfd_blended_data(counter: int, forward_gear: bool, reverse_gear: bool, speed: float,
                                     yaw_rate_deg: float, steer_angle_deg: float, acc_engaged: bool,
                                     radius_yaw_rate_deg: float | None = None) -> bytes:
  # speed in m/s (not signed), yaw rate in deg/s and steering angle in deg, both left-positive as on ESP12 / SAS11
  # radius_yaw_rate_deg: the yaw rate for the path radius only (bytes 12-13), None = yaw_rate_deg; bytes 4-5 always carry yaw_rate_deg
  yaw = _clip_int(yaw_rate_deg * 100., -0x8000, 0x7FFF)
  radius_yaw = yaw if radius_yaw_rate_deg is None else _clip_int(radius_yaw_rate_deg * 100., -0x8000, 0x7FFF)
  steer = _clip_int(steer_angle_deg * 10., -0x8000, 0x7FFF)
  spd = _clip_int(speed * 100., 0, 0xFFFF)

  if spd == 0:
    radius = ADRV_0x51_RADIUS_STOPPED
  elif radius_yaw == 0:
    radius = ADRV_0x51_RADIUS_STRAIGHT
  else:
    r = (-spd if reverse_gear else spd) / 100. / math.radians(radius_yaw / 100.)
    radius = int(math.copysign(min(max(abs(round(r)), ADRV_0x51_RADIUS_MIN), ADRV_0x51_RADIUS_STRAIGHT), r))

  dat = bytearray(32)
  dat[2] = counter & 0xFF
  dat[3] = 0x09 if forward_gear else 0x08
  dat[4:6] = yaw.to_bytes(2, 'little', signed=True)
  dat[6:8] = steer.to_bytes(2, 'little', signed=True)
  dat[8:10] = spd.to_bytes(2, 'little')
  dat[12:14] = (radius & 0x3FFF).to_bytes(2, 'little')
  dat[14] = 0xFF  # no target
  dat[15] = 0xFF  # no target
  dat[16] = 0x02 if acc_engaged and spd >= ADRV_0x51_ACC_MOVING_SPEED else 0x00  # the ADRV clears it at a stop
  dat[18] = 0x80 | min(spd // 100, 0x7F)  # bit 7: lowest bit of the target distance (none = all ones)
  dat[19] = 0xFF  # target distance: none
  dat[20] = 0x03  # target distance (bits 0-1): none; target relative speed (bits 2-7): 0
  dat[21] = 0xE0  # target relative speed (bits 0-4): 0
  dat[22] = 0xFF
  dat[25] = 0x40
  dat[26] = 0x1F
  dat[28] = 0x50 if acc_engaged else 0x10

  crc = hkg_can_fd_checksum(0x51, None, dat)
  dat[0:2] = crc.to_bytes(2, 'little')
  return bytes(dat)


def create_adrv_0x51_can_canfd_blended(packer, CAN, CS, acc_engaged, radius_smoothing=False):
  # the counter comes from the packer, so it runs exactly as the empty frame's did
  counter = packer.make_can_msg("ADRV_0x51", CAN.ACAN, {})[1][2]
  gear = CS.out.gearShifter
  dat = adrv_0x51_can_canfd_blended_data(counter, gear in ADRV_0x51_FORWARD_GEARS, gear == structs.CarState.GearShifter.reverse,
                                         CS.adrv_speed, CS.adrv_yaw_rate, CS.out.steeringAngleDeg, acc_engaged,
                                         CS.adrv_radius_yaw_rate if radius_smoothing else None)
  return 0x51, dat, CAN.ACAN


def create_adrv_messages(packer, CAN, frame, can_canfd_blended, CS=None, acc_engaged=False, radius_smoothing=False):
  # messages needed to car happy after disabling
  # the ADAS Driving ECU to do longitudinal control

  ret = []

  if can_canfd_blended and CS is not None:
    ret.append(create_adrv_0x51_can_canfd_blended(packer, CAN, CS, acc_engaged, radius_smoothing))
  else:
    values = {
    }
    ret.append(packer.make_can_msg("ADRV_0x51", CAN.ACAN, values))

  #ret.extend(create_fca_warning_light(packer, CAN, frame))

  if not can_canfd_blended:
    if frame % 5 == 0:
      values = {
        'SET_ME_1C': 0x1c,
        'SET_ME_FF': 0xff,
        'SET_ME_TMP_F': 0xf,
        'SET_ME_TMP_F_2': 0xf,
      }
      ret.append(packer.make_can_msg("ADRV_0x1ea", CAN.ECAN, values))

      values = {
        'SET_ME_E1': 0xe1,
        'SET_ME_3A': 0x3a,
      }
      ret.append(packer.make_can_msg("ADRV_0x200", CAN.ECAN, values))

    if frame % 20 == 0:
      values = {
        'SET_ME_15': 0x15,
      }
      ret.append(packer.make_can_msg("ADRV_0x345", CAN.ECAN, values))

    if frame % 100 == 0:
      values = {
        'SET_ME_22': 0x22,
        'SET_ME_41': 0x41,
      }
      ret.append(packer.make_can_msg("ADRV_0x1da", CAN.ECAN, values))

  return ret

# RADAR_0x398 byte 5 of the car's own radar: 0x45 | (following-distance bar << 3), bars 1-4 (0x4d, 0x55, 0x5d, 0x65: all four are seen in the car's own frames)
RADAR_0x398_GAP_BASE = 0x45
RADAR_0x398_GAP_DEFAULT = 0x5D  # bar 3, what this emulation sent before it carried the bar (and for a bar outside 1-4)


# The car ahead in a neighbor lane, one slot in 0x399 (left) and one in 0x39a (right): distance in 0.1 m (10 bits, 0 = no car), and with a car
# bits 12-15 and 19 of the slot set, as in the car's own frames
SIDE_CAR_PRESENT = 0xF << 12 | 1 << 19


def side_car_slot(distance: float) -> int:
  raw = _clip_int(distance * 10., 0, 0x3FF)
  return raw | SIDE_CAR_PRESENT if raw else 0


def side_car_frame_values(left: float, right: float, bit_19: bool) -> tuple[dict, dict]:
  # the payload bytes 2-7 of 0x399 (slot at bit 31, bit 17 always set, bit 19 unknown) and 0x39a (slot at bit 16, byte 7 always 0xFF)
  dat_399 = (side_car_slot(left) << 31 | (0x0A if bit_19 else 0x02) << 16).to_bytes(8, 'little')
  dat_39a = (side_car_slot(right) << 16 | 0xFF << 56).to_bytes(8, 'little')
  return {f"BYTE{i}": dat_399[i] for i in range(2, 8)}, {f"BYTE{i}": dat_39a[i] for i in range(2, 8)}


def create_radar_aux_messages(packer, CAN, frame, distance_bars=None, side_cars=None, unit_398=False):
  # distance_bars: the bar (1-4) for the gap field of RADAR_0x398, the same bar as in SCC12 TauGapSet (bar + 5); None or outside 1-4 = bar 3
  # unit_398: byte 6 of RADAR_0x398 as in the car's own frames (0x01: bit 48 set, in most drives; the others have bit 47 instead. This emulation: neither).
  # Only with an object in the cruise frames (the caller's rule: stock_acc_unit_fields)
  ret = []
  gap_byte = RADAR_0x398_GAP_BASE | (distance_bars << 3) if distance_bars in (1, 2, 3, 4) else RADAR_0x398_GAP_DEFAULT
  # side_cars: SideCars (sunnypilot/car/hyundai/stock_acc/side_cars.py) for 0x399 / 0x39a, None = the empty frames
  side_values = {}
  if side_cars is not None and frame % 5 == 0:
    values_399, values_39a = side_car_frame_values(side_cars.left, side_cars.right, side_cars.bit_19)
    side_values = {"RADAR_0x399": values_399, "RADAR_0x39a": values_39a}

  msg_values = [
    ("RADAR_0x363", 2,  {
      "FCA_ESA": 1,
    }),
    ("RADAR_0x398", 5,  {
      "BYTE4": 0x80,
      "BYTE5": gap_byte,
      "BYTE6": 0x01 if unit_398 else 0x00,
    }),
    ("RADAR_0x399", 5,  {
      "BYTE2": 0x02,
    }),
    ("RADAR_0x39a", 5,  {
      "BYTE7": 0xFF,
    }),
    ("RADAR_0x39b", 5,  {
    }),
    ("RADAR_0x39c", 5,  {
      "BYTE5": 0xE0,
      "BYTE6": 0x79,
    }),
    ("RADAR_0x43a", 20, {
      "BYTE2": 0x07,
    }),
  ]

  for addr, freq, values in msg_values:
    if frame % freq == 0:
      values["COUNTER"] = frame % 0xF
      if addr in side_values:
        values = side_values[addr] | {"COUNTER": frame // freq % 0xF}  # the car's own counter: +1 per frame, 0-14
      checksum = create_checksum_can_canfd_blended(packer, CAN, addr, values)
      values["CHECKSUM"] = checksum
      ret.append(packer.make_can_msg(addr, CAN.ECAN, values))

  return ret

def create_checksum_can_canfd_blended(packer, CAN, addr, values):
  dat = packer.make_can_msg(addr, CAN.ECAN, values)[1]
  dat = dat[1:8]
  checksum = hyundai_checksum(dat)

  return checksum

def hkg_can_fd_checksum(address: int, sig, d: bytearray) -> int:
  crc = 0
  for i in range(2, len(d)):
    crc = ((crc << 8) ^ CRC16_XMODEM[(crc >> 8) ^ d[i]]) & 0xFFFF
  crc = ((crc << 8) ^ CRC16_XMODEM[(crc >> 8) ^ ((address >> 0) & 0xFF)]) & 0xFFFF
  crc = ((crc << 8) ^ CRC16_XMODEM[(crc >> 8) ^ ((address >> 8) & 0xFF)]) & 0xFFFF
  if len(d) == 8:
    crc ^= 0x5F29
  elif len(d) == 16:
    crc ^= 0x041D
  elif len(d) == 24:
    crc ^= 0x819D
  elif len(d) == 32:
    crc ^= 0x9F5B
  return crc
