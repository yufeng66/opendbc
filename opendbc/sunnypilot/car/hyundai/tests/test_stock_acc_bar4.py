"""
Bar 4 of the stock-like cruise (HyundaiStockLikeAcc 1 or 3), the car side: the law reads bar 4 as the car's level 4, the cruise frame sends the SCC12
TauGapSet (bits 37-40, 4 bits) as the car's own cruise does, bar + 5 = 6, 7, 8, 9 for bars 1-4, and the emulated radar's 0x398 frame carries the same
bar in its gap field (byte 5 = 0x45 | bar << 3, as the car's own radar sends it): the pair is always (n, n + 5). Bar 4 is sent only while the
stock-like cruise drives (not faulted): else both frames say bar 3.
"""
import copy
import unittest
from types import SimpleNamespace

from opendbc.car import structs
from opendbc.car.hyundai import hyundaican
from opendbc.car.hyundai.hyundaican import hyundai_checksum
from opendbc.car.hyundai.values import HyundaiFlags
from opendbc.car.hyundai.hyundaicanfd import RADAR_0x398_GAP_BASE, RADAR_0x398_GAP_DEFAULT, create_radar_aux_messages
from opendbc.can import CANPacker
from opendbc.can.dbc import DBC
from opendbc.sunnypilot.car.hyundai.lead_data_ext import CanLeadData
from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import Cruise, Ego
from opendbc.sunnypilot.car.hyundai.stock_acc.law import StockLikeLaw, gap_policy, gap_policy_mix
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNED_PARAMS
from opendbc.sunnypilot.car.hyundai.stock_acc.target import Target, TargetSource
from opendbc.sunnypilot.car.hyundai.tests.test_stock_like_acc import MS, Sequence, decode_scc, make_ci, non_scc

LongCtrlState = structs.CarControl.Actuators.LongControlState
MPH = 0.44704
RADAR_GAP_ADDR = 0x398


def controls(bar, engaged=True):
  CC = structs.CarControl()
  CC.enabled = engaged
  CC.longActive = engaged
  CC.latActive = engaged
  CC.actuators.longControlState = LongCtrlState.pid if engaged else LongCtrlState.off
  CC.hudControl.leadDistanceBars = bar
  CC.hudControl.setSpeed = 25.0
  return CC.as_reader(), structs.CarControlSP()


def run_frames(ci, bar, n=60, engaged=True, k0=0):
  """n card steps with the bar as hudControl.leadDistanceBars; every frame sent"""
  seq = Sequence()
  sends = []
  for k in range(k0, k0 + n):
    ci.update(seq.packets(k))
    CC, CC_SP = controls(bar, engaged)
    sends.append(ci.apply(CC, copy.deepcopy(CC_SP), (k + 1) * 10 * MS)[1])
    ci.update_after_send()
  return sends


def radar_gap_frames(sends):
  return [s for step in sends for s in step if s[0] == RADAR_GAP_ADDR]


def scc12_tau_gap(sends):
  return {d["SCC12"]["TauGapSet"] for step in sends if (d := decode_scc(step))}


class TestRadarFrame(unittest.TestCase):
  def gap_byte(self, bars):
    packer = CANPacker("hyundai_palisade_2023_generated")
    frames = [m for f in range(10) for m in create_radar_aux_messages(packer, SimpleNamespace(ECAN=1), f, bars) if m[0] == RADAR_GAP_ADDR]
    self.assertEqual(len(frames), 2)  # 20 Hz at the 100 Hz card step: frames 0 and 5
    return {f[1][5] for f in frames}, frames

  def test_the_gap_field_formula_is_the_cars_own_values(self):
    # 0x4d, 0x55, 0x5d, 0x65 of bars 1-4 in the car's own radar frames (route 0000016d, segments 48-58)
    self.assertEqual([RADAR_0x398_GAP_BASE | b << 3 for b in (1, 2, 3, 4)], [0x4D, 0x55, 0x5D, 0x65])
    self.assertEqual(RADAR_0x398_GAP_DEFAULT, 0x5D)

  def test_the_default_is_bar_3_as_always(self):
    self.assertEqual(self.gap_byte(None)[0], {0x5D})

  def test_each_bar_sets_the_gap_field_alone(self):
    ref = self.gap_byte(None)[1]
    for bars, byte in ((1, 0x4D), (2, 0x55), (3, 0x5D), (4, 0x65)):
      got, frames = self.gap_byte(bars)
      self.assertEqual(got, {byte})
      for a, b in zip(ref, frames, strict=True):
        self.assertEqual(a[1][1:5] + a[1][6:], b[1][1:5] + b[1][6:])  # no other byte moves, except the checksum in byte 0
        self.assertEqual(b[1][0], hyundai_checksum(b[1][1:8]), bars)

  def test_a_bar_outside_1_to_4_is_the_default(self):
    for bars in (0, 5, -1, 255):
      self.assertEqual(self.gap_byte(bars)[0], {0x5D})


# What hyundaican sent before the 4-bit field (HEAD 54461dad6), for the inputs of blended_frames()/classic_frames() below: the blended SCC12 0x421 at
# bars 1-3 (bar 4 was sent as 3), and the classic SCC11 0x420, SCC12 0x421 and SCC14 0x389 at bars 1-4 of a classic CAN Hyundai (no change expected).
OLD_BLENDED_SCC12 = {1: "a7704a19208c0000", 2: "79704a19408c0000", 3: "33704a19608c0000", 4: "33704a19608c0000"}
CLASSIC_FRAMES = {
  1: {0x420: "514649c894526900", 0x421: "00200027e4841105", 0x389: "00a0280001080004"},
  2: {0x420: "514651c894526900", 0x421: "00200027e4841105", 0x389: "00a0280001080004"},
  3: {0x420: "514659c894526900", 0x421: "00200027e4841105", 0x389: "00a0280001080004"},
  4: {0x420: "514661c894526900", 0x421: "00200027e4841105", 0x389: "00a0280001080004"},
}
# The whole blended SCC12 0x421 frame at bars 1-4 in the three states, for the inputs of blended_frames() below (counter 7, objects distance 33.3 m, set
# speed 70, no stop request): engaged (ACCMode 1, ACCMode_Inactive 0), idle with the main switch on (ACCMode 0, Inactive 1, the set speed still shown) and
# main off (MainMode_ACC 0, VSetDis 0). Read by hand against the DBC: byte 3 = 0x19 / 0x49 / 0x41 (bit 27 MainMode_ACC, bits 28-29 ACCMode, bit 30
# ACCMode_Inactive, bits 24-26 the objects distance's high bits), byte 4 bits 5-7 and byte 5 bit 0 the TauGapSet, VSetDis from bit 41, byte 0 the checksum.
GOLDEN_SCC12 = {
  (True, True): {1: "4c704a19c08c0000", 2: "06704a19e08c0000", 3: "62704a19008d0000", 4: "28704a19208d0000"},
  (False, True): {1: "3d704a49c08c0000", 2: "77704a49e08c0000", 3: "13704a49008d0000", 4: "59704a49208d0000"},
  (False, False): {1: "80704a41c0000000", 2: "ca704a41e0000000", 3: "ae704a4100010000", 4: "e4704a4120010000"},
}
SET_SPEED = 70
NO_TAU_GAP = ~(0xF << 37) & ((1 << 64) - 1)  # every bit of the 8 bytes but the SCC12 following-distance field
NO_TAU_GAP_NO_CHECKSUM = NO_TAU_GAP & ~0xFF


def tuning_args():
  return SimpleNamespace(desired_accel=0.4, actual_accel=0.4, jerk_upper=1.0, jerk_lower=0.5, comfort_band_upper=0.0, comfort_band_lower=0.0,
                         stopping=False)


def blended_frames(bar, enabled=True, main=True):
  CP = SimpleNamespace(flags=HyundaiFlags.CAN_CANFD_BLENDED.value)
  frames = hyundaican.create_acc_commands_can_canfd_blended(
    CANPacker("hyundai_palisade_2023_generated"), enabled, 0.4, 1.0, 7, CanLeadData(4, 33.3, -1.5, True), SimpleNamespace(leadDistanceBars=bar),
    SET_SPEED, False, False, False, CP, main, tuning_args(), SimpleNamespace(ECAN=1), 20.0)
  return {addr: dat for addr, dat, _ in frames}


def classic_frames(bar):
  frames = hyundaican.create_acc_commands(
    CANPacker("hyundai_can_generated"), True, 0.4, 1.0, 5, CanLeadData(4, 33.3, -1.5, True), SimpleNamespace(leadDistanceBars=bar),
    SET_SPEED, False, False, False, SimpleNamespace(flags=0), True, tuning_args())
  return {addr: dat for addr, dat, _ in frames}


def as_int(dat):
  return int.from_bytes(dat, "little")


class TestScc12TauGap(unittest.TestCase):
  """The blended Palisade's SCC12 following-distance field: bits 37-40, the car's own bar + 5 (6, 7, 8, 9 for bars 1-4)"""

  def test_the_dbc_field_is_4_bits_wide(self):
    sig = DBC("hyundai_palisade_2023_generated").name_to_msg["SCC12"].sigs["TauGapSet"]
    self.assertEqual((sig.start_bit, sig.size), (37, 4))

  def test_bars_1_to_4_pack_6_7_8_9_in_bits_37_to_40(self):
    for bar in (1, 2, 3, 4):
      with self.subTest(bar=bar):
        dat = blended_frames(bar)[0x421]
        self.assertEqual((as_int(dat) >> 37) & 0xF, bar + 5)  # read by hand, not by the DBC
        self.assertEqual(dat[4] >> 5, (bar + 5) & 7)  # bits 37-39 of byte 4
        self.assertEqual(dat[5] & 1, (bar + 5) >> 3)  # bit 40 is the low bit of byte 5

  def test_nothing_else_in_the_frame_moves_with_the_bar(self):
    # bytes 1-3 and 6-7, VSetDis from bit 41, and the other bits of bytes 4-5 are the same at every bar; byte 0 is the checksum of bytes 1-7
    ref = as_int(blended_frames(1)[0x421]) & NO_TAU_GAP_NO_CHECKSUM
    for bar in (1, 2, 3, 4):
      dat = blended_frames(bar)[0x421]
      self.assertEqual(as_int(dat) & NO_TAU_GAP_NO_CHECKSUM, ref, bar)
      self.assertEqual((as_int(dat) >> 41) & 0xFF, SET_SPEED, bar)
      self.assertEqual(dat[0], hyundai_checksum(dat[1:8]), bar)
      self.assertEqual(dat[1:4].hex() + dat[6:].hex(), "704a190000", bar)  # the golden: counter, objects distance, modes, stop request

  def test_only_the_field_and_the_checksum_differ_from_the_frames_sent_before(self):
    for bar in (1, 2, 3):
      old = as_int(bytes.fromhex(OLD_BLENDED_SCC12[bar]))
      new = as_int(blended_frames(bar)[0x421])
      self.assertEqual(old & NO_TAU_GAP_NO_CHECKSUM, new & NO_TAU_GAP_NO_CHECKSUM, bar)
      self.assertEqual((old >> 37) & 0xF, bar)  # what was sent
      self.assertEqual((new >> 37) & 0xF, bar + 5)
    # bar 4 was sent as 3
    self.assertEqual((as_int(bytes.fromhex(OLD_BLENDED_SCC12[4])) >> 37) & 0xF, 3)

  def test_the_other_cruise_frames_do_not_move(self):
    # SCC11 0x420 and SCC14 0x389 do not carry the bar: they are the same at every bar
    ref = blended_frames(1)
    for bar in (2, 3, 4):
      got = blended_frames(bar)
      self.assertEqual((got[0x420], got[0x389]), (ref[0x420], ref[0x389]), bar)

  def test_the_bar_is_sent_in_every_state_also_while_idle(self):
    # the car's own cruise sends 0 while idle; openpilot sends the bar + 5 (open point)
    for enabled, main in ((True, True), (False, True), (False, False)):
      for bar in (1, 2, 3, 4):
        self.assertEqual((as_int(blended_frames(bar, enabled, main)[0x421]) >> 37) & 0xF, bar + 5, (enabled, main, bar))

  def test_the_whole_frame_is_golden_when_engaged_idle_and_main_off(self):
    # kills any change of the idle or main-off fields (the set speed shown while idle, MainMode_ACC, ACCMode, ACCMode_Inactive, the checksum)
    for (enabled, main), want in GOLDEN_SCC12.items():
      for bar, hexframe in want.items():
        with self.subTest(enabled=enabled, main=main, bar=bar):
          self.assertEqual(blended_frames(bar, enabled, main)[0x421].hex(), hexframe)

  def test_the_state_fields_are_read_by_hand_in_the_three_states(self):
    for (enabled, main) in GOLDEN_SCC12:
      for bar in (1, 2, 3, 4):
        x = as_int(bytes.fromhex(GOLDEN_SCC12[(enabled, main)][bar]))
        got = blended_frames(bar, enabled, main)[0x421]
        self.assertEqual(got.hex(), GOLDEN_SCC12[(enabled, main)][bar])
        self.assertEqual((x >> 27) & 1, int(main))                      # MainMode_ACC
        self.assertEqual((x >> 28) & 3, 1 if enabled else 0)            # ACCMode
        self.assertEqual((x >> 30) & 1, 0 if enabled else 1)            # ACCMode_Inactive
        self.assertEqual((x >> 41) & 0xFF, SET_SPEED if main else 0)    # VSetDis (also while idle: the set speed stays on the cluster)
        self.assertEqual((x >> 37) & 0xF, bar + 5)                      # TauGapSet in every state
        self.assertEqual((x >> 49) & 1, 0)                              # StopReq

  def test_a_bar_outside_1_to_4_keeps_the_old_values(self):
    self.assertEqual(hyundaican.blended_scc12_tau_gap(0), 0)
    for bar in (5, 7, 255):
      self.assertEqual(hyundaican.blended_scc12_tau_gap(bar), 3)
      self.assertEqual((as_int(blended_frames(bar)[0x421]) >> 37) & 0xF, 3)
    self.assertEqual((as_int(blended_frames(0)[0x421]) >> 37) & 0xF, 0)

  def test_a_classic_can_hyundai_sends_the_same_bytes_as_before(self):
    # the classic cars do not use the blended path or its DBC: SCC11 (the bar in bits 19-21 of its own 3-bit field), SCC12 and SCC14, byte for byte
    for bar, want in CLASSIC_FRAMES.items():
      with self.subTest(bar=bar):
        got = classic_frames(bar)
        self.assertEqual({addr: dat.hex() for addr, dat in got.items()}, want)
        self.assertEqual((as_int(got[0x420]) >> 19) & 7, bar)

  def test_the_classic_dbc_field_is_still_3_bits(self):
    sig = DBC("hyundai_can_generated").name_to_msg["SCC11"].sigs["TauGapSet"]
    self.assertEqual((sig.start_bit, sig.size), (19, 3))


class TestCarController(unittest.TestCase):
  def test_bar_4_goes_to_the_radar_frame_and_scc12_sends_9(self):
    ci = make_ci(stock_like=True)
    sends = run_frames(ci, 4)
    gap = radar_gap_frames(sends)
    self.assertGreaterEqual(len(gap), 10)
    self.assertEqual({f[1][5] for f in gap}, {0x65})
    for f in gap:
      self.assertEqual(f[1][0], hyundai_checksum(f[1][1:8]))
    self.assertEqual(scc12_tau_gap(sends), {9})  # the literal: the car's own bar + 5

  def test_bars_1_to_3_go_to_the_radar_frame_as_they_are_and_scc12_sends_bar_plus_5(self):
    for bar, byte in ((1, 0x4D), (2, 0x55), (3, 0x5D)):
      with self.subTest(bar=bar):
        sends = run_frames(make_ci(stock_like=True), bar)
        gap = radar_gap_frames(sends)
        self.assertGreaterEqual(len(gap), 10)
        self.assertEqual({f[1][5] for f in gap}, {byte})
        self.assertEqual(scc12_tau_gap(sends), {bar + 5})

  def test_the_pair_is_always_n_and_n_plus_5(self):
    # every controller (stock-like cruise on, off = openpilot's own long, faulted), engaged and idle, bars 1-4: the radar's byte 5 decoded by hand and
    # the SCC12 field are one bar plus 5; bar 4 is sent only by the stock-like cruise that is not faulted (else 3)
    for stock_like in (True, False):
      for faulted in (False, True):
        for engaged in (True, False):
          for bar in (1, 2, 3, 4):
            with self.subTest(stock_like=stock_like, faulted=faulted, engaged=engaged, bar=bar):
              ci = make_ci(stock_like=stock_like)
              if faulted and stock_like:
                ci.CC.stock_acc.latch_fault("test")
              sends = run_frames(ci, bar, n=30, engaged=engaged)
              radar = {(f[1][5] - 0x45) >> 3 for f in radar_gap_frames(sends)}
              want = 4 if bar == 4 and stock_like and not faulted else min(bar, 3)
              self.assertEqual(radar, {want})
              self.assertEqual({f[1][5] & 7 for f in radar_gap_frames(sends)}, {5})  # the other bits of the byte as always: 0x45 | bar << 3
              self.assertEqual(scc12_tau_gap(sends), {want + 5})

  def test_only_the_radar_gap_byte_and_the_cruise_frame_differ_between_bar_3_and_4(self):  # (non_scc drops the cruise frames)
    a, b = make_ci(stock_like=True), make_ci(stock_like=True)
    s3, s4 = run_frames(a, 3), run_frames(b, 4)
    for k, (x, y) in enumerate(zip(s3, s4, strict=True)):
      x, y = non_scc(x), non_scc(y)
      self.assertEqual(len(x), len(y))
      for fx, fy in zip(x, y, strict=True):
        if fx[0] == RADAR_GAP_ADDR:
          self.assertEqual(fx[1][1:5] + fx[1][6:], fy[1][1:5] + fy[1][6:], k)
          self.assertEqual((fx[1][5], fy[1][5]), (0x5D, 0x65))
        else:
          self.assertEqual(fx, fy, k)

  def test_without_the_stock_like_cruise_bar_4_is_bar_3_in_both_frames(self):
    # bar 4 cannot reach the car there (controlsd), but if it did: the same frames as at bar 3, the radar's and SCC12's (bar 3: 8 and 0x5d)
    on_3 = run_frames(make_ci(stock_like=False), 3)
    on_4 = run_frames(make_ci(stock_like=False), 4)
    self.assertEqual({f[1][5] for f in radar_gap_frames(on_4)}, {0x5D})
    self.assertEqual(scc12_tau_gap(on_4), {8})  # the literals: the car's own bar 3 + 5
    for x, y in zip(on_3, on_4, strict=True):
      self.assertEqual(x, y)

  def test_a_faulted_mode_sends_bar_3_in_both_frames_at_bar_4_and_the_bar_at_bars_1_to_3(self):
    for bar, byte in ((1, 0x4D), (3, 0x5D), (4, 0x5D)):
      ci = make_ci(stock_like=True)
      ci.CC.stock_acc.latch_fault("test")
      sends = run_frames(ci, bar)
      self.assertEqual({f[1][5] for f in radar_gap_frames(sends)}, {byte}, bar)
      self.assertEqual(scc12_tau_gap(sends), {min(bar, 3) + 5}, bar)

  def test_bar_4_while_not_engaged_is_sent_too(self):
    # the cluster shows the bar before engagement; the cruise frame reads the same value
    sends = run_frames(make_ci(stock_like=True), 4, engaged=False)
    self.assertEqual({f[1][5] for f in radar_gap_frames(sends)}, {0x65})


def ego(v):
  return Ego(v_ego=v, v_wheels_rear=v, v_cluster_mph=v / MPH)


def cruise(gap):
  return Cruise(enabled=True, long_active=True, main_on=True, gap=gap, set_speed_mph=90.0)


class TestLawAtBar4(unittest.TestCase):
  def test_the_reference_distance_is_the_cars_level_4(self):
    for params in (DEFAULT_PARAMS, TUNED_PARAMS):
      for v in (6.0, 11.0, 15.0, 20.0):
        law = StockLikeLaw(params)
        tgt = Target(True, TargetSource.RADAR, 1, 3.0 * v, 0.0)
        out = None
        for i in range(30):
          out = law.update(i * 0.02, tgt, ego(v), cruise(4))
        # tuned: gap_mix row 4 = 50 % stock 3 + 50 % stock 4 (12-20)
        want = gap_policy(v, 4) if params is DEFAULT_PARAMS else gap_policy_mix(v, 4, TUNED_PARAMS.gap_mix[3], "flat")
        self.assertAlmostEqual(out.ref_distance, want, delta=0.06, msg=(params is DEFAULT_PARAMS, v))
        law3 = StockLikeLaw(params)
        for i in range(30):
          out3 = law3.update(i * 0.02, tgt, ego(v), cruise(3))
        self.assertGreater(out.ref_distance, out3.ref_distance + 1.0)

  def test_bar_4_distance_in_seconds(self):
    # 2.7 s at 25 mph and 3.0 s from 45 mph (the car's own data to 20 m/s; flat in time above)
    self.assertAlmostEqual(gap_policy(25 * MPH, 4) / (25 * MPH), 2.7, delta=0.05)
    self.assertAlmostEqual(gap_policy(45 * MPH, 4) / (45 * MPH), 3.0, delta=0.02)
    self.assertAlmostEqual(gap_policy(30.0, 4) / 30.0, 3.0, delta=0.02)

  def test_a_level_5_is_not_a_level(self):
    law = StockLikeLaw(DEFAULT_PARAMS)
    tgt = Target(True, TargetSource.RADAR, 1, 40.0, 0.0)
    for i in range(10):
      law.update(i * 0.02, tgt, ego(15.0), cruise(4))
    self.assertEqual(law.last_gap, 4)
    law.update(0.5, tgt, ego(15.0), cruise(5))
    self.assertEqual(law.last_gap, 4)  # a level outside 1-4 keeps the last valid one


if __name__ == "__main__":
  unittest.main()
