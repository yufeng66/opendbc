"""
fork (pal23sp): the cars in the neighbor lanes for the instrument cluster (param HyundaiClusterSideCars, frames 0x399 / 0x39a), display only:
the encoder against the car's own logged frames, the pick on a synthetic radar frame, the param's flags, and the frames of the car controller with
the feature off (as before it) and on (no other frame changes).
"""
import copy
import math
import unittest
from types import SimpleNamespace
from unittest import mock

from opendbc.can import CANPacker
from opendbc.car.car_helpers import interfaces
from opendbc.car.hyundai.hyundaican import hyundai_checksum
from opendbc.car.hyundai.hyundaicanfd import create_radar_aux_messages
from opendbc.car.hyundai.values import CAR
from opendbc.sunnypilot.car.hyundai.stock_acc import controller
from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import RadarFrame, RadarTrack
from opendbc.sunnypilot.car.hyundai.stock_acc.side_cars import NO_SIDE_CARS, SideCars, pick_side_cars
from opendbc.sunnypilot.car.hyundai.tests.test_stock_like_acc import MS, Sequence, palisade_fingerprint
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP
from opendbc.sunnypilot.car.interfaces import setup_interfaces

LEFT, RIGHT = 0x399, 0x39a
SIDE_FLAGS = HyundaiFlagsSP.CLUSTER_SIDE_CARS | HyundaiFlagsSP.CLUSTER_SIDE_CARS_BIT_19
CAN = SimpleNamespace(ECAN=1)

# the car's own frames, route 000001da: (frame, left distance, right distance, bit 19)
CAR_FRAMES = [
  (LEFT, "47b00a8015780400", 4.3, 0.0, True), (LEFT, "35100a0000000000", 0.0, 0.0, True), (LEFT, "36c00a00a5780400", 33.0, 0.0, True),
  (LEFT, "acd00a80a5780400", 33.1, 0.0, True), (LEFT, "60800a803f780400", 12.7, 0.0, True), (LEFT, "84700a0000000000", 0.0, 0.0, True),
  (RIGHT, "3b00c8f0080000ff", 0.0, 20.0, True), (RIGHT, "62c0c1f1080000ff", 0.0, 44.9, True), (RIGHT, "f5c047f2080000ff", 0.0, 58.3, True),
  (RIGHT, "5f80c7f0080000ff", 0.0, 19.9, False), (RIGHT, "00a00000000000ff", 0.0, 0.0, True), (RIGHT, "c2909ff1080000ff", 0.0, 41.5, True),
]


def params_ci(value, mode="1", alpha_long=True, candidate=CAR.HYUNDAI_PALISADE_2023):
  fp = palisade_fingerprint()
  CarInterface = interfaces[candidate]
  CP = CarInterface.get_params(candidate, fp, [], alpha_long, False, False)
  CP_SP = CarInterface.get_params_sp(CP, candidate, fp, [], alpha_long, False, False)
  params = [{"RadarTracks": "2"}, {"HyundaiStockLikeAcc": mode}] + ([] if value is None else [{"HyundaiClusterSideCars": value}])
  setup_interfaces(CarInterface, CP, CP_SP, params, None, None)
  return CarInterface, CP, CP_SP


def make_ci(value, mode="1"):
  CarInterface, CP, CP_SP = params_ci(value, mode)
  return CarInterface(CP, CP_SP)


def trk(slot, d, y, motion=2, valid=True):
  return RadarTrack(slot=slot, track_id=slot, valid=valid, d_rel=d, y_rel=y, v_rel=0.0, motion_state=motion, lane_flag=0, age=20, state=3,
                    state_raw=3, state_alt=0, track_quality=30)


def empty_frame(addr, frame):
  """the side frames as sent without the feature"""
  dat = bytes([0, frame % 0xF << 4]) + bytes.fromhex("020000000000" if addr == LEFT else "0000000000ff")
  return addr, bytes([hyundai_checksum(dat[1:8])]) + dat[1:], 1


class TestEncoder(unittest.TestCase):
  def setUp(self):
    self.packer = CANPacker("hyundai_palisade_2023_generated")

  def frames(self, frame, side_cars):
    return [(a, bytes(d), b) for a, d, b in create_radar_aux_messages(self.packer, CAN, frame, 3, side_cars)]

  def test_logged_car_frames(self):
    for addr, dat, left, right, bit_19 in CAR_FRAMES:
      with self.subTest(dat=dat):
        dat = bytes.fromhex(dat)
        sent = {a: d for a, d, _ in self.frames((dat[1] >> 4) * 5, SideCars(left, right, bit_19))}
        self.assertEqual(sent[addr].hex(), dat.hex())

  def test_none_is_the_frames_as_before(self):
    for frame in range(300):
      for f in self.frames(frame, None):
        if f[0] in (LEFT, RIGHT):
          self.assertEqual(f, empty_frame(f[0], frame))

  def test_only_the_side_frames_change_and_the_counter(self):
    counters = {LEFT: [], RIGHT: []}
    for frame in range(300):
      off, on = self.frames(frame, None), self.frames(frame, SideCars(12.0, 34.0))
      self.assertEqual([f for f in on if f[0] not in counters], [f for f in off if f[0] not in counters])
      self.assertEqual([f[0] for f in on], [f[0] for f in off])
      for a, d, _ in on:
        if a in counters:
          counters[a].append(d[1] >> 4)
    for c in counters.values():
      self.assertEqual(c, [i % 15 for i in range(60)])


class TestPick(unittest.TestCase):
  def pick(self, *tracks, curvature=0.0):
    got = pick_side_cars(RadarFrame(tracks=tracks), curvature)
    return got.left, got.right

  def test_bands(self):
    self.assertEqual(self.pick(), (0.0, 0.0))
    others = [trk(0, 10.0, 0.5), trk(1, 5.0, 3.0, motion=1), trk(2, 5.0, 3.0, motion=3), trk(3, 5.0, 3.0, motion=4), trk(4, 5.0, 3.0, valid=False),
              trk(5, 8.0, 6.0), trk(6, 8.0, -6.0), trk(7, 85.0, 3.0), trk(8, 5.0, 1.7), trk(9, 5.0, -1.7)]
    self.assertEqual(self.pick(*others), (0.0, 0.0))  # in the path, standing, oncoming, not valid, out of the band, too far
    self.assertEqual(self.pick(*others, trk(10, 30.0, 3.3), trk(11, 22.0, 3.6), trk(12, 41.0, -3.4), trk(13, 60.0, -3.4)), (22.0, 41.0))

  def test_curve(self):
    # left curve, radius 400 m: the path is 3.1 m to the left at 50 m and stays there beyond
    self.assertEqual(self.pick(trk(0, 50.0, 3.1), curvature=1 / 400), (0.0, 0.0))
    self.assertEqual(self.pick(trk(0, 50.0, 6.5), trk(1, 70.0, 0.0), curvature=1 / 400), (50.0, 70.0))

  def test_not_finite_input(self):
    self.assertEqual(self.pick(trk(0, math.nan, 3.0), trk(1, 20.0, math.nan)), (0.0, 0.0))
    self.assertEqual(self.pick(trk(1, 20.0, 3.0), curvature=math.nan), (0.0, 0.0))


class TestParam(unittest.TestCase):
  def test_param_sets_only_the_flags(self):
    for mode in ("1", "3"):
      ref = params_ci(None, mode)[2]
      for value, flags in ((0, 0), (1, HyundaiFlagsSP.CLUSTER_SIDE_CARS), (2, SIDE_FLAGS), ("1", HyundaiFlagsSP.CLUSTER_SIDE_CARS), (b"2", SIDE_FLAGS),
                           ("0", 0), (3, 0), (-1, 0), ("x", 0), (None, 0)):
        with self.subTest(mode=mode, value=value):
          CP_SP = params_ci(value, mode)[2]
          self.assertEqual(CP_SP.flags, ref.flags | flags)
          self.assertEqual(CP_SP.safetyParam, ref.safetyParam)

  def test_needs_the_stock_like_cruise(self):
    for kw in ({"mode": "0"}, {"mode": "1", "alpha_long": False}, {"mode": "1", "candidate": CAR.HYUNDAI_IONIQ_5}):
      with self.subTest(**kw):
        self.assertFalse(params_ci(2, **kw)[2].flags & SIDE_FLAGS)

  def test_bits_free(self):
    for flag in (HyundaiFlagsSP.CLUSTER_SIDE_CARS, HyundaiFlagsSP.CLUSTER_SIDE_CARS_BIT_19):
      self.assertFalse(any(f & flag for f in HyundaiFlagsSP if f is not flag))


class TestCarController(unittest.TestCase):
  def run_ci(self, ci, n=1700, no_radar_from=None, main=True):
    seq, out = Sequence(), []
    for k in range(n):
      packets = seq.packets(k)
      if no_radar_from is not None and k >= no_radar_from:
        packets = [(t, [f for f in frames if not 0x210 <= f[0] <= 0x21f]) for t, frames in packets]
      ci.update(packets)
      ci.CS.main_cruise_enabled = main
      CC, CC_SP = seq.controls(k)
      act, sends = ci.apply(CC, copy.deepcopy(CC_SP), (k + 1) * 10 * MS)
      ci.update_after_send()
      out.append((act.to_dict(), [(a, bytes(d), b) for a, d, b in sends]))
    return out

  def check_other_frames_equal(self, on, off):
    for k, ((act_on, s_on), (act_off, s_off)) in enumerate(zip(on, off, strict=True)):
      self.assertEqual(act_on, act_off, k)
      self.assertEqual([f for f in s_on if f[0] not in (LEFT, RIGHT)], [f for f in s_off if f[0] not in (LEFT, RIGHT)], k)
      self.assertEqual([f[0] for f in s_on], [f[0] for f in s_off], k)

  def test_off_and_on(self):
    for mode in ("1", "3"):
      with self.subTest(mode=mode):
        off, zero, on, two = (self.run_ci(make_ci(v, mode)) for v in (None, "0", "1", "2"))
        self.assertEqual(off, zero)
        n = 0
        for k, (_, sends) in enumerate(off):
          for f in sends:
            if f[0] in (LEFT, RIGHT):
              self.assertEqual(f, empty_frame(f[0], k))
              n += 1
        self.assertEqual(n, 2 * len(off) // 5)
        for run, byte_2 in ((on, 0x02), (two, 0x0A)):
          self.check_other_frames_equal(run, off)  # display only: every other frame and the reported actuators as with the feature off
          # the radar of the sequence: a moving car 70 m ahead, 3.5 m to the left, and one to the right that is not valid
          last = {f[0]: f[1] for _, sends in run for f in sends if f[0] in (LEFT, RIGHT)}
          self.assertEqual(int.from_bytes(last[LEFT], 'little') >> 31 & 0x3FF, 700)
          self.assertEqual(last[LEFT][2] & 0x7F, byte_2)
          self.assertEqual(last[RIGHT][2:], bytes.fromhex("0000000000ff"))

  def side_payloads(self, run, first):
    return {(f[0], f[1][2:].hex()) for _, sends in run[first:] for f in sends if f[0] in (LEFT, RIGHT)}

  def test_empty_without_main_or_radar(self):
    empty = {(LEFT, "020000000000"), (RIGHT, "0000000000ff")}
    self.assertEqual(self.side_payloads(self.run_ci(make_ci("2"), 200, main=False), 0), empty)
    ci = make_ci("2")
    self.assertEqual(self.side_payloads(self.run_ci(ci, 200, no_radar_from=100), 140), empty)  # stale after 0.3 s
    self.assertNotEqual(self.side_payloads(self.run_ci(make_ci("2"), 100), 50), empty)

  def test_software_fault_empties_the_slots(self):
    ci = make_ci("2")
    self.run_ci(ci, 100)
    self.assertNotEqual(ci.CC.stock_acc_side_cars(ci.CS), NO_SIDE_CARS)
    ci.CC.stock_acc.latch_fault("test")
    self.assertEqual(ci.CC.stock_acc_side_cars(ci.CS), NO_SIDE_CARS)

  def test_exception_in_the_pick_is_no_cruise_fault(self):
    off = self.run_ci(make_ci(None), 600)
    ci = make_ci("1")
    with mock.patch.object(controller, "pick_side_cars", side_effect=ValueError("test")):
      on = self.run_ci(ci, 600)
    self.check_other_frames_equal(on, off)
    self.assertFalse(ci.CC.stock_acc.faulted)
    self.assertFalse(ci.CC.stock_acc.side_cars_on)


if __name__ == "__main__":
  unittest.main()
