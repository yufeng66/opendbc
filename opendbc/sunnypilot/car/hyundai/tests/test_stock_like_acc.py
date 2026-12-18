"""
Tests of the stock-like cruise scaffold (opendbc/sunnypilot/car/hyundai/stock_acc/).
"""
import copy
import math
import os
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import numpy as np

from opendbc.can import CANPacker, CANParser
from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.car_helpers import interfaces
from opendbc.can.dbc import DBC
from opendbc.car.hyundai.radar_interface import RadarInterface
from opendbc.car.hyundai.values import CAR, CarControllerParams, HyundaiFlags
from opendbc.sunnypilot.car.hyundai.escc import ESCC_MSG
from opendbc.sunnypilot.car.hyundai.stock_acc import stock_like_acc_allowed, stock_like_acc_enabled
from opendbc.sunnypilot.car.hyundai.stock_acc.controller import StockLikeAcc, update_stock_like_acc_inputs
from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import CAMERA_DBC, CAMERA_DIST_OFFSET, CAMERA_DIST_SCALE, CAMERA_LAT_SCALE, \
                                                           CAMERA_VREL_OFFSET, CAMERA_VREL_SCALE, CamFrame, CamObject, Cruise, Ego, \
                                                           RADAR_SIGNALS, RADAR_SNAPSHOTS_PER_UPDATE, RadarFrame, RadarTrack, StockAccInputs
from opendbc.sunnypilot.car.hyundai.stock_acc.law import AccLaw, AccOutput, StockLikeLaw, speed_law
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, StockAccParams
from opendbc.sunnypilot.car.hyundai.stock_acc.shaping import NonFiniteOutput, raw_upper_bound, shape_output
from opendbc.sunnypilot.car.hyundai.stock_acc.target import CAM_INLANE, NO_TARGET, STOCK_TARGET_PARAMS, StockTargetSelector, \
                                                           Target, TargetSelector, TargetSource
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP, RadarType
from opendbc.sunnypilot.car.interfaces import setup_interfaces

PALISADE = CAR.HYUNDAI_PALISADE_2023
RADAR_DBC = "hyundai_radar_210_21f_generated"
LongCtrlState = structs.CarControl.Actuators.LongControlState
MS = 1_000_000  # ns
T0 = 1000 * MS  # CAN times are > 0 (the parsers read a time stamp of 0 as never received)


def palisade_fingerprint(escc: bool = False, radar_frames: bool = True):
  fp = gen_empty_fingerprint()
  if radar_frames:
    fp[0].update(dict.fromkeys(range(0x210, 0x220), 32))  # radar tracks on bus 0
  fp[2][0x50] = 16  # LKAS from the camera: LKA steering
  if escc:
    fp[1][ESCC_MSG] = 8
  return fp


def make_ci(stock_like: bool = True, alpha_long: bool = True, radar_tracks: int = RadarType.FULL_RADAR, escc: bool = False,
            long_tuning: int = 0, candidate=PALISADE, radar_frames: bool = True):
  fp = palisade_fingerprint(escc, radar_frames)
  CarInterface = interfaces[candidate]
  CP = CarInterface.get_params(candidate, fp, [], alpha_long, False, False)
  CP_SP = CarInterface.get_params_sp(CP, candidate, fp, [], alpha_long, False, False)
  params = [{"RadarTracks": str(radar_tracks)}, {"HyundaiLongitudinalTuning": str(long_tuning)},
            {"HyundaiStockLikeAcc": "1" if stock_like else "0"}]
  setup_interfaces(CarInterface, CP, CP_SP, params, None, None)
  return CarInterface(CP, CP_SP)


class RadarCan:
  """Packs complete radar cycles (0x210-0x21F); tracks: {slot: {signal without prefix: value}}."""

  def __init__(self, bus: int = 0):
    self.packer = CANPacker(RADAR_DBC)
    self.bus = bus

  def cycle(self, tracks: dict[int, dict[str, float]]) -> list:
    frames = []
    for i, addr in enumerate(range(0x210, 0x220)):
      values = {}
      for j, prefix in enumerate(("1_", "2_")):
        for k, v in tracks.get(i * 2 + j, {}).items():
          values[prefix + k] = v
      frames.append(self.packer.make_can_msg(f"RADAR_TRACK_{addr:x}", self.bus, values))
    return frames


class CamCan:
  """Packs the car camera's object frames; objects: {slot 0-3: {signal without prefix: raw value}}."""

  def __init__(self, bus: int = 2):
    self.packer = CANPacker(CAMERA_DBC)
    self.bus = bus

  def frames(self, objects: dict[int, dict[str, float]]) -> list:
    out = []
    for m, name in enumerate(("CAM_OBJECTS_180", "CAM_OBJECTS_181")):
      values = {}
      for j, prefix in enumerate(("1_", "2_")):
        for k, v in objects.get(m * 2 + j, {}).items():
          values[prefix + k] = v
      out.append(self.packer.make_can_msg(name, self.bus, values))
    return out


def track(d, y=0.0, v=0.0, state=3, **extra):
  return {"STATE": state, "LONG_DIST": d, "LAT_DIST": y, "REL_SPEED": v, "AGE": 20, "MOTION_STATE": 2, **extra}


class TestCameraDbc(unittest.TestCase):
  def test_real_frames_checksum_and_decode(self):
    # two consecutive real frames of each message (route 000001e7, segment 5): checksum and counter must pass
    samples = {
      0x180: ("16e3f72db5055b224887ff793ce8e11fcc499f23ffd5472288c313c23deed91f",
              "5e8af82db7055b224547ff793ce8e13fcc499f23ffd5472287c313c23deed93f"),
      0x181: ("536cf72321c83b229543722223e5d91f01e9a42341987b2243c675c218c3d11f",
              "3127f82323c83b226503722223e5d93f01e9a42343987b22004675c218c3d13f"),
    }
    parser = CANParser(CAMERA_DBC, [("CAM_OBJECTS_180", 33), ("CAM_OBJECTS_181", 33)], 2)
    for addr, (a, b) in samples.items():
      for i, dat in enumerate((a, b)):
        updated = parser.update([(i * 30 * MS, [(addr, bytes.fromhex(dat), 2)])])
        self.assertTrue(addr in updated)
    self.assertEqual(parser.vl["CAM_OBJECTS_180"]["1_STATUS"], 0x2D)
    self.assertEqual(parser.vl["CAM_OBJECTS_181"]["1_STATUS"], 0x23)

    # packer and parser agree on the HKG CAN-FD checksum, a corrupted frame is rejected
    packer = CANPacker(CAMERA_DBC)
    msg = packer.make_can_msg("CAM_OBJECTS_180", 2, {"COUNTER": 0xFA, "1_STATUS": 0x2D, "1_LONG_DIST_RAW": 600})
    self.assertTrue(0x180 in parser.update([(100 * MS, [msg])]))
    bad = bytearray(packer.make_can_msg("CAM_OBJECTS_180", 2, {"COUNTER": 0xFB, "1_LONG_DIST_RAW": 610})[1])
    bad[10] ^= 0x01
    self.assertNotIn(0x180, parser.update([(130 * MS, [(0x180, bytes(bad), 2)])]))


class TestInputs(unittest.TestCase):
  def setUp(self):
    self.CI = make_ci()
    self.inputs = StockAccInputs(self.CI.CP)
    self.radar = RadarCan()
    self.cam = CamCan()

  def test_radar_cycle_snapshot_and_raw_fields(self):
    tracks = {0: track(42.0, -1.2, -2.5, REL_ACCEL=-0.5, TRACK_QUALITY=90, COAST_AGE=0, RCS=12, REL_LAT_SPEED=0.3, OBJECT_ID=7),
              5: track(80.0, 3.0, 1.0, state=1),  # tentative: kept, not valid
              31: track(15.0, 0.5, -0.2, state=4)}  # coasted: valid
    frames = self.radar.cycle(tracks)
    # first half of the cycle: no snapshot yet
    self.inputs.update([(1000 * MS, frames[:8])])
    self.assertEqual(self.inputs.radar_frame.cycles, 0)
    self.assertTrue(math.isinf(self.inputs.radar_frame.age_s))
    self.inputs.update([(1004 * MS, frames[8:])])
    rf = self.inputs.radar_frame
    self.assertEqual((rf.cycles, rf.t_nanos), (1, 1004 * MS))
    self.assertEqual(rf.age_s, 0.0)
    self.assertEqual(sorted(t.slot for t in rf.tracks), [0, 5, 31])
    self.assertEqual(sorted(t.slot for t in rf.valid_tracks), [0, 31])
    self.assertEqual(rf.n_valid, 2)
    t0 = next(t for t in rf.tracks if t.slot == 0)
    self.assertAlmostEqual(t0.d_rel, 42.0, places=2)
    self.assertAlmostEqual(t0.y_rel, -1.2, places=2)
    self.assertAlmostEqual(t0.v_rel, -2.5, places=2)
    self.assertEqual((t0.track_quality, t0.age, t0.motion_state, t0.state, t0.lane_flag), (90, 20, 2, 3, 0))
    # signals the mode does not decode (RADAR_SIGNALS) stay 0
    self.assertEqual((t0.rel_accel, t0.rel_lat_speed, t0.rcs, t0.object_id), (0.0, 0.0, 0, 0))
    self.assertEqual(set(self.inputs.radar.parser.vl["RADAR_TRACK_210"]), RADAR_SIGNALS)
    self.assertTrue({"CHECKSUM", "COUNTER"} <= RADAR_SIGNALS)

    # age grows with the CAN time of later packets (camera only), not with calls
    self.inputs.update([(1104 * MS, self.cam.frames({}))])
    self.inputs.update([])
    self.assertAlmostEqual(self.inputs.radar_frame.age_s, 0.1, places=9)

  def test_radar_decoding_matches_radar_interface(self):
    RI = RadarInterface(self.CI.CP, self.CI.CP_SP)
    tracks = {2: track(30.0, 1.5, -3.0), 9: track(55.5, -2.25, 4.0, state=4), 17: track(12.0, 0.0, 0.0, state=2)}
    pts = None
    for k in range(3):
      packets = [(T0 + k * 50 * MS, self.radar.cycle(tracks))]
      self.inputs.update(packets)
      rd = RI.update(packets)
      if rd is not None:
        pts = rd.points
    mine = sorted((t.d_rel, t.y_rel, t.v_rel, t.motion_state, t.age) for t in self.inputs.radar_frame.valid_tracks)
    ri = sorted((p.dRel, p.yRel, p.vRel, p.motionState, p.trackAge) for p in pts)
    self.assertEqual(len(mine), 2)
    self.assertEqual(mine, ri)

  def test_radar_frame_lost_in_cycle(self):
    # a frame that did not arrive (lost, or failed its checksum) is no news: its slots keep their last track and id, the
    # distance advanced by REL_SPEED x dt, for at most RADAR_CARRY_CYCLES (2) missed cycles in a row
    def tracks_of(k, frames):
      self.inputs.update([(T0 + k * 50 * MS, frames)])
      return {t.slot: t for t in self.inputs.radar_frame.tracks}

    def corrupt(frames, idx):
      bad = bytearray(frames[idx][1])
      bad[9] ^= 0xFF
      frames[idx] = (frames[idx][0], bytes(bad), frames[idx][2])
      return frames

    t = tracks_of(0, self.radar.cycle({0: track(20.0), 2: track(40.0, v=-4.0), 3: track(55.0)}))
    ids = {s: trk.track_id for s, trk in t.items()}
    # 0x211 (slots 2 and 3) fails its checksum
    t = tracks_of(1, corrupt(self.radar.cycle({0: track(20.0), 2: track(39.8, v=-4.0), 3: track(55.0)}), 1))
    self.assertEqual(sorted(t), [0, 2, 3])
    self.assertEqual({s: trk.track_id for s, trk in t.items()}, ids)
    self.assertEqual((t[2].missed, t[3].missed, t[0].missed), (1, 1, 0))
    self.assertAlmostEqual(t[2].d_rel, 40.0 - 4.0 * 0.05, places=4)
    # 0x211 missing from the cycle (lost on the bus): carried a second time
    t = tracks_of(2, [f for f in self.radar.cycle({0: track(20.0)}) if f[0] != 0x211])
    self.assertEqual((t[2].missed, t[2].track_id), (2, ids[2]))
    self.assertAlmostEqual(t[2].d_rel, 40.0 - 4.0 * 0.10, places=4)
    # it arrives again: the same object (the distance follows the carried one), same id, no longer carried
    t = tracks_of(3, self.radar.cycle({0: track(20.0), 2: track(39.4, v=-4.0), 3: track(55.0)}))
    self.assertEqual((t[2].missed, t[2].track_id, t[3].track_id), (0, ids[2], ids[3]))
    # three missed cycles in a row: the slot is empty from the third on; when it comes back, a new object
    for k in (4, 5, 6):
      t = tracks_of(k, [f for f in self.radar.cycle({0: track(20.0)}) if f[0] != 0x211])
      self.assertEqual(2 in t, k < 6, k)
    t = tracks_of(7, self.radar.cycle({0: track(20.0), 2: track(38.2, v=-4.0)}))
    self.assertNotEqual(t[2].track_id, ids[2])
    self.assertEqual(t[0].track_id, ids[0])
    # a frame that arrived and says the slot is empty: empty at once
    t = tracks_of(8, self.radar.cycle({0: track(20.0)}))
    self.assertEqual(sorted(t), [0])
    # no carry over a gap above TRACK_ID_MAX_GAP_S (every id is new anyway)
    t = tracks_of(9, self.radar.cycle({0: track(20.0), 2: track(30.0)}))
    t = tracks_of(16, [f for f in self.radar.cycle({0: track(20.0)}) if f[0] != 0x211])
    self.assertEqual(sorted(t), [0])

  def test_radar_backlog(self):
    # several cycles in one card step: each gets its own snapshot, up to RADAR_SNAPSHOTS_PER_UPDATE (the newest)
    packets = [(T0, self.radar.cycle({0: track(10.0), 4: track(20.0)})),
               (T0 + 50 * MS, self.radar.cycle({0: track(10.5)})),
               (T0 + 100 * MS, self.radar.cycle({0: track(11.0), 6: track(33.0)}))]
    self.inputs.update(packets)
    rf = self.inputs.radar_frame
    self.assertEqual((rf.cycles, rf.t_nanos), (3, T0 + 100 * MS))
    self.assertEqual(list(self.inputs.radar.cycle_times), [T0, T0 + 50 * MS, T0 + 100 * MS])
    self.assertEqual([(t.slot, round(t.d_rel, 2)) for t in rf.tracks], [(0, 11.0), (6, 33.0)])
    new = self.inputs.new_radar_frames
    self.assertEqual([(f.cycles, f.t_nanos, len(f.tracks)) for f in new], [(1, T0, 2), (2, T0 + 50 * MS, 1), (3, T0 + 100 * MS, 2)])
    self.assertEqual(len({f.tracks[0].track_id for f in new}), 1)  # slot 0 keeps its id through the step
    self.inputs.update([(T0 + 120 * MS, self.cam.frames({}))])
    self.assertEqual(self.inputs.new_radar_frames, [])

    # a long backlog (at start): every cycle counted, the newest 4 decoded
    packets = [(T0 + (150 + 50 * k) * MS, self.radar.cycle({0: track(11.0 + 0.5 * k)})) for k in range(10)]
    self.inputs.update(packets)
    new = self.inputs.new_radar_frames
    self.assertEqual([f.cycles for f in new], [10, 11, 12, 13])
    self.assertEqual(self.inputs.radar_frame.t_nanos, T0 + 600 * MS)

  def test_track_ids_and_lane_flag(self):
    # the id rule of the stock-target study: kept while the slot stays occupied, AGE does not fall by more than 1 and
    # the distance follows d + vRel * dt within 3 m; a gap of more than 0.3 s between cycles starts new ids
    def cycle(k, tracks, dt_ms=50):
      self.inputs.update([(T0 + k * dt_ms * MS, self.radar.cycle(tracks))])
      return {t.slot: t for t in self.inputs.radar_frame.tracks}

    t = cycle(0, {0: track(30.0, v=-10.0, AGE=10, NEW_SIGNAL_4=2), 1: track(50.0, AGE=10), 2: track(60.0, AGE=10, state=1)})
    ids = {s: trk.track_id for s, trk in t.items()}
    self.assertEqual(len(set(ids.values())), 3)
    self.assertEqual((t[0].lane_flag, t[1].lane_flag), (2, 0))
    # slot 0 closes at 10 m/s (0.5 m per cycle: same object), slot 1 jumps by 3.5 m (new object), slot 2 (tentative) keeps
    # its id, the AGE equal or one lower keeps it
    t = cycle(1, {0: track(29.5, v=-10.0, AGE=11), 1: track(53.5, AGE=11), 2: track(60.0, AGE=9, state=3)})
    self.assertEqual(t[0].track_id, ids[0])
    self.assertNotEqual(t[1].track_id, ids[1])
    self.assertEqual(t[2].track_id, ids[2])
    ids = {s: trk.track_id for s, trk in t.items()}
    # AGE falls by 2: new object; slot 1 empty for a cycle, then occupied: new object
    t = cycle(2, {0: track(29.0, v=-10.0, AGE=9), 2: track(60.0, AGE=10)})
    self.assertNotEqual(t[0].track_id, ids[0])
    self.assertEqual(t[2].track_id, ids[2])
    ids = {s: trk.track_id for s, trk in t.items()}
    t = cycle(3, {0: track(28.5, v=-10.0, AGE=10), 1: track(53.5, AGE=12), 2: track(60.0, AGE=11)})
    self.assertEqual((t[0].track_id, t[2].track_id), (ids[0], ids[2]))
    self.assertFalse(t[1].track_id in ids.values())
    ids = {s: trk.track_id for s, trk in t.items()}
    # more than 0.3 s since the last cycle: every id is new
    t = cycle(10, {0: track(28.5, v=0.0, AGE=11), 2: track(60.0, AGE=12)}, dt_ms=50)
    self.assertFalse({t[0].track_id, t[2].track_id} & set(ids.values()))

  def test_camera_objects(self):
    objs = {0: {"STATUS": 0x2D, "AGE": 120, "LONG_DIST_RAW": 600, "LAT_DIST_RAW": -10, "REL_SPEED_RAW": -400, "BYTE_2": 5, "BYTE_3": 6},
            3: {"STATUS": 0x23, "AGE": 3, "LONG_DIST_RAW": 1000, "LAT_DIST_RAW": 40, "REL_SPEED_RAW": 100}}
    frames = self.cam.frames(objs)
    self.inputs.update([(2000 * MS, frames[:1]), (2001 * MS, frames[1:])])
    cf = self.inputs.camera_frame
    self.assertEqual((cf.t_nanos_180, cf.t_nanos_181), (2000 * MS, 2001 * MS))
    self.assertAlmostEqual(cf.age_s, 0.001, places=9)  # the older of the two frames
    self.assertEqual([o.slot for o in cf.objects], [0, 3])
    o0, o3 = cf.objects
    self.assertTrue(o0.in_lane and o0.present)
    self.assertFalse(o3.in_lane)
    self.assertEqual((o0.long_dist_raw, o0.lat_dist_raw, o0.rel_speed_raw, o0.age, o0.byte_2, o0.byte_3), (600, -10, -400, 120, 5, 6))
    self.assertAlmostEqual(o0.d_rel, 600 * 0.05244 - 0.17)
    self.assertAlmostEqual(o0.y_rel, -10 * 0.0941)
    self.assertAlmostEqual(o0.v_rel, -400 * 0.01204 + 2.304)
    self.assertEqual(o3.t_nanos, 2001 * MS)

  def test_parsers_not_in_carstate(self):
    # a camera or radar dropout must not clear canValid: the mode's parsers are not CarState parsers
    names = {cp.dbc_name for cp in self.CI.can_parsers.values()}
    self.assertNotIn(CAMERA_DBC, names)
    self.assertNotIn(RADAR_DBC, names)


class TestShaping(unittest.TestCase):
  P = DEFAULT_PARAMS

  def shape(self, out, long_active=True, gas=False):
    return shape_output(out, self.P, long_active=long_active, gas_pressed=gas)

  def bound(self, stale=False, force_decel=False, planner=0.0):
    return raw_upper_bound(self.P, radar_stale=stale, force_decel=force_decel, planner_accel=planner)

  def test_passthrough_unchanged(self):
    out = AccOutput(-1.234, -0.987, 3.0, 5.0, 0.04, 0.02, True, 2, 33.3)
    shaped, reset = self.shape(out)
    self.assertEqual(shaped, out)
    self.assertFalse(reset)

  def test_accel_limits(self):
    shaped, _ = self.shape(AccOutput(a_req_raw=-9.0, a_req_value=4.0))
    self.assertEqual((shaped.a_req_raw, shaped.a_req_value), (CarControllerParams.ACCEL_MIN, CarControllerParams.ACCEL_MAX))
    self.assertEqual((self.P.accel_min, self.P.accel_max), (-3.5, 2.0))

  def test_zero_and_no_stop_request_when_inactive_or_gas(self):
    out = AccOutput(a_req_raw=1.5, a_req_value=-2.0, jerk_upper=3.0, jerk_lower=5.0, stop_req=True, status=2, ref_distance=20.0)
    for long_active, gas in ((False, False), (True, True), (False, True)):
      shaped, reset = self.shape(out, long_active=long_active, gas=gas)
      self.assertTrue(reset)
      self.assertEqual((shaped.a_req_raw, shaped.a_req_value, shaped.stop_req), (0.0, 0.0, False))
      self.assertEqual((shaped.jerk_upper, shaped.jerk_lower, shaped.status, shaped.ref_distance), (3.0, 5.0, 2, 20.0))
    shaped, reset = self.shape(out)
    self.assertTrue(shaped.stop_req)
    self.assertFalse(reset)

  def test_bounds(self):
    self.assertEqual(self.bound(), 2.0)  # the car's limit
    self.assertEqual(self.bound(stale=True), 0.0)  # no positive request while the radar is stale
    self.assertEqual(self.bound(force_decel=True, planner=-1.0), -1.0)  # not above openpilot's request
    self.assertEqual(self.bound(force_decel=True, planner=1.0), 1.0)
    self.assertEqual(self.bound(stale=True, force_decel=True, planner=0.5), 0.0)
    self.assertEqual(self.bound(force_decel=False, planner=-1.0), 2.0)
    self.assertEqual(self.bound(force_decel=True, planner=-8.0), -3.5)  # never below the car's limit

  def test_jerk_and_comfort_ranges(self):
    shaped, _ = self.shape(AccOutput(jerk_upper=20.0, jerk_lower=-1.0, comfort_upper=3.0, comfort_lower=-0.5))
    self.assertEqual((shaped.jerk_upper, shaped.jerk_lower, shaped.comfort_upper, shaped.comfort_lower), (12.7, 0.0, 1.26, 0.0))

  def test_non_finite(self):
    for bad in (math.nan, math.inf, -math.inf):
      for field in ("a_req_raw", "a_req_value", "jerk_upper", "jerk_lower", "comfort_upper", "comfort_lower", "ref_distance"):
        with self.assertRaises(NonFiniteOutput):
          self.shape(replace(AccOutput(), **{field: bad}))
      with self.assertRaises(NonFiniteOutput):
        self.bound(force_decel=True, planner=bad)
      self.bound(force_decel=False, planner=bad)  # not used: no fault


# *** the target selector ***

def rtrack(tid, d, y=0.0, v=0.0, motion=2, lane=2, q=90, valid=True, slot=None):
  return RadarTrack(slot=tid % 32 if slot is None else slot, track_id=tid, valid=valid, d_rel=d, y_rel=y, v_rel=v, motion_state=motion,
                    lane_flag=lane, age=10, state=3 if valid else 1, state_raw=3 if valid else 1, state_alt=0, track_quality=q,
                    coast_age=0, rcs=0, rel_accel=0.0, rel_lat_speed=0.0, object_id=0)


def cam_obj(d, y=0.0, v=0.0, status=0x23, slot=1):
  return CamObject(slot=slot, t_nanos=1, status=status, age=10, d_rel=d, y_rel=y, v_rel=v, long_dist_raw=0, lat_dist_raw=0,
                   rel_speed_raw=0, byte_2=0, byte_3=0)


class SelectorRun:
  """Feeds StockTargetSelector one radar cycle (50 ms) per call."""

  def __init__(self, params=None):
    self.sel = StockTargetSelector(params)
    self.k = 0

  def step(self, tracks, v=20.0, yaw_deg=0.0, cam=()):
    self.k += 1
    t_nanos = T0 + self.k * 50 * MS
    return self.sel.update(t_nanos * 1e-9, RadarFrame(t_nanos=t_nanos, tracks=tuple(tracks)), CamFrame(objects=tuple(cam)),
                           Ego(v_ego=v, yaw_rate_deg=yaw_deg), Cruise())

  def run(self, n, tracks, **kw):
    return [self.step(tracks, **kw) for _ in range(n)]


P = STOCK_TARGET_PARAMS


class TestStockTargetSelector(unittest.TestCase):
  def test_parameter_block(self):
    self.assertEqual(P, dict(YAW_TAU=0.3, W_IN=1.6, W_OUT=1.8, W_D_OUT=0.006, T_IN=0.25, T_OUT=0.15, D_TAKE=120.0, D_KEEP=130.0,
                             V_STAND=15.0, Q_STAND=80, Q_TAKE=40, CAM_DD=3.0, CAM_DDR=0.15, CAM_DY=1.5, CAM_DV=2.5,
                             D_ARC=50.0, CIL_DMAX=40.0, CIL_BEND=1.0, CIL_DY=1.5, RS_T=1.0, RS_DD=3.0, RS_DY=1.0, RS_DV=1.5, RS_BORN=1.0,
                             RS_VMOV=3.0))
    self.assertEqual(CAM_INLANE, 0x2D)

  def test_entry_after_t_in_and_raw_values(self):
    r = SelectorRun()
    out = r.run(5, [rtrack(7, 40.0, 0.2, -1.5)])
    self.assertEqual([o.present for o in out], [False] * 4 + [True])  # 5 cycles = 0.25 s inside
    self.assertEqual(out[-1], Target(True, TargetSource.RADAR, 7, 40.0, -1.5))  # the track's raw values
    self.assertEqual(r.step([rtrack(7, 39.9, 0.2, -1.4)]), Target(True, TargetSource.RADAR, 7, 39.9, -1.4))

  def test_lane_window_hysteresis(self):
    r = SelectorRun()
    r.run(5, [rtrack(1, 10.0, 0.0)])
    # between W_IN and W_OUT: the target stays, a new object at the same offset never enters
    out = r.run(20, [rtrack(1, 10.0, 1.7), rtrack(2, 8.0, 1.7)])
    self.assertTrue(all(o.track_id == 1 for o in out))
    # beyond W_OUT + W_D_OUT * d (1.86 m at 10 m): leaves after T_OUT (3 cycles)
    out = r.run(3, [rtrack(1, 10.0, 1.9)])
    self.assertEqual([o.present for o in out], [True, True, False])
    # back inside W_IN: enters again after T_IN; the radar lane flag is needed again for the take
    out = r.run(5, [rtrack(1, 10.0, 0.0, lane=0)])
    self.assertFalse(any(o.present for o in out))
    self.assertTrue(r.step([rtrack(1, 10.0, 0.0, lane=2)]).present)

  def test_leave_window_grows_with_distance(self):
    r = SelectorRun()
    r.run(5, [rtrack(1, 100.0, 0.0)])
    out = r.run(10, [rtrack(1, 100.0, 2.3)])  # window 1.8 + 0.006 * 100 = 2.4 m
    self.assertTrue(all(o.present for o in out))
    out = r.run(3, [rtrack(1, 100.0, 2.5)])
    self.assertEqual([o.present for o in out], [True, True, False])

  def test_path_follows_the_yaw_rate(self):
    # left turn: 5 deg/s at 20 m/s; at 40 m the arc is 3.49 m to the left
    curv = math.radians(5.0) / 20.0
    y_arc = curv * 40.0 ** 2 / 2
    r = SelectorRun()
    out = r.run(60, [rtrack(1, 40.0, 0.0), rtrack(2, 40.0, y_arc)], yaw_deg=5.0)
    self.assertEqual(out[-1].track_id, 2)
    self.assertAlmostEqual(r.sel.yaw_f, math.radians(5.0), places=4)  # low-pass settled

    # the yaw low-pass: tau 0.3 s on the cycle time
    r = SelectorRun()
    r.step([], yaw_deg=10.0)
    self.assertAlmostEqual(r.sel.yaw_f, math.radians(10.0) * 0.05 / 0.35)

  def test_take_conditions(self):
    # radar lane flag, D_TAKE
    for tracks, expect in (([rtrack(1, 40.0, lane=1)], False), ([rtrack(1, 120.5)], False), ([rtrack(1, 119.5)], True)):
      with self.subTest(tracks=tracks):
        self.assertEqual(SelectorRun().run(10, tracks)[-1].present, expect)

    # the target is kept beyond D_TAKE up to D_KEEP and without the lane flag
    r = SelectorRun()
    r.run(5, [rtrack(1, 110.0)])
    self.assertTrue(r.step([rtrack(1, 129.0, lane=0)]).present)
    self.assertFalse(r.step([rtrack(1, 131.0, lane=0)]).present)
    self.assertFalse(r.step([rtrack(1, 129.0)]).present)  # not taken again beyond D_TAKE

  def test_quality_and_camera_confirmation(self):
    d, y, v = 40.0, 0.5, -2.0
    cases = (
      ("quality", dict(q=40), [], True),
      ("low quality, no camera", dict(q=39), [], False),
      ("low quality, camera", dict(q=10), [cam_obj(d + 5.9, y + 1.4, v + 2.4)], True),  # max(3 m, 15 % of 40 m) = 6 m
      ("camera too far", dict(q=10), [cam_obj(d + 6.1, y, v)], False),
      ("camera beside", dict(q=10), [cam_obj(d, y + 1.6, v)], False),
      ("camera speed", dict(q=10), [cam_obj(d, y, v - 2.6)], False),
      ("camera 3 m near", dict(q=10), [cam_obj(10.0 - 2.9, y, v)], True),
    )
    for name, kw, cam, expect in cases:
      with self.subTest(name):
        dist = 10.0 if name == "camera 3 m near" else d
        self.assertEqual(SelectorRun().run(6, [rtrack(1, dist, y, v, **kw)], cam=cam)[-1].present, expect)

    # the current target needs no quality and no camera
    r = SelectorRun()
    r.run(5, [rtrack(1, d, q=90)])
    self.assertTrue(r.step([rtrack(1, d, q=0)]).present)

  def test_standing_objects(self):
    confirm = [cam_obj(30.0)]
    cases = (
      ("slow, stationary, quality, camera", dict(motion=1, q=80), 15.0, confirm, True),
      ("ego above V_STAND", dict(motion=1, q=90), 15.1, confirm, False),
      ("no camera", dict(motion=1, q=90), 5.0, [], False),
      ("quality below Q_STAND", dict(motion=1, q=79), 5.0, confirm, False),
      ("motion unknown", dict(motion=0, q=90), 5.0, confirm, False),
      ("stopped (motion 3)", dict(motion=3, q=90), 5.0, confirm, False),
    )
    for name, kw, v, cam, expect in cases:
      with self.subTest(name):
        self.assertEqual(SelectorRun().run(6, [rtrack(1, 30.0, **kw)], v=v, cam=cam)[-1].present, expect)

    # a standing target is held while the ego is slow, dropped above V_STAND
    r = SelectorRun()
    r.run(6, [rtrack(1, 30.0, motion=1)], v=10.0, cam=confirm)
    self.assertTrue(r.step([rtrack(1, 30.0, motion=1)], v=15.0).present)
    self.assertFalse(r.step([rtrack(1, 30.0, motion=1)], v=15.1).present)

    # an object once classed moving is a moving object: no speed limit, no camera needed
    r = SelectorRun()
    r.step([rtrack(1, 30.0, y=5.0, motion=2)], v=25.0)
    out = r.run(6, [rtrack(1, 30.0, motion=1)], v=25.0)
    self.assertTrue(out[-1].present)

  def test_nearest_and_order(self):
    r = SelectorRun()
    out = r.run(5, [rtrack(1, 50.0), rtrack(2, 30.0)])
    self.assertEqual(out[-1].track_id, 2)
    # a nearer object takes over once it is in the path
    out = r.run(5, [rtrack(1, 50.0), rtrack(2, 30.0), rtrack(3, 20.0, y=0.5)])
    self.assertEqual([o.track_id for o in out], [2, 2, 2, 2, 3])
    # equal distance: the first in slot order
    self.assertEqual(SelectorRun().run(5, [rtrack(4, 25.0), rtrack(5, 25.0, 0.3)])[-1].track_id, 4)
    self.assertEqual(SelectorRun().run(5, [rtrack(5, 25.0, 0.3), rtrack(4, 25.0)])[-1].track_id, 5)

  def test_invalid_and_lost_tracks(self):
    r = SelectorRun()
    out = r.run(6, [rtrack(1, 30.0, valid=False)])
    self.assertFalse(out[-1].present)
    r.run(5, [rtrack(1, 30.0)])
    self.assertTrue(r.step([rtrack(1, 30.0)]).present)
    # the target absent for a cycle (no valid track with its id; here: not valid): as in the reference its object is deleted
    # at once, the carry-over window opens (no target, the target stays current), and the track's return at its predicted
    # place is a carry-over: the target again at once, as a new object
    self.assertEqual(r.step([rtrack(1, 30.0, valid=False)]), NO_TARGET)
    self.assertEqual((list(r.sel.objs), r.sel.target, r.sel.lost[:2]), ([], 1, ((T0 + (r.k - 1) * 50 * MS) * 1e-9, 30.0)))
    self.assertTrue(r.step([rtrack(1, 30.0)]).present)
    self.assertEqual((r.sel.objs[1].born, r.sel.lost), ((T0 + r.k * 50 * MS) * 1e-9, None))
    # absent beyond the window (RS_T, 1 s): the target is gone; the track must enter the path again
    r.run(21, [])
    self.assertEqual((r.sel.objs, r.sel.target, r.sel.lost), ({}, None, None))
    out = r.run(5, [rtrack(1, 30.0)])
    self.assertEqual([o.present for o in out], [False] * 4 + [True])
    # a target dropped by the rule (here: out of the path) is no longer the current target, also when it is absent next
    r = SelectorRun()
    r.run(6, [rtrack(1, 30.0)])
    self.assertTrue(r.step([rtrack(1, 30.0)]).present)
    out = r.run(3, [rtrack(1, 30.0, y=4.0)])  # leaves after T_OUT (0.15 s: 3 cycles at 0.05 s)
    self.assertFalse(out[-1].present)
    self.assertIsNone(r.sel.target)
    self.assertEqual(r.step([]), NO_TARGET)
    self.assertEqual((r.sel.target, r.sel.lost), (None, None))

  def test_arc_stops_bending_at_d_arc(self):
    # left turn 5 deg/s at 20 m/s: at 80 m the full arc lies 13.96 m left, the arc bent up to D_ARC = 50 m only 5.45 m
    curv = math.radians(5.0) / 20.0
    y_cut, y_full = curv * 50.0 ** 2 / 2, curv * 80.0 ** 2 / 2
    for params, expect in ((None, 2), ({"D_ARC": 1e9}, 3)):
      with self.subTest(params=params):
        r = SelectorRun(params)
        out = r.run(60, [rtrack(2, 80.0, y_cut), rtrack(3, 80.0, y_full)], yaw_deg=5.0)
        self.assertEqual(out[-1].track_id, expect)
    # nearer than D_ARC the full arc (40 m: test_path_follows_the_yaw_rate); exactly at D_ARC the same either way
    self.assertEqual(SelectorRun().run(60, [rtrack(2, 50.0, y_cut)], yaw_deg=5.0)[-1].track_id, 2)

  def test_camera_in_lane_object_in_curves(self):
    # left turn 5 deg/s at 20 m/s: at 30 m the arc bends 1.96 m (>= CIL_BEND). The radar object lies 2.0 m off the arc, out
    # of the lane window (W_IN 1.6 m); the car camera's in-lane object (status 0x2d) on it puts it in the path after T_IN
    curv = math.radians(5.0) / 20.0

    def arc(d):
      return curv * min(d, 50.0) ** 2 / 2

    def run(d=30.0, status=0x2D, yaw=5.0, dy_cam=0.0, params=None):
      y = arc(d) * yaw / 5.0 + 2.0
      r = SelectorRun(params)
      r.run(40, [rtrack(1, d, y)], yaw_deg=yaw)  # the low-pass settles; no camera
      return r.run(6, [rtrack(1, d, y)], yaw_deg=yaw, cam=[cam_obj(d, y + dy_cam, status=status, slot=0)])

    self.assertEqual([o.present for o in run()], [False] * 4 + [True] * 2)  # after T_IN (5 cycles) of matching
    cases = (
      ("not the in-lane status", dict(status=0x23)),
      ("at CIL_DMAX", dict(d=40.0)),
      ("straight road (bend < CIL_BEND)", dict(yaw=0.0)),
      ("bend 0.96 m < CIL_BEND", dict(d=21.0)),
      ("camera beyond CIL_DY", dict(dy_cam=1.55)),
      ("rule off", dict(params={"CIL_DMAX": 0.0})),
    )
    for name, kw in cases:
      with self.subTest(name):
        self.assertFalse(any(o.present for o in run(**kw)))
    self.assertTrue(run(d=39.9)[-1].present)
    self.assertTrue(run(d=22.0)[-1].present)  # bend 1.06 m
    self.assertTrue(run(dy_cam=1.45)[-1].present)
    # the in-lane status counts in any camera slot (the reference does not check the slot)
    r = SelectorRun()
    y = arc(30.0) + 2.0
    r.run(40, [rtrack(1, 30.0, y)], yaw_deg=5.0)
    self.assertTrue(r.run(5, [rtrack(1, 30.0, y)], yaw_deg=5.0, cam=[cam_obj(30.0, y, status=0x2D, slot=3)])[-1].present)

  def test_carry_over_after_track_restart(self):
    # the target (track 1, moving, closing at 2 m/s) ends; a second track on the same car (track 2, classed stationary, quality
    # 30, 0.5 m beside, started 0.4 s before the loss) goes on. Ego 20 m/s: track 2 is never taken by itself (never moving,
    # above V_STAND)
    def run(born_s=0.4, dd=0.0, dy=0.5, dv=0.0, params=None, gap=0):
      r = SelectorRun(params)
      n_born = round(born_s / 0.05)
      d = 40.0
      out = []
      for k in range(60):
        d -= 2.0 * 0.05
        tracks = [rtrack(1, d, 0.1, -2.0)] if k < 30 else []  # track 1 ends: k = 30 is the first cycle without it
        if k >= 30 - n_born and not 30 <= k < 30 + gap:
          tracks.append(rtrack(2, d + dd, 0.1 + dy, -2.0 + dv, motion=1, q=30))
        out.append(r.step(tracks))
      return r, out

    r, out = run()
    self.assertEqual([o.track_id for o in out[25:30]], [1] * 5)
    self.assertEqual([o.track_id for o in out[30:]], [2] * 30)  # carried in the first cycle without track 1, then kept
    self.assertEqual((r.sel.objs[2].ever_moving, r.sel.objs[2].in_path, r.sel.lost), (True, True, None))
    cases = (
      ("rule off", dict(params={"RS_T": 0.0})),
      ("started more than RS_BORN before the loss", dict(born_s=1.1)),
      ("distance beyond RS_DD of the prediction", dict(dd=3.05)),
      ("lateral beyond RS_DY", dict(dy=1.05)),
      ("speed beyond RS_DV", dict(dv=1.55)),
    )
    for name, kw in cases:
      with self.subTest(name):
        r, out = run(**kw)
        self.assertFalse(any(o.present for o in out[30:]))
    # within the tolerances
    for kw in (dict(born_s=0.95), dict(dd=2.9), dict(dy=0.95), dict(dv=1.45)):
      with self.subTest(kw=kw):
        self.assertTrue(all(o.track_id == 2 for o in run(**kw)[1][30:]))
    # a new track at the predicted place within RS_T after the loss is carried (no target in between, the target stays
    # current); one after RS_T is not, and it is never taken by itself (never moving, above V_STAND)
    r, out = run(born_s=0.0, gap=18)
    self.assertFalse(any(o.present for o in out[30:48]))
    self.assertTrue(all(o.track_id == 2 for o in out[48:]))
    r, out = run(born_s=0.0, gap=21)
    self.assertFalse(any(o.present for o in out[30:]))
    self.assertIsNone(r.sel.target)
    # another object taken in the window closes it: a track at the predicted place that comes later is not carried
    r = SelectorRun()
    d = 40.0
    out = []
    for k in range(40):
      d -= 2.0 * 0.05
      tracks = [rtrack(3, 60.0, 0.2, 0.0)]  # farther, in the path all along
      tracks += [rtrack(1, d, 0.1, -2.0)] if k < 30 else []
      tracks += [rtrack(2, d, 0.6, -2.0, motion=1, q=30)] if k >= 33 else []
      out.append(r.step(tracks))
    self.assertEqual([o.track_id for o in out[25:]], [1] * 5 + [3] * 10)

  @staticmethod
  def carry_run(cands, v=20.0, vl=-20.0, params=None, n=40, lead_y=0.1, yaw_deg=0.0):
    # the target (track 1, moving earlier, lead_y left) closes at vl and its track ends at cycle 20; cands: (track id, first
    # cycle, y or y(k), distance offset to the lead, v_rel, motion) of the carry-over candidates. Ego speed v
    r = SelectorRun(params)
    out = []
    d = 60.0
    for k in range(n):
      d += vl * 0.05
      tracks = [rtrack(1, d, lead_y, vl)] if k < 20 else []
      for tid, k_from, y, dd, vr, motion in cands:
        if k >= k_from:
          tracks.append(rtrack(tid, d + dd, y(k) if callable(y) else y, vr, motion=motion))
      out.append(r.step(tracks, v=v, yaw_deg=yaw_deg))
    return r, out

  def test_carry_over_of_a_track_that_is_not_moving(self):
    # (v2.1) a carry-over track slower than RS_VMOV over ground (here a stopped car, v_rel = -v_ego) with the ego above V_STAND
    # takes the target only if it is in the path by itself from earlier cycles and now inside W_IN
    ids = lambda out: [o.track_id if o.present else None for o in out]  # noqa: E731
    # in the path by itself since cycle 5 (never moving: never taken by itself above V_STAND): carried, inherits "was moving"
    r, out = self.carry_run([(2, 5, 0.6, 0.0, -20.0, 1)])
    self.assertEqual(ids(out[15:]), [1] * 5 + [2] * 20)
    self.assertTrue(r.sel.objs[2].ever_moving)
    # a new track at the loss: not in the path by itself yet. Carried once it is (T_IN later, within RS_T), not at once
    r, out = self.carry_run([(2, 20, 0.6, 0.0, -20.0, 1)])
    self.assertEqual(ids(out[19:]), [1] + [None] * 5 + [2] * 15)
    # ... started 3 cycles before the loss: not yet in the path at the loss, carried 2 cycles later
    r, out = self.carry_run([(2, 17, 0.6, 0.0, -20.0, 1)])
    self.assertEqual(ids(out[19:]), [1, None, None] + [2] * 18)
    # in the path by itself, but at the loss 1.7 m beside the path (beyond W_IN, inside the leave window; within RS_DY of the
    # lead, 1.0 m beside): not carried while there; carried when it comes back inside W_IN within RS_T
    r, out = self.carry_run([(2, 5, lambda k: 1.7 if 18 <= k < 30 else 1.0, 0.0, -20.0, 1)], lead_y=1.0)
    self.assertEqual(r.sel.objs[2].ever_moving, True)
    self.assertEqual(ids(out[19:]), [1] + [None] * 10 + [2] * 10)
    r, out = self.carry_run([(2, 5, lambda k: 1.7 if k >= 18 else 1.0, 0.0, -20.0, 1)], lead_y=1.0)
    self.assertEqual(ids(out[19:]), [1] + [None] * 20)
    # the offset is to the path: in a left curve (1.13 deg/s, the path 0.8 m left at the loss, 40 m) a track 1.7 m left is
    # 0.9 m beside the path and is carried
    r, out = self.carry_run([(2, 5, 1.7, 0.0, -20.0, 1)], lead_y=1.2, yaw_deg=1.13)
    self.assertEqual(ids(out[19:]), [1] + [2] * 20)
    # the rule applies only to tracks slower than RS_VMOV and above V_STAND: a new moving track (5 m/s over ground) and a new
    # stopped track with the ego below V_STAND are carried at once (version 2)
    r, out = self.carry_run([(2, 20, 0.6, 0.0, -15.0, 2)], vl=-15.0)
    self.assertEqual(ids(out[19:]), [1] + [2] * 20)
    r, out = self.carry_run([(2, 20, 0.6, 0.0, -2.9, 1)], v=0.1 + 2.9, vl=-2.9)  # 0.1 m/s over ground, ego 3 m/s
    self.assertEqual(ids(out[19:]), [1] + [2] * 20)
    r, out = self.carry_run([(2, 20, 0.6, 0.0, -14.0, 1)], v=14.0, vl=-14.0)
    self.assertEqual(ids(out[19:]), [1] + [2] * 20)
    r, out = self.carry_run([(2, 20, 0.6, 0.0, -17.1, 1)], vl=-17.1)  # 2.9 m/s over ground: not moving
    self.assertEqual(ids(out[20:21]), [None])
    r, out = self.carry_run([(2, 20, 0.6, 0.0, -16.9, 1)], vl=-16.9)  # 3.1 m/s: moving
    self.assertEqual(ids(out[20:21]), [2])
    # it does not inherit "in the path": only visible where the leave window lies inside the enter window (W_OUT < W_IN, not
    # the stock values; there an object 1.05 m beside the path enters and leaves it in turn). The inherited "in the path" also
    # restarts the leave timer; without it the carried track leaves the path in the same cycle
    params = dict(W_IN=2.0, W_OUT=1.0, W_D_OUT=0.0)
    r, out = self.carry_run([(2, 5, 1.05, 0.0, -20.0, 1)], params=params, n=21)
    self.assertEqual((r.sel.lost, out[20].present, r.sel.objs[2].in_path, r.sel.objs[2].ever_moving), (None, False, False, True))
    r, out = self.carry_run([(2, 5, 1.05, 0.0, -15.0, 2)], params=params, vl=-15.0, n=21)  # a moving track inherits it
    self.assertTrue(out[20].present and out[20].track_id == 2)

  def test_carry_over_to_the_best_match(self):
    # (v2.1) among several carry-over tracks the smallest distance error wins, ties by the smallest lateral error, then input
    # order (version 2: the first in input order)
    ids = lambda out: [o.track_id if o.present else None for o in out]  # noqa: E731
    mov = dict(vl=-15.0)  # moving tracks (5 m/s over ground)
    r, out = self.carry_run([(2, 20, 0.1, 2.0, -15.0, 2), (3, 20, 0.1, 0.5, -15.0, 2)], **mov)
    self.assertEqual(ids(out[19:22]), [1, 3, 3])
    r, out = self.carry_run([(2, 20, 0.9, 1.0, -15.0, 2), (3, 20, 0.4, 1.0, -15.0, 2)], **mov)  # the same distance error
    self.assertEqual(ids(out[20:21]), [3])  # the smaller lateral error
    for first, second in ((2, 3), (3, 2)):  # a full tie: input order
      r, out = self.carry_run([(first, 20, 0.4, 1.0, -15.0, 2), (second, 20, 0.4, 1.0, -15.0, 2)], **mov)
      self.assertEqual(ids(out[20:21]), [first])

  def test_reset(self):
    r = SelectorRun()
    r.run(6, [rtrack(1, 30.0)], yaw_deg=3.0)
    r.sel.reset()
    self.assertEqual((r.sel.objs, r.sel.yaw_f, r.sel.target, r.sel.t_last), ({}, 0.0, None, None))


FIXTURE = os.path.join(os.path.dirname(__file__), "data", "stock_target_parity.npz")
CAN_FIXTURE = os.path.join(os.path.dirname(__file__), "data", "stock_target_can.npz")


class TestTargetFromRawCan(unittest.TestCase):
  """The whole target chain on raw CAN: 10 s of a stock-cruise drive (route 00000120 segment 7 from 43 s: a lead, its
  loss, a new lead), the radar's 0x210-0x21F and the camera's 0x180/0x181 frames as card hands them over, through the
  mode's parsers, the track ids and the selector. The stored targets come from the generator
  (untracked/stockacc_build/make_can_fixture.py), which checked them against the reference model on the same inputs
  (199/199 cycles identical; again with version 2 of the reference on 2026-12-18: the same targets, the file unchanged)
  and against the car unit's own target (189/199 within 1 m, 0.10 s later)."""

  def test_targets_on_every_cycle(self):
    z = np.load(CAN_FIXTURE)
    acc = StockLikeAcc(make_ci().CP)
    got = []
    orig = acc._select

    def rec(radar, ego):
      orig(radar, ego)
      got.append((radar.t_nanos, acc.selector_target))
    acc._select = rec
    # packets in file order; each belongs to one card step, each frame to one packet
    pk = [(int(t), []) for t in z["pk_t"]]
    for f in range(len(z["fr_addr"])):
      pk[int(z["fr_pk"][f])][1].append((int(z["fr_addr"][f]), bytes(z["fr_dat"][f][:int(z["fr_len"][f])]), int(z["fr_bus"][f])))
    packets: list[list] = [[] for _ in range(len(z["step_v"]))]
    for p, step in enumerate(z["pk_step"]):
      packets[int(step)].append(pk[p])
    for step, step_packets in enumerate(packets):
      cs = fake_cs(v=float(z["step_v"][step]), yaw_deg=float(z["step_yaw"][step]))
      acc.update_inputs(step_packets, cs, None)
    self.assertFalse(acc.faulted)
    self.assertEqual(len(got), len(z["tg_t"]))
    for k, (t, tg) in enumerate(got):
      self.assertEqual(t, int(z["tg_t"][k]), k)
      self.assertEqual(tg.present, bool(z["tg_present"][k]), k)
      self.assertEqual((tg.track_id, int(tg.source)), (int(z["tg_id"][k]), int(z["tg_src"][k])), k)
      self.assertEqual((tg.d_rel, tg.v_rel), (float(z["tg_d"][k]), float(z["tg_v"][k])), k)
    ids = [tg.track_id for _, tg in got if tg.present]
    self.assertEqual(len(set(ids)), 2)  # the content of the window: two leads with a gap between them
    self.assertGreater(sum(not tg.present for _, tg in got[10:]), 20)


class TestTargetParity(unittest.TestCase):
  """The in-tree selector against the reference model (stock_target.StockTarget, version 2) on recorded radar cycles: five
  30 s windows of stock-cruise drives (city with camera-confirmed takes, highway, standing objects at low speed, and two
  windows where the version-2 rules act: carry-overs after a track restart and the camera's in-lane object in curves; in
  the windows run fresh, the carry-over changes 100 cycles, the camera in-lane rule 54 and the arc limit 5).
  Fixture and generator: untracked/stockacc_build/make_target_fixture.py. The inputs are the values the reference saw
  (radar float32(raw * scale), camera raw * scale + offset); the target must be identical on every cycle."""

  def test_identical_target_on_every_cycle(self):
    z = np.load(FIXTURE)
    radar_d = (z["r_d"].astype(np.int64) * 0.05).astype(np.float32).astype(np.float64)
    radar_y = (z["r_y"].astype(np.int64) * 0.05).astype(np.float32).astype(np.float64)
    radar_v = (z["r_vr"].astype(np.int64) * 0.01).astype(np.float32).astype(np.float64)
    r_off, c_off = z["r_off"], z["c_off"]
    starts = set(z["w_start"].tolist())
    sel = StockTargetSelector()
    n = len(z["tc"])
    n_target = n_changes = 0
    prev = None
    for i in range(n):
      if i in starts:
        sel.reset()
        prev = None
      tracks = tuple(RadarTrack(slot=int(z["r_slot"][k]), track_id=int(z["r_tid"][k]), valid=True, d_rel=float(radar_d[k]),
                                y_rel=float(radar_y[k]), v_rel=float(radar_v[k]), motion_state=int(z["r_mo"][k]),
                                lane_flag=int(z["r_ns4"][k]), age=0, state=3, state_raw=3, state_alt=0,
                                track_quality=int(z["r_q"][k]), coast_age=0, rcs=0, rel_accel=0.0, rel_lat_speed=0.0, object_id=0)
                     for k in range(r_off[i], r_off[i + 1]))
      cam = tuple(cam_obj(int(z["c_d"][k]) * CAMERA_DIST_SCALE + CAMERA_DIST_OFFSET, int(z["c_y"][k]) * CAMERA_LAT_SCALE,
                          int(z["c_vr"][k]) * CAMERA_VREL_SCALE + CAMERA_VREL_OFFSET, status=int(z["c_st"][k]))
                  for k in range(c_off[i], c_off[i + 1]))
      tgt = sel.update(float(z["tc"][i]), RadarFrame(tracks=tracks), CamFrame(objects=cam),
                       Ego(v_ego=float(z["v"][i]), yaw_rate_deg=float(z["yaw"][i])), Cruise())
      ref_id = int(z["out_id"][i])
      self.assertEqual((tgt.track_id if tgt.present else -1, tgt.d_rel, tgt.v_rel), (ref_id, z["out_d"][i], z["out_v"][i]), f"cycle {i}")
      n_target += tgt.present
      n_changes += prev is not None and tgt.track_id != prev
      prev = tgt.track_id
    self.assertEqual(n, 3000)
    self.assertGreater(n_target, 1500)
    self.assertGreater(n_changes, 35)
    self.assertGreater(int((z["c_st"] == CAM_INLANE).sum()), 1000)


# *** StockLikeAcc with fake CC / CS ***

def fake_cc(enabled=True, long_active=True, accel=0.0, dm=False, set_speed=25.0, gap=2):
  return SimpleNamespace(enabled=enabled, longActive=long_active, driverMonitoringEscalation=dm,
                         actuators=SimpleNamespace(accel=accel), cruiseControl=SimpleNamespace(override=False),
                         hudControl=SimpleNamespace(setSpeed=set_speed, leadDistanceBars=gap))


def fake_cs(v=20.0, gas=False, yaw_deg=0.0):
  out = SimpleNamespace(vEgo=v, aEgo=0.0, steeringAngleDeg=0.0, gasPressed=gas, brakePressed=False, standstill=False,
                        leftBlinker=False, rightBlinker=False)
  kph = v * 3.6
  return SimpleNamespace(out=out, adrv_yaw_rate=yaw_deg, main_cruise_enabled=True, is_metric=False,
                         stock_acc_chassis=(kph, kph, v * CV.MS_TO_MPH, 0.0, 0.0))


def feed(acc, packets, cs=None):
  # the car interface's hook: parsers, then the selector on a new radar cycle
  acc.update_inputs(packets, cs or fake_cs(), None)


RADAR_TARGET = Target(True, TargetSource.RADAR, 0, 30.0, -1.0)
POSITIVE_OUTPUT = AccOutput(1.0, 0.8, 3.0, 5.0, 0.0, 0.0, False)


class FixedSelector(TargetSelector):
  def __init__(self, target=RADAR_TARGET):
    self.target = target
    self.calls = []

  def update(self, t, radar, cam_objects, ego, cruise):
    self.calls.append((t, radar, cam_objects, ego, cruise))
    return self.target


class FixedLaw(AccLaw):
  def __init__(self, out=POSITIVE_OUTPUT):
    self.out = out
    self.resets = 0
    self.calls = 0

  def update(self, t, target, ego, cruise, raw_upper=math.inf):
    self.calls += 1
    self.raw_upper = raw_upper
    self.target = target
    return self.out

  def reset(self):
    self.resets += 1


class TestStockLikeAcc(unittest.TestCase):
  def setUp(self):
    self.CP = make_ci().CP
    self.radar = RadarCan()
    self.cam = CamCan()

  def make(self, selector=None, law=None, params=DEFAULT_PARAMS):
    return StockLikeAcc(self.CP, selector or FixedSelector(), law or FixedLaw(), params)

  def test_selector_once_per_radar_cycle(self):
    acc = self.make()
    cs = fake_cs(yaw_deg=2.0)
    out = SimpleNamespace(**{**vars(cs.out), "vEgo": 21.0})  # the car state of this step (CS.out is the previous one)
    acc.update_inputs([(10 * MS, self.radar.cycle({0: track(30.0)}))], cs, out)
    self.assertEqual(len(acc.selector.calls), 1)
    t, radar, cam, ego, cruise = acc.selector.calls[-1]
    self.assertAlmostEqual(t, 0.01)  # the CAN time of the cycle
    self.assertEqual(radar.n_valid, 1)
    self.assertEqual((ego.v_ego, ego.yaw_rate_deg), (21.0, 2.0))
    self.assertAlmostEqual(ego.yaw_rate, math.radians(2.0))
    self.assertEqual(cruise, Cruise())  # no car controller step yet
    self.assertEqual(acc.selector_target, RADAR_TARGET)

    # no new cycle: no call; the target is held
    acc.update_inputs([(20 * MS, self.cam.frames({}))], cs, out)
    acc.update_inputs([(25 * MS, self.radar.cycle({0: track(30.0)})[:8])], cs, out)
    self.assertEqual(len(acc.selector.calls), 1)
    # without a car state (no ego data) the selector does not run
    acc.update_inputs([(60 * MS, self.radar.cycle({0: track(30.0)}))])
    self.assertEqual(len(acc.selector.calls), 1)
    acc.update_inputs([(110 * MS, self.radar.cycle({0: track(30.0)}))], cs, out)
    self.assertEqual(len(acc.selector.calls), 2)

  def test_selector_on_each_cycle_of_a_late_step(self):
    acc = self.make()
    feed(acc, [(T0, self.radar.cycle({0: track(30.0)})), (T0 + 50 * MS, self.radar.cycle({0: track(30.0)}))])
    self.assertEqual([round(c[0], 3) for c in acc.selector.calls], [1.0, 1.05])
    self.assertEqual(acc.selector_cycle, 2)

  def test_step_passes_target_and_shapes(self):
    acc = self.make()
    feed(acc, [(10 * MS, self.radar.cycle({0: track(30.0)}))])
    acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertFalse(acc.faulted)
    self.assertEqual(acc.target, acc.selector.target)
    self.assertEqual(acc.cruise, Cruise(enabled=True, long_active=True, set_speed=25.0, gap=2, main_on=True, set_speed_mph=56.0))
    self.assertEqual((acc.lead_data.lead_distance, acc.lead_data.lead_rel_speed, acc.lead_data.lead_visible), (30.0, -1.0, True))
    self.assertEqual((acc.tuning.desired_accel, acc.tuning.actual_accel, acc.tuning.jerk_upper), (1.0, 0.8, 3.0))
    self.assertEqual(acc.law.raw_upper, 2.0)  # the car's limit
    acc.step(fake_cc(dm=True, accel=-0.7), fake_cs(), run_law=True)
    self.assertEqual(acc.law.raw_upper, -0.7)  # forced deceleration: openpilot's request bounds the law's
    # the law runs only on frames that send the cruise frame; the selector only on radar cycles
    acc.step(fake_cc(), fake_cs(), run_law=False)
    self.assertEqual((acc.law.calls, len(acc.selector.calls)), (2, 1))
    # the next selector call gets the cruise state of the latest step
    feed(acc, [(60 * MS, self.radar.cycle({0: track(30.0)}))])
    self.assertEqual(acc.selector.calls[-1][4].set_speed, 25.0)

  def test_metric_cluster(self):
    # a metric cluster (third review of 2026-12-18, finding 7): the set speed (VSetDis) and the cluster speed (CLU11
    # CF_Clu_Vanz) are in km/h; the law gets both in mph, and openpilot's unset set speed (255 km/h) is recognized
    acc = self.make(law=StockLikeLaw())
    cs = fake_cs(v=25.0)
    cs.is_metric = True
    cs.stock_acc_chassis = (90.0, 90.0, 90.0, 0.0, 0.0)  # rear wheels and cluster at 90 km/h
    for set_kph, vsetdis in ((100.0, 100), (145.0, 145), (99.6, 100), (30.0, 30)):
      feed(acc, [(T0, self.radar.cycle({}))], cs)
      acc.step(fake_cc(set_speed=set_kph / 3.6), cs, run_law=True)
      self.assertTrue(acc.cruise.set_speed_valid)
      self.assertAlmostEqual(acc.cruise.set_speed_mph, vsetdis * CV.KPH_TO_MPH, places=9)
      self.assertAlmostEqual(acc.law.last['a_speed'], speed_law(90.0 * CV.KPH_TO_MPH, vsetdis * CV.KPH_TO_MPH, 25.0), places=9)
    self.assertAlmostEqual(Ego.from_car_state(cs).v_cluster_mph, 90.0 * CV.KPH_TO_MPH, places=9)
    # unset (255 km/h): the law runs on the cluster speed as the set speed (a_speed 0)
    acc.step(fake_cc(set_speed=255.0 / 3.6), cs, run_law=True)
    self.assertFalse(acc.cruise.set_speed_valid)
    self.assertAlmostEqual(acc.law.last['a_speed'], speed_law(90.0 * CV.KPH_TO_MPH, 90.0 * CV.KPH_TO_MPH, 25.0), places=9)
    self.assertEqual(acc.law.last['a_speed'], 0.0)

  def test_stale_camera_not_passed(self):
    acc = self.make()
    objs = {0: {"STATUS": 0x2D, "LONG_DIST_RAW": 600}}
    feed(acc, [(T0, self.cam.frames(objs) + self.radar.cycle({0: track(30.0)}))])
    self.assertEqual(len(acc.selector.calls[-1][2].objects), 1)
    feed(acc, [(T0 + 290 * MS, self.radar.cycle({0: track(30.0)}))])
    self.assertEqual(len(acc.selector.calls[-1][2].objects), 1)
    feed(acc, [(T0 + 310 * MS, self.radar.cycle({0: track(30.0)}))])
    self.assertEqual(acc.selector.calls[-1][2], CamFrame())

  def test_gas_and_inactive_reset_the_law(self):
    acc = self.make()
    feed(acc, [(T0, self.radar.cycle({}))])
    acc.step(fake_cc(), fake_cs(gas=True), run_law=True)
    self.assertEqual((acc.tuning.desired_accel, acc.tuning.actual_accel, acc.law.resets), (0.0, 0.0, 1))
    acc.step(fake_cc(long_active=False), fake_cs(), run_law=True)
    self.assertEqual((acc.tuning.desired_accel, acc.law.resets), (0.0, 2))
    acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertEqual((acc.tuning.desired_accel, acc.law.resets), (1.0, 2))

  def test_stale_radar_and_input_fault(self):
    acc = self.make()
    feed(acc, [(T0, self.radar.cycle({0: track(30.0)}))])
    acc.update_inputs([(T0 + 290 * MS, self.cam.frames({}))])
    acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertFalse(acc.radar_stale)
    self.assertTrue(acc.target.present)
    self.assertEqual(acc.law.target, RADAR_TARGET)  # the law gets the held target

    acc.update_inputs([(T0 + 310 * MS, self.cam.frames({}))])
    acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertTrue(acc.radar_stale)
    self.assertEqual(acc.target, NO_TARGET)
    self.assertEqual((acc.law.target, acc.law_target), (NO_TARGET, NO_TARGET))  # not the selector's held target
    self.assertEqual(acc.selector_target, RADAR_TARGET)
    self.assertFalse(acc.lead_data.lead_visible)
    self.assertEqual(acc.law.raw_upper, 0.0)  # no positive request: the bound the law's ramp sees
    self.assertFalse(acc.acc_faulted)

    # more than 1.0 s: an input fault only while engaged
    acc.update_inputs([(T0 + 1010 * MS, self.cam.frames({}))])
    acc.step(fake_cc(enabled=False, long_active=False), fake_cs(), run_law=True)
    self.assertFalse(acc.acc_faulted)
    acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertTrue(acc.input_fault and acc.acc_faulted)
    self.assertFalse(acc.faulted)  # not a software fault: the mode keeps running
    self.assertTrue("radar" in acc.input_fault_reason)

    # it lasts while the radar is silent, also after the disengagement it causes
    acc.update_inputs([(T0 + 3000 * MS, self.cam.frames({}))])
    acc.step(fake_cc(enabled=False, long_active=False), fake_cs(), run_law=True)
    self.assertTrue(acc.input_fault)
    # radar back: clears after 2.0 s of healthy inputs, not before
    for k in range(60):  # 3 s of cycles
      t = T0 + 3050 * MS + k * 50 * MS
      feed(acc, [(t, self.radar.cycle({0: track(30.0)}))])
      acc.step(fake_cc(enabled=False, long_active=False), fake_cs(), run_law=True)
      self.assertEqual(acc.input_fault, (k * 50) < 2000, k)
    self.assertFalse(acc.acc_faulted)
    # a gap in the healthy time restarts the 2.0 s
    acc.update_inputs([(T0 + 7100 * MS, self.cam.frames({}))])
    acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertTrue(acc.input_fault)
    t = T0 + 7150 * MS
    for k in range(30):  # 1.5 s healthy
      feed(acc, [(t + k * 50 * MS, self.radar.cycle({0: track(30.0)}))])
      acc.step(fake_cc(enabled=False, long_active=False), fake_cs(), run_law=True)
    acc.update_inputs([(t + 1850 * MS, self.cam.frames({}))])  # radar stale (0.4 s) for a moment
    acc.step(fake_cc(enabled=False, long_active=False), fake_cs(), run_law=True)
    t += 1900 * MS
    for k in range(39):  # 1.9 s healthy
      feed(acc, [(t + k * 50 * MS, self.radar.cycle({0: track(30.0)}))])
      acc.step(fake_cc(enabled=False, long_active=False), fake_cs(), run_law=True)
    self.assertTrue(acc.input_fault)
    feed(acc, [(t + 2000 * MS, self.radar.cycle({0: track(30.0)}))])
    acc.step(fake_cc(enabled=False, long_active=False), fake_cs(), run_law=True)
    self.assertFalse(acc.input_fault)
    self.assertFalse(acc.faulted)

  def test_engagement_before_the_first_radar_cycle(self):
    # engaged with no radar cycle yet: an input fault only after radar_fault_s of engaged time
    acc = self.make()
    for k in range(90):  # 0.9 s engaged, no radar
      acc.update_inputs([(T0 + k * 10 * MS, self.cam.frames({}))])
      acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertFalse(acc.acc_faulted)
    feed(acc, [(T0 + 900 * MS, self.radar.cycle({0: track(30.0)}))])  # the first cycle arrives in time
    acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertFalse(acc.acc_faulted)

    acc = self.make()
    acc.update_inputs([(T0 + 5000 * MS, self.cam.frames({}))])  # long before: not engaged, no fault
    acc.step(fake_cc(enabled=False, long_active=False), fake_cs(), run_law=True)
    self.assertFalse(acc.acc_faulted)
    for k in range(111):  # engaged 1.1 s without a cycle
      acc.update_inputs([(T0 + 5010 * MS + k * 10 * MS, self.cam.frames({}))])
      acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertTrue(acc.input_fault)
    self.assertFalse(acc.faulted)

  def test_engagement_with_a_stale_radar(self):
    # known behavior (review 2026-12-18, F3): the input fault is armed only while engaged, so engaging with a radar that
    # stopped is possible; the fault rises on the first engaged frame once the radar is older than radar_fault_s
    acc = self.make()
    for k in range(20):
      feed(acc, [(T0 + k * 50 * MS, self.radar.cycle({0: track(30.0)}))])
      acc.step(fake_cc(enabled=False, long_active=False), fake_cs(), run_law=True)
    # the radar stops; 3 s later the driver engages: input fault at once
    acc.update_inputs([(T0 + 950 * MS + 3000 * MS, self.cam.frames({}))])
    acc.step(fake_cc(enabled=False, long_active=False), fake_cs(), run_law=True)
    self.assertFalse(acc.acc_faulted)
    acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertTrue(acc.input_fault and acc.acc_faulted)
    self.assertFalse(acc.faulted)
    # the radar stopped 0.5 s before the engagement: engaged with no target and no positive request until its age passes
    # radar_fault_s, then the input fault
    acc = self.make()
    for k in range(20):
      feed(acc, [(T0 + k * 50 * MS, self.radar.cycle({0: track(30.0)}))])
    t_last = T0 + 950 * MS
    for k in range(60):
      t = t_last + 500 * MS + k * 10 * MS
      acc.update_inputs([(t, self.cam.frames({}))])
      acc.step(fake_cc(), fake_cs(), run_law=True)
      age = (t - t_last) * 1e-9
      self.assertEqual(acc.input_fault, age > DEFAULT_PARAMS.radar_fault_s, k)
      self.assertEqual((acc.law_target, acc.law.raw_upper), (NO_TARGET, 0.0))

  def test_card_start_with_a_can_backlog(self):
    # the first card step gets seconds of CAN at once: the cycles in it count, the radar age is that of the newest cycle
    acc = self.make()
    backlog = [(T0 + k * 50 * MS, self.radar.cycle({0: track(30.0)})) for k in range(60)]  # 3 s
    feed(acc, backlog)
    self.assertEqual(acc.inputs.radar_frame.cycles, 60)
    self.assertEqual(len(acc.selector.calls), RADAR_SNAPSHOTS_PER_UPDATE)  # the newest cycles only
    acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertFalse(acc.acc_faulted)
    self.assertTrue(acc.target.present)
    # a backlog whose radar stopped 1.5 s before its end, engaged: an input fault at once
    acc = self.make()
    feed(acc, [(T0 + k * 50 * MS, self.radar.cycle({0: track(30.0)})) for k in range(30)] + [(T0 + 3000 * MS, self.cam.frames({}))])
    acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertTrue(acc.input_fault)
    self.assertFalse(acc.faulted)

  def test_exceptions_and_nan_latch(self):
    class Boom(TargetSelector):
      def update(self, *args):
        raise RuntimeError("boom")

    cases = [
      ("selector exception", self.make(selector=Boom())),
      ("law NaN", self.make(law=FixedLaw(AccOutput(a_req_raw=math.nan)))),
      ("target inf", self.make(selector=FixedSelector(Target(True, TargetSource.CAMERA, 1, math.inf, 0.0)))),
    ]
    for name, acc in cases:
      with self.subTest(name):
        feed(acc, [(T0, self.radar.cycle({}))])
        acc.step(fake_cc(), fake_cs(), run_law=True)
        self.assertTrue(acc.faulted)

    acc = self.make()
    acc.inputs.update = lambda packets: (_ for _ in ()).throw(ValueError("parser"))
    acc.update_inputs([(T0, [])])
    self.assertTrue(acc.faulted)

  def test_radar_empty_check(self):
    objs = {0: {"STATUS": 0x2D, "LONG_DIST_RAW": 600, "LAT_DIST_RAW": 2}}
    for limit, expect in ((None, False), (0.5, True)):
      with self.subTest(limit=limit):
        acc = self.make(params=StockAccParams(radar_empty_fault_s=limit))
        for k in range(15):  # 0.7 s, radar alive with no track, camera object ahead
          acc.update_inputs([(T0 + k * 50 * MS, self.radar.cycle({}) + self.cam.frames(objs))])
          acc.step(fake_cc(), fake_cs(), run_law=True)
        self.assertEqual(acc.input_fault, expect)
        self.assertFalse(acc.faulted)
        if expect:  # an input fault: clears 2.0 s after the radar has a valid track again
          for k in range(15, 70):
            acc.update_inputs([(T0 + k * 50 * MS, self.radar.cycle({0: track(30.0)}) + self.cam.frames(objs))])
            acc.step(fake_cc(enabled=False, long_active=False), fake_cs(), run_law=True)
            self.assertEqual(acc.input_fault, k < 15 + 40, k)

    # a valid radar track resets the timer
    acc = self.make(params=StockAccParams(radar_empty_fault_s=0.5))
    for k in range(30):
      tracks = {0: track(30.0)} if k % 8 == 0 else {}
      acc.update_inputs([(T0 + k * 50 * MS, self.radar.cycle(tracks) + self.cam.frames(objs))])
      acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertFalse(acc.acc_faulted)

  def test_start_failure_is_a_software_fault(self):
    import opendbc.sunnypilot.car.hyundai.stock_acc.controller as ctl
    orig = ctl.StockAccInputs

    def boom(CP):
      raise RuntimeError("parser start")
    ctl.StockAccInputs = boom
    try:
      acc = StockLikeAcc(self.CP)
      ci = make_ci()
    finally:
      ctl.StockAccInputs = orig
    self.assertTrue(acc.faulted)
    self.assertTrue(acc.fault_reason.startswith("start"))
    acc.update_inputs([(T0, self.radar.cycle({}))], fake_cs(), None)  # no exception
    acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertTrue(ci.CC.stock_acc.faulted)  # built in the car controller: card starts, the mode is off
    cs, _ = ci.update([(T0, [])])
    self.assertTrue(cs.accFaulted)
    # unknown parameter value: also a software fault at start
    self.assertTrue(StockLikeAcc(self.CP, params=StockAccParams(speed_profile="bogus")).faulted)
    self.assertFalse(StockLikeAcc(self.CP).faulted)


class TestFlag(unittest.TestCase):
  def test_flag_bit(self):
    self.assertEqual(HyundaiFlagsSP.STOCK_LIKE_ACC.value, 2 ** 30)
    self.assertLess(HyundaiFlagsSP.STOCK_LIKE_ACC.value, 2 ** 32)  # CarParamsSP.flags is a UInt32
    others = [f.value for f in HyundaiFlagsSP if f is not HyundaiFlagsSP.STOCK_LIKE_ACC]
    self.assertFalse(any(v & HyundaiFlagsSP.STOCK_LIKE_ACC.value for v in others))

  def test_conditions(self):
    ci = make_ci()
    self.assertTrue(ci.CP.flags & HyundaiFlags.CAN_CANFD_BLENDED)
    self.assertTrue(ci.CP.openpilotLongitudinalControl)
    self.assertTrue(stock_like_acc_enabled(ci.CP, ci.CP_SP))
    self.assertIsNotNone(ci.CC.stock_acc)

    for name, kwargs in (("param off", dict(stock_like=False)), ("no openpilot long", dict(alpha_long=False)),
                         ("radar lead only", dict(radar_tracks=RadarType.LEAD_ONLY)), ("radar off", dict(radar_tracks=RadarType.OFF)),
                         ("ESCC", dict(escc=True)), ("not blended", dict(candidate=CAR.HYUNDAI_SONATA)),
                         ("no 0x210-0x21F radar frames", dict(radar_frames=False))):
      with self.subTest(name):
        ci = make_ci(**kwargs)
        self.assertFalse(stock_like_acc_enabled(ci.CP, ci.CP_SP))
        self.assertIsNone(ci.CC.stock_acc)

  def test_needs_the_radar_track_frames(self):
    # RadarTracks = 2 sets RADAR_FULL_RADAR from the param alone; the mode also needs 0x210-0x21F in the fingerprint
    ci = make_ci(radar_frames=False)
    self.assertTrue(ci.CP.openpilotLongitudinalControl)
    self.assertTrue(ci.CP_SP.flags & HyundaiFlagsSP.RADAR_FULL_RADAR)
    self.assertFalse(stock_like_acc_allowed(ci.CP, ci.CP_SP))
    self.assertFalse(ci.CP_SP.flags & HyundaiFlagsSP.STOCK_LIKE_ACC)
    ci = make_ci()
    self.assertTrue(stock_like_acc_allowed(ci.CP, ci.CP_SP))

  def test_other_brand_ignores_param_and_bit(self):
    CarInterface = interfaces[CAR.HYUNDAI_PALISADE_2023]  # noqa: F841
    toyota = interfaces["TOYOTA_RAV4_TSS2"]
    fp = gen_empty_fingerprint()
    CP = toyota.get_params("TOYOTA_RAV4_TSS2", fp, [], True, False, False)
    CP_SP = toyota.get_params_sp(CP, "TOYOTA_RAV4_TSS2", fp, [], True, False, False)
    setup_interfaces(toyota, CP, CP_SP, [{"HyundaiStockLikeAcc": "1"}], None, None)
    self.assertFalse(CP_SP.flags & HyundaiFlagsSP.STOCK_LIKE_ACC)
    self.assertFalse(stock_like_acc_allowed(CP, CP_SP))
    CP_SP.flags |= HyundaiFlagsSP.STOCK_LIKE_ACC.value  # the same bit may mean something else for another brand
    self.assertFalse(stock_like_acc_enabled(CP, CP_SP))


# *** the car interface with the flag on and off ***

SCC_MSGS = {0x420: "SCC11", 0x421: "SCC12", 0x389: "SCC14"}
PALISADE_DBC = DBC("hyundai_palisade_2023_generated")


def decode_scc(sends):
  out = {}
  for addr, dat, _ in sends:
    if addr in SCC_MSGS:
      msg = PALISADE_DBC.name_to_msg[SCC_MSGS[addr]]
      vals = {}
      for sig in msg.sigs.values():
        raw = sig.get_raw_value(dat)
        if sig.is_signed:
          raw -= ((raw >> (sig.size - 1)) & 1) * (1 << sig.size)
        vals[sig.name] = raw * sig.factor + sig.offset
      out[SCC_MSGS[addr]] = vals
  return out

PT_PACKER = CANPacker("hyundai_palisade_2023_generated")
ECAN = 1


def chassis_frames(v, a=0.0, gas=False, mph=True, brake=False):
  """bus 1 frames the stock-like cruise law reads: rear wheel speeds, cluster speed, ESP12 acceleration, gas, driver brake"""
  kph = v * 3.6
  vanz = v * (CV.MS_TO_MPH if mph else CV.MS_TO_KPH)
  return [PT_PACKER.make_can_msg("WHL_SPD11", ECAN, {"WHL_SPD_FL": kph, "WHL_SPD_FR": kph, "WHL_SPD_RL": kph, "WHL_SPD_RR": kph + 0.5}),
          PT_PACKER.make_can_msg("ESP12", ECAN, {"LONG_ACCEL": a, "YAW_RATE": 0.0}),
          PT_PACKER.make_can_msg("CLU11", ECAN, {"CF_Clu_SPEED_UNIT": 1 if mph else 0, "CF_Clu_Vanz": math.floor(vanz * 2) / 2,
                                                 "CF_Clu_VanzDecimal": round((vanz % 0.5) / 0.125) % 4 * 0.125}),
          PT_PACKER.make_can_msg("EMS16", ECAN, {"CF_Ems_AclAct": 1 if gas else 0}),
          PT_PACKER.make_can_msg("TCS13", ECAN, {"DriverBraking": 1 if brake else 0})]


class Sequence:
  """A varied drive: radar cycles at 20 Hz, camera frames at 33 Hz, engagement changes, accel, lead and HUD changes.
  The inputs are realistic for the shaping rules: accel is 0 while not longActive (LongControl off), longActive
  changes on the 20 Hz tuning frames, no gas press while longActive, no driver-monitoring escalation."""

  def __init__(self, n=3000):
    self.n = n
    self.radar = RadarCan()
    self.cam = CamCan()

  def packets(self, k):
    t = (k + 1) * 10 * MS
    frames = []
    if k % 5 == 0:
      d = 40.0 + 15.0 * math.sin(k / 300)
      # track 0: in the lane with the radar's lane flag (the target selector takes it); 7: beside; 12: tentative
      frames += self.radar.cycle({0: track(d, 0.3, -1.0 + math.cos(k / 200), NEW_SIGNAL_4=2, TRACK_QUALITY=90),
                                  7: track(70.0, 3.5, 2.0), 12: track(25.0, -3.4, 0.0, state=1)})
    if k % 3 == 0:
      frames += self.cam.frames({0: {"STATUS": 0x2D, "AGE": min(k, 255), "LONG_DIST_RAW": 700, "LAT_DIST_RAW": 3, "REL_SPEED_RAW": -100}})
    frames += chassis_frames(self.speed(k), 0.8 * math.sin(k / 90))
    return [(t, frames)]

  def speed(self, k):
    return max(0.0, 18.0 + 12.0 * math.sin(k / 350) + (0.0 if k < 2600 else -18.0 * (k - 2600) / 100))

  def controls(self, k):
    phase = (k // 400) % 4  # 0 off, 1 engaged, 2 engaged + gas override (longActive off), 3 engaged
    if k % 5 == 0:
      self.enabled = phase != 0
      self.long_active = phase in (1, 3)
    CC = structs.CarControl()
    CC.enabled = self.enabled
    CC.longActive = self.long_active
    CC.latActive = self.enabled
    CC.cruiseControl.override = self.enabled and not self.long_active
    CC.actuators.accel = (2.7 * math.sin(k / 37) - 0.8) if self.long_active else 0.0
    CC.actuators.accel = max(min(CC.actuators.accel, 2.0), -3.5)
    states = (LongCtrlState.pid, LongCtrlState.stopping, LongCtrlState.starting)
    CC.actuators.longControlState = states[(k // 90) % 3] if self.long_active else LongCtrlState.off
    CC.hudControl.leadDistanceBars = 1 + (k // 250) % 3
    CC.hudControl.setSpeed = 20.0 + (k // 500)
    CC.hudControl.leadVisible = (k // 70) % 2 == 0
    CC_SP = structs.CarControlSP()
    CC_SP.leadOne.status = (k // 70) % 3 != 0
    CC_SP.leadOne.dRel = 0.0 if (k // 211) % 4 == 3 else 30.0 + 20.0 * math.sin(k / 50)
    CC_SP.leadOne.vRel = 3.0 * math.cos(k / 41)
    return CC.as_reader(), CC_SP


# fields of the cruise frame that come from the mode (the rest is today's)
LAW_FIELDS = {"SCC11": {"aReqRaw", "aReqValue", "JerkUpperLimit", "JerkLowerLimit", "ComfortBandUpper", "ComfortBandLower"},
              "SCC12": {"StopReq", "ACC_ObjDist_Ref"}, "SCC14": {"ObjStatus"}}
CLUSTER_FIELDS = {"SCC12": {"ACC_ObjDist"}, "SCC14": {"ACC_ObjRelSpd", "ObjValid"}}


def without(dec, *field_sets):
  skip = {name: set().union(*(fs.get(name, set()) for fs in field_sets)) | {"CHECKSUM"} for name in dec}
  return {name: {k: v for k, v in vals.items() if k not in skip[name]} for name, vals in dec.items()}


def non_scc(sends):
  return [s for s in sends if s[0] not in SCC_MSGS]


class TestFrames(unittest.TestCase):
  def check_law_fields(self, dec, acc, k):
    out = acc.output
    self.assertAlmostEqual(dec["SCC11"]["aReqRaw"], out.a_req_raw, delta=0.005 + 1e-9, msg=k)
    self.assertAlmostEqual(dec["SCC11"]["aReqValue"], out.a_req_value, delta=0.005 + 1e-9, msg=k)
    self.assertAlmostEqual(dec["SCC11"]["JerkUpperLimit"], out.jerk_upper, delta=0.05 + 1e-9, msg=k)
    self.assertAlmostEqual(dec["SCC11"]["JerkLowerLimit"], out.jerk_lower, delta=0.05 + 1e-9, msg=k)
    self.assertAlmostEqual(dec["SCC11"]["ComfortBandUpper"], out.comfort_upper, delta=0.01 + 1e-9, msg=k)
    self.assertAlmostEqual(dec["SCC11"]["ComfortBandLower"], out.comfort_lower, delta=0.01 + 1e-9, msg=k)
    self.assertEqual(dec["SCC12"]["StopReq"], int(out.stop_req), k)
    self.assertAlmostEqual(dec["SCC12"]["ACC_ObjDist_Ref"], out.ref_distance, delta=0.05 + 1e-9, msg=k)
    self.assertEqual(dec["SCC14"]["ObjStatus"], out.status, k)
    # cluster fields: the selector's held target
    tgt = acc.target
    self.assertEqual(dec["SCC12"]["ACC_ObjDist"], int(tgt.d_rel) if tgt.present else 0, k)
    self.assertEqual(dec["SCC14"]["ObjValid"], 0 if tgt.present else 1, k)

  def test_param_off_is_todays_path_and_param_on_sends_the_law(self):
    for tuning in (0, 1, 2):  # HyundaiLongitudinalTuning off / dynamic / predictive
      with self.subTest(tuning=tuning):
        ci_off = make_ci(stock_like=False, long_tuning=tuning)
        ci_on = make_ci(stock_like=True, long_tuning=tuning)
        ci_flt = make_ci(stock_like=True, long_tuning=tuning)  # mode faulted from the start: today's path
        ci_flt.CC.stock_acc.latch_fault("test")
        self.assertIsNone(ci_off.CC.stock_acc)
        acc = ci_on.CC.stock_acc
        seq = Sequence()
        n_cruise = 0
        accels = set()
        stats = dict(status2=0, stop=0, target=0, ref=0)
        for k in range(seq.n):
          packets = seq.packets(k)
          cs_off, _ = ci_off.update(packets)
          cs_on, _ = ci_on.update(packets)
          cs_flt, _ = ci_flt.update(packets)
          self.assertFalse(cs_off.accFaulted or cs_on.accFaulted)
          self.assertTrue(cs_flt.accFaulted)
          CC, CC_SP = seq.controls(k)
          now = (k + 1) * 10 * MS
          act_off, sends_off = ci_off.apply(CC, CC_SP, now)
          act_on, sends_on = ci_on.apply(CC, copy.deepcopy(CC_SP), now)
          act_flt, sends_flt = ci_flt.apply(CC, copy.deepcopy(CC_SP), now)
          # param off and the fallback after a fault: the same frames (today's path)
          self.assertEqual(sends_off, sends_flt, f"frame {k}")
          self.assertEqual(act_off.accel, act_flt.accel, f"frame {k}")
          # param on: every frame other than the cruise frame is today's; in the cruise frame only the mode's fields differ
          self.assertEqual(non_scc(sends_off), non_scc(sends_on), f"frame {k}")
          dec_off, dec_on = decode_scc(sends_off), decode_scc(sends_on)
          self.assertEqual(dec_off.keys(), dec_on.keys())
          self.assertEqual(without(dec_off, LAW_FIELDS, CLUSTER_FIELDS), without(dec_on, LAW_FIELDS, CLUSTER_FIELDS), f"frame {k}")
          if dec_on:
            self.check_law_fields(dec_on, acc, k)
            n_cruise += 1
            stats["status2"] += dec_on["SCC14"]["ObjStatus"] == 2
            stats["stop"] += dec_on["SCC12"]["StopReq"]
            stats["target"] += acc.target.present
            stats["ref"] += dec_on["SCC12"]["ACC_ObjDist_Ref"] < 200
          # carOutput reports the aReqValue sent (a float32)
          self.assertAlmostEqual(act_on.accel, acc.tuning.actual_accel, places=5)
          accels.add(round(act_on.accel, 2))
        self.assertFalse(acc.faulted, acc.fault_reason)
        self.assertEqual(n_cruise, seq.n // 2)  # SCC11 at 50 Hz
        self.assertGreater(len(accels), 50)  # the law's request really varies
        self.assertGreater(acc.inputs.radar_frame.cycles, 500)
        self.assertGreater(stats["target"], n_cruise * 0.9)
        self.assertGreater(stats["status2"], 100)
        self.assertGreater(stats["ref"], n_cruise * 0.9)

  def test_law_inputs_from_the_car(self):
    # the law's inputs come from the bus-1 frames, decoded as in the study
    ci = make_ci()
    acc = ci.CC.stock_acc
    seq = Sequence(400)
    for k in range(seq.n):
      ci.update(seq.packets(k))
      CC, CC_SP = seq.controls(k)
      ci.apply(CC, CC_SP, k)
    ego = Ego.from_car_state(ci.CS)
    v = seq.speed(seq.n - 1)
    kph = math.floor(v * 3.6 / 0.03125 + 0.5) * 0.03125
    kph_rr = math.floor((v * 3.6 + 0.5) / 0.03125 + 0.5) * 0.03125
    self.assertEqual(ego.v_wheels_rear, (kph / 3.6 + kph_rr / 3.6) / 2)
    mph = v * CV.MS_TO_MPH
    self.assertAlmostEqual(ego.v_cluster_mph, mph, delta=0.07)
    self.assertEqual(ego.v_cluster_mph % 0.125, 0.0)
    self.assertAlmostEqual(ego.a_long_esp, 0.8 * math.sin((seq.n - 1) / 90), delta=0.006)
    self.assertFalse(ci.CS.is_metric)
    cruise = acc.cruise
    self.assertEqual(cruise.set_speed_mph, float(math.floor(CC.hudControl.setSpeed * CV.MS_TO_MPH + 0.5)))
    self.assertTrue(cruise.main_on)

  def test_cluster_from_selector_option(self):
    # off: the cluster fields are today's lead data; everything else is the same as with the option on (the default)
    ci_off = make_ci(stock_like=False)
    ci_on = make_ci(stock_like=True)
    ci_opt = make_ci(stock_like=True)
    self.assertTrue(ci_on.CC.stock_acc.params.cluster_from_selector)
    ci_opt.CC.stock_acc.params = replace(DEFAULT_PARAMS, cluster_from_selector=False)
    seq = Sequence(1200)
    n_checked = 0
    for k in range(seq.n):
      packets = seq.packets(k)
      for ci in (ci_off, ci_on, ci_opt):
        ci.update(packets)
      CC, CC_SP = seq.controls(k)
      _, sends_off = ci_off.apply(CC, CC_SP, k)
      _, sends_on = ci_on.apply(CC, copy.deepcopy(CC_SP), k)
      _, sends_opt = ci_opt.apply(CC, copy.deepcopy(CC_SP), k)
      dec_off, dec_on, dec_opt = decode_scc(sends_off), decode_scc(sends_on), decode_scc(sends_opt)
      if not dec_on:
        continue
      self.assertEqual(without(dec_on, CLUSTER_FIELDS), without(dec_opt, CLUSTER_FIELDS), k)
      for name, fields in CLUSTER_FIELDS.items():
        for f in fields:
          self.assertEqual(dec_opt[name][f], dec_off[name][f], (k, f))
      n_checked += 1
    self.assertEqual(n_checked, 600)


def ramp_violations(frames):
  """frames: [(aReqValue, JerkUpperLimit, JerkLowerLimit, reset)] of consecutive cruise frames. A change of aReqValue between
  two frames must stay within the jerk limit of the frame x 0.02 s, plus the field's 0.01 m/s^2 resolution (the law rounds
  aReqValue to 0.01). Exempt: a frame that resets the request to 0.0 (not longActive, gas, stop request)."""
  bad = []
  for k in range(1, len(frames)):
    a0 = frames[k - 1][0]
    a1, ju, jl, reset = frames[k]
    if reset:
      continue
    limit = (ju if a1 > a0 else jl) * 0.02 + 0.01 + 1e-6
    if abs(a1 - a0) > limit:
      bad.append((k, a0, a1, ju, jl))
  return bad


class TestShapingProbes(unittest.TestCase):
  """The review probes of 2026-12-18 with the real law: the request moves to a bound at the jerk limits, never in a step."""

  def setUp(self):
    self.CP = make_ci().CP
    self.radar = RadarCan()
    self.cam = CamCan()

  def test_stale_radar_ramps_down_and_back(self):
    acc = StockLikeAcc(self.CP, StockTargetSelector(), StockLikeLaw())
    frames = []
    for k in range(600):  # 10 ms steps, the law on even steps
      t = T0 + k * 10 * MS
      pk = self.radar.cycle({}) if (k % 5 == 0 and not 200 <= k < 280) else self.cam.frames({})  # radar silent 0.8 s
      acc.update_inputs([(t, pk)], fake_cs(v=15.0), None)
      acc.step(fake_cc(set_speed=30.0), fake_cs(v=15.0), run_law=k % 2 == 0)
      if k % 2 == 0:
        frames.append((acc.output.a_req_value, acc.output.jerk_upper, acc.output.jerk_lower, False))
        if k == 198:
          value_before = acc.output.a_req_value
          self.assertGreater(value_before, 1.0)  # accelerating to the set speed
        if k == 278:
          self.assertTrue(acc.radar_stale)
          self.assertEqual(acc.output.a_req_raw, 0.0)
          self.assertLess(acc.output.a_req_value, value_before - 0.3)  # moving to the bound at the jerk limit
    self.assertFalse(acc.faulted)
    self.assertGreater(frames[-1][0], 1.0)  # back up
    self.assertEqual(ramp_violations(frames), [])

  def test_forced_deceleration_ramps(self):
    acc = StockLikeAcc(self.CP, StockTargetSelector(), StockLikeLaw())
    frames = []
    for k in range(800):
      t = T0 + k * 10 * MS
      acc.update_inputs([(t, self.radar.cycle({}) if k % 5 == 0 else self.cam.frames({}))], fake_cs(v=15.0), None)
      dm = 200 <= k < 500
      acc.step(fake_cc(set_speed=30.0, dm=dm, accel=-1.2 if dm else 0.5), fake_cs(v=15.0), run_law=k % 2 == 0)
      if k % 2 == 0:
        frames.append((acc.output.a_req_value, acc.output.jerk_upper, acc.output.jerk_lower, False))
        if k == 498:
          self.assertEqual((acc.output.a_req_raw, acc.output.a_req_value), (-1.2, -1.2))
    self.assertGreater(frames[-1][0], 0.5)
    self.assertEqual(ramp_violations(frames), [])


class TestShapingInFrames(unittest.TestCase):
  """The shaping rules in the frames of the real CarController: gas, driver-monitoring escalation, stale radar and its
  recovery, longActive dropping on arbitrary frames, a stop and go."""

  def run_scenario(self):
    ci = make_ci()
    acc = ci.CC.stock_acc
    radar, cam = RadarCan(), CamCan()
    rng = np.random.default_rng(7)
    inactive = set(rng.choice(np.arange(1000, 1400), 40, replace=False).tolist()) | set(range(2900, 2911))  # also during the stop hold
    frames, checks = [], dict(stale=None, dm=None, gas=0, inactive=0, stop=0)
    v = 15.0
    d = 60.0
    for k in range(3800):
      t = (k + 1) * 10 * MS
      gas = 800 <= k < 850
      dm = 500 <= k < 700
      # a lead that stops ahead of us from k = 1500; the car follows the law's request (open loop: an ideal plant)
      lead_v = 15.0 if k < 1500 else max(0.0, 15.0 - (k - 1500) * 0.02) if k < 3200 else min(3.0, (k - 3200) * 0.02)
      a_cmd = acc.tuning.actual_accel
      v = max(0.0, v + a_cmd * 0.01)
      d += (lead_v - v) * 0.01
      frames_k = chassis_frames(v, a_cmd, gas=gas)
      if k % 5 == 0 and not 300 <= k < 380:  # radar silent 0.8 s
        frames_k += radar.cycle({0: track(d, 0.0, lead_v - v, NEW_SIGNAL_4=2, TRACK_QUALITY=90)})
      if k % 3 == 0:
        frames_k += cam.frames({})
      ci.update([(t, frames_k)])
      CC = structs.CarControl()
      CC.enabled = k >= 50
      CC.longActive = CC.enabled and not gas and k not in inactive
      CC.cruiseControl.override = CC.enabled and not CC.longActive
      CC.driverMonitoringEscalation = dm
      CC.actuators.accel = -1.0 if dm else 0.3
      CC.hudControl.leadDistanceBars = 2
      CC.hudControl.setSpeed = 25.0
      _, sends = ci.apply(CC.as_reader(), structs.CarControlSP(), t)
      dec = decode_scc(sends)
      if not dec:
        continue
      scc11, scc12 = dec["SCC11"], dec["SCC12"]
      reset = not CC.longActive or gas or scc12["StopReq"] == 1
      frames.append((scc11["aReqValue"], scc11["JerkUpperLimit"], scc11["JerkLowerLimit"], reset))
      if not CC.longActive or gas:
        self.assertEqual((scc11["aReqRaw"], scc11["aReqValue"], scc12["StopReq"]), (0.0, 0.0, 0), k)
        checks["gas" if gas else "inactive"] += 1
      self.assertTrue(0.0 <= scc11["JerkUpperLimit"] <= 12.7 and 0.0 <= scc11["JerkLowerLimit"] <= 12.7)
      self.assertTrue(0.0 <= scc11["ComfortBandUpper"] <= 1.26 and 0.0 <= scc11["ComfortBandLower"] <= 1.26)
      self.assertAlmostEqual(scc11["aReqValue"], acc.output.a_req_value, delta=0.006)
      if k == 378:
        checks["stale"] = (acc.radar_stale, scc11["aReqRaw"], scc11["aReqValue"])
      if k == 698:
        checks["dm"] = (scc11["aReqRaw"], scc11["aReqValue"])
      checks["stop"] += scc12["StopReq"]
      if k == 2898:
        checks["held"] = scc12["StopReq"]
      if k == 3798:
        checks["end"] = (v, scc12["StopReq"], scc11["aReqValue"])
    return acc, frames, checks

  def test_frames(self):
    acc, frames, checks = self.run_scenario()
    self.assertFalse(acc.faulted, acc.fault_reason)
    self.assertEqual(ramp_violations(frames), [])
    stale, raw, value = checks["stale"]
    self.assertTrue(stale)
    self.assertLessEqual((raw, value), (0.0, 0.0))  # no positive request, reached at the jerk limit
    self.assertLessEqual(checks["dm"][0], -1.0)  # not above openpilot's request during the forced deceleration
    self.assertLessEqual(checks["dm"][1], -0.99)
    self.assertEqual(checks["gas"], 25)
    self.assertGreater(checks["inactive"], 10)
    self.assertEqual(checks["held"], 1)  # stopped behind the lead (and StopReq 0 on the inactive frames after it, above)
    self.assertGreater(checks["stop"], 100)  # the stop request of the stop and go reaches the frame ...
    self.assertGreater(checks["end"][0], 0.5)  # ... and ends when the lead pulls away
    self.assertEqual(checks["end"][1], 0)


class TestFaultPath(unittest.TestCase):
  def test_fault_falls_back_and_reports(self):
    ci_off = make_ci(stock_like=False)
    ci_on = make_ci(stock_like=True)

    class Boom(TargetSelector):
      def update(self, *args):
        raise RuntimeError("boom")

    seq = Sequence()
    fault_at = 900
    n_diff = 0
    for k in range(1200):
      if k == fault_at:
        ci_on.CC.stock_acc.selector = Boom()
      packets = seq.packets(k)
      cs_off, _ = ci_off.update(packets)
      cs_on, _ = ci_on.update(packets)
      self.assertEqual(cs_on.accFaulted, k >= fault_at, k)  # k = 900 has a radar cycle: the selector raises in this update
      self.assertFalse(cs_off.accFaulted)
      CC, CC_SP = seq.controls(k)
      act_off, sends_off = ci_off.apply(CC, CC_SP, k)
      act_on, sends_on = ci_on.apply(CC, copy.deepcopy(CC_SP), k)
      if k >= fault_at:
        self.assertEqual(sends_off, sends_on, k)  # after the fault: today's path
        self.assertEqual(act_off.accel, act_on.accel, k)
      else:
        n_diff += sends_off != sends_on
    self.assertGreater(n_diff, 100)  # before it: the law's frames
    self.assertTrue(ci_on.CC.stock_acc.faulted)
    self.assertFalse(ci_on.CC.stock_acc_active)

  def test_hook_without_mode(self):
    out = structs.CarState()
    update_stock_like_acc_inputs(SimpleNamespace(), [], out)
    self.assertFalse(out.accFaulted)


class TestLostRadarFrame(unittest.TestCase):
  """A radar CAN frame that does not arrive (review 2026-12-18, F2; its proofs approach_lost_frame.py and standstill_blip.py).
  The real mode (parsers, selector, law, shaping) on packed radar frames; the ego follows aReqValue (an ideal car), and the
  car's brake holds it while StopReq is set."""

  def setUp(self):
    self.CP = make_ci().CP

  def approach(self, drop: bool):
    # ego at 20 m/s, a lead 120 m ahead at 8 m/s brakes at 4 m/s^2 to a stop; the radar classes the stopped lead stationary
    # (motion state 1, as in 81 % of such cycles in the stock data above 10 m/s). One frame of the target's slot is lost
    # while the ego is still above 16 m/s
    acc = StockLikeAcc(self.CP)
    radar = RadarCan()
    v, d, lv = 20.0, 120.0, 8.0
    lost_at = None
    rows = []
    for k in range(1600):
      t = T0 + k * 10 * MS
      lv = max(0.0, lv - 4.0 * 0.01) if k >= 40 else lv
      motion = 2 if lv > 0.5 else 1
      frames = []
      if k % 5 == 0:
        frames = radar.cycle({0: track(d, 0.1, lv - v, NEW_SIGNAL_4=2, TRACK_QUALITY=90, MOTION_STATE=motion)})
        if drop and lost_at is None and motion == 1 and v > 16.0:
          frames = frames[1:]  # 0x210 (slots 0 and 1) lost in this cycle
          lost_at = k
      cs = fake_cs(v=v)
      acc.update_inputs([(t, frames)], cs, cs.out)
      acc.step(fake_cc(set_speed=30.0, gap=2), cs, run_law=k % 2 == 0)
      self.assertFalse(acc.acc_faulted)
      v = 0.0 if acc.output.stop_req else max(0.0, v + acc.tuning.actual_accel * 0.01)
      d += (lv - v) * 0.01
      rows.append((acc.selector_target.present, acc.output.a_req_value, v, d))
    return lost_at, rows

  def test_approach_to_a_stopped_lead(self):
    lost_at, drop = self.approach(True)
    _, keep = self.approach(False)
    self.assertIsNotNone(lost_at)
    first = next(k for k, r in enumerate(keep) if r[0])
    self.assertLess(first, lost_at)
    # the target stays through the loss (before: a new track id that "never moved", not taken again above 15 m/s)
    self.assertTrue(all(r[0] for r in drop[first:]))
    # the same stop as without the loss (at about 4.6 m; the law then creeps toward its 3.5 m standstill distance)
    stop = next(k for k, r in enumerate(drop) if r[2] == 0.0)
    self.assertGreater(drop[stop][3], 4.0)
    self.assertTrue(all(r[2] < 0.2 for r in drop[stop:]))
    self.assertGreater(min(r[3] for r in drop), 4.0)
    self.assertAlmostEqual(drop[-1][3], keep[-1][3], delta=0.5)
    self.assertLess(max(abs(a[1] - b[1]) for a, b in zip(drop, keep, strict=True)), 0.05)

  def standstill(self, lose, params=DEFAULT_PARAMS, lead_until=600):
    # standstill behind a stopped lead (StopReq held); lose(k, frames) -> the frames that arrive; the radar reports the lead
    # until step lead_until, then an empty slot
    acc = StockLikeAcc(self.CP, params=params)
    radar = RadarCan()
    rows = []
    for k in range(600):
      t = T0 + k * 10 * MS
      frames = []
      if k % 5 == 0:
        lead = {0: track(3.3, 0.2, 0.0, NEW_SIGNAL_4=2, TRACK_QUALITY=90, MOTION_STATE=2)} if k < lead_until else {}
        frames = lose(k, radar.cycle(lead))
      cs = fake_cs(v=0.0)
      acc.update_inputs([(t, frames)], cs, cs.out)
      acc.step(fake_cc(set_speed=25.0, gap=2), cs, run_law=k % 2 == 0)
      if k % 2 == 0:
        o = acc.output
        rows.append((k, acc.selector_target.present, o.stop_req, o.a_req_raw, o.a_req_value, acc.acc_faulted))
    return rows

  def test_standstill_hold(self):
    # one lost frame of the target's slot: the target and the hold stay (before: StopReq 1 -> 0 for 0.26 s)
    rows = self.standstill(lambda k, frames: frames[1:] if k == 300 else frames)
    held = [r for r in rows if r[0] >= 200]
    self.assertTrue(all(r[1] and r[2] and r[3] == 0.0 and r[4] == 0.0 and not r[5] for r in held))
    # 0.35 s without radar frames: the radar goes stale, the law has no target; the hold stays (hold_without_target)
    rows = self.standstill(lambda k, frames: [] if 300 <= k < 335 else frames)
    held = [r for r in rows if r[0] >= 200]
    self.assertTrue(all(r[2] and r[3] == 0.0 and r[4] == 0.0 and not r[5] for r in held))
    # the lead's track ends (the lead turns away; the radar reports the slot empty): no target, the hold stays
    # (hold_without_target); with it off, the reference's hold ends and the car would drive off toward the set speed
    rows = self.standstill(lambda k, frames: frames, lead_until=300)
    held = [r for r in rows if r[0] >= 200]
    self.assertFalse(any(r[1] for r in rows if r[0] >= 310))
    self.assertTrue(all(r[2] and r[3] == 0.0 and r[4] == 0.0 and not r[5] for r in held))
    rows = self.standstill(lambda k, frames: frames, StockAccParams(hold_without_target=False), lead_until=300)
    self.assertFalse(rows[-1][2])
    self.assertGreater(rows[-1][4], 0.5)


class TestTrackRestart(unittest.TestCase):
  """The radar restarts the target's track id while the ego closes on a stopped lead above V_STAND (task 5 of 2026-12-18):
  the real mode (parsers, selector, law, shaping) on packed radar frames, with the ideal car of TestLostRadarFrame. Without
  the reference's carry-over (rule 6, RS_T 0) the restarted track has never moved and is not taken above 15 m/s."""

  def setUp(self):
    self.CP = make_ci().CP

  def approach(self, handover=False, stall_s=0.0, selector=None):
    # ego at 20 m/s, a lead 120 m ahead at 8 m/s brakes at 4 m/s^2 to a stop; the stopped lead is classed stationary. The
    # event comes when the lead has stopped, with the ego above 16 m/s:
    #   handover: the radar opens a second track on the lead in another slot (0.5 m beside, classed stationary, quality 37);
    #     0.4 s later the first track ends (its slot empty) and the second goes on (the 12-17 event, route 000001e7 seg 14);
    #   stall_s: card stalls for stall_s (no card step; the CAN of the stall arrives with the next step, the parser takes
    #     snapshots of the newest 4 radar cycles only, so the gap restarts every track id)
    acc = StockLikeAcc(self.CP, selector=selector)
    radar = RadarCan()
    v, d, lv = 20.0, 120.0, 8.0
    k_event = None
    rows = []
    backlog = []
    for k in range(1600):
      t = T0 + k * 10 * MS
      lv = max(0.0, lv - 4.0 * 0.01) if k >= 40 else lv
      motion = 2 if lv > 0.5 else 1
      if k_event is None and motion == 1 and v > 16.0:
        k_event = k
      frames = []
      if k % 5 == 0:
        tracks = {}
        if not handover or k_event is None or k < k_event + 40:
          tracks[0] = track(d, 0.1, lv - v, NEW_SIGNAL_4=2, TRACK_QUALITY=90, MOTION_STATE=motion)
        if handover and k_event is not None:
          tracks[4] = track(d, 0.6, lv - v, NEW_SIGNAL_4=2, TRACK_QUALITY=37, MOTION_STATE=1)
        frames = radar.cycle(tracks)
      backlog.append((t, frames))
      if not (stall_s > 0 and k_event is not None and k_event <= k < k_event + round(stall_s / 0.01)):
        cs = fake_cs(v=v)
        acc.update_inputs(backlog, cs, cs.out)
        backlog = []
        acc.step(fake_cc(set_speed=30.0, gap=2), cs, run_law=k % 2 == 0)
        self.assertFalse(acc.acc_faulted)
      v = 0.0 if acc.output.stop_req else max(0.0, v + acc.tuning.actual_accel * 0.01)
      d += (lv - v) * 0.01
      rows.append((acc.selector_target.present, acc.selector_target.track_id, acc.output.a_req_value, v, d))
    return k_event, rows

  def check_kept(self, k_event, rows, k_new):
    first = next(k for k, r in enumerate(rows) if r[0])
    self.assertLess(first, k_event)
    self.assertTrue(all(r[0] for r in rows[first:]))  # the target stays
    self.assertNotEqual(rows[k_new][1], rows[k_event - 1][1])  # ... on the new track id
    self.assertTrue(all(r[1] == rows[k_new][1] for r in rows[k_new:]))
    # the stop is completed: about 4.6 m behind the lead, as without the event
    stop = next(k for k, r in enumerate(rows) if r[3] == 0.0)
    self.assertGreater(rows[stop][4], 4.0)
    self.assertGreater(min(r[4] for r in rows), 4.0)
    _, plain = self.approach()
    self.assertAlmostEqual(rows[-1][4], plain[-1][4], delta=0.5)

  def test_second_track_takes_over(self):
    k_event, rows = self.approach(handover=True)
    self.assertGreater(rows[k_event][3], 16.0)
    self.check_kept(k_event, rows, k_event + 45)  # the first radar cycle without the first track: within 50 ms
    # without the carry-over the target is dropped at the handover and the car does not stop
    k_event, rows = self.approach(handover=True, selector=StockTargetSelector({"RS_T": 0.0}))
    self.assertFalse(any(r[0] for r in rows[k_event + 45:]))

  def test_card_stall_restarts_the_ids(self):
    # a card stall of 0.45 s: every track id restarts; the carry-over moves the target to the lead's new track id
    k_event, rows = self.approach(stall_s=0.45)
    self.check_kept(k_event, rows, k_event + 45)
    k_event, rows = self.approach(stall_s=0.45, selector=StockTargetSelector({"RS_T": 0.0}))
    self.assertFalse(any(r[0] for r in rows[k_event + 45:]))


class TestCarryOverScenarios(unittest.TestCase):
  """The selector's carry-over (rule 6, version 2.1) through the whole mode: packed radar frames at 20 Hz, card steps at
  100 Hz, the ideal car of TestLostRadarFrame (third review of 2026-12-18, findings 1 and 3; its scripts carry_roadside.py
  and carry_wrong_track.py)."""

  def setUp(self):
    self.CP = make_ci().CP

  def run_scene(self, scene, n, v0, selector=None):
    # scene(k, v) -> radar tracks {slot: signals} on radar cycles (k % 5 == 0), else None
    acc = StockLikeAcc(self.CP, selector=selector)
    radar = RadarCan()
    v = v0
    rows = []
    for k in range(n):
      tracks = scene(k, v)
      frames = radar.cycle(tracks) if tracks is not None else []
      cs = fake_cs(v=v)
      acc.update_inputs([(T0 + k * 10 * MS, frames)], cs, cs.out)
      acc.step(fake_cc(set_speed=30.0, gap=2), cs, run_law=k % 2 == 0)
      self.assertFalse(acc.acc_faulted)
      v = 0.0 if acc.output.stop_req else max(0.0, v + acc.output.a_req_value * 0.01)
      sel = acc.selector_target
      rows.append((k, v, sel.present, sel.d_rel))
    return rows

  def roadside(self, y_obj, carry=True):
    # ego 25 m/s; a slow lead (1 m/s) 100 m ahead turns right at 1.2 m/s; its track ends 1.5 m right of the ego line. A car
    # parked at the right edge (y_obj, never moving, lane flag 0) has a track from 0.3 s before that
    st = dict(d=100.0, y=0.1, k_end=None, obj_d=None, d_obj=[])

    def scene(k, v):
      if k > 0:
        st['d'] += (1.0 - v) * 0.01
        if st['obj_d'] is not None:
          st['obj_d'] -= v * 0.01
      st['y'] -= 1.2 * 0.01
      if st['k_end'] is None and st['y'] <= -1.5 and k % 5 == 0:
        st['k_end'] = k
      if st['obj_d'] is None and st['y'] <= -1.5 + 0.36 and k % 5 == 0:
        st['obj_d'] = st['d'] + 1.0
      st['d_obj'].append(st['obj_d'])
      if k % 5:
        return None
      tracks = {}
      if st['k_end'] is None:
        tracks[0] = track(st['d'], st['y'], 1.0 - v, NEW_SIGNAL_4=2, TRACK_QUALITY=90, MOTION_STATE=2, AGE=100)
      if st['obj_d'] is not None and st['obj_d'] > 1.0:
        tracks[6] = track(st['obj_d'], y_obj, -v, NEW_SIGNAL_4=0, TRACK_QUALITY=90, MOTION_STATE=1, AGE=50)
      return tracks

    rows = self.run_scene(scene, 900, 25.0, selector=None if carry else StockTargetSelector({"RS_T": 0.0}))
    return st, rows

  def test_no_carry_over_to_a_parked_car_beside_the_path(self):
    for y_obj in (-1.8, -2.0):
      st, rows = self.roadside(y_obj)
      ke = st['k_end']
      self.assertGreater(rows[ke][1], 20.0)
      # the parked car is never the target (version 2: from 68 m on, the ego braked for it): no target after the lead's track
      self.assertTrue(rows[ke - 1][2])
      self.assertFalse(any(r[2] for r in rows[ke:]), y_obj)
      # the ego slows no more than without the carry-over
      _, plain = self.roadside(y_obj, carry=False)
      self.assertEqual(min(r[1] for r in rows[ke:]), min(r[1] for r in plain[ke:]), y_obj)

  def test_carry_over_beside_a_second_track(self):
    # ego 20 m/s; a lead 100 m ahead at 8 m/s brakes at 4 m/s^2 to a stop and is then classed stationary. At the first cycle
    # with the lead stopped and the ego above 16 m/s its track ends; the lead returns 2 cycles later as a new track. A second
    # stationary track 2.9 m beyond the lead (0.5 m beside, quality 37) started 1 s before the loss
    st = dict(lv=8.0, gap=100.0, ke=None, gaps=[])

    def scene(k, v):
      if k > 0:
        st['gap'] += (st['lv'] - v) * 0.01
      if k >= 40:
        st['lv'] = max(0.0, st['lv'] - 4.0 * 0.01)
      lv, d = st['lv'], st['gap']
      st['gaps'].append(d)
      motion = 2 if lv > 0.5 else 1
      if st['ke'] is None and motion == 1 and v > 16.0 and k % 5 == 0:
        st['ke'] = k
      if k % 5:
        return None
      ke = st['ke']
      tracks = {}
      if ke is None or k < ke:
        tracks[2] = track(d, 0.1, lv - v, NEW_SIGNAL_4=2, TRACK_QUALITY=90, MOTION_STATE=motion, AGE=60)
      elif k >= ke + 10:
        tracks[4] = track(d, 0.1, lv - v, NEW_SIGNAL_4=2, TRACK_QUALITY=90, MOTION_STATE=1, AGE=min(255, 1 + (k - ke) // 5))
      if ke is not None and k >= ke - 20:
        tracks[0] = track(d + 2.9, 0.6, lv - v, NEW_SIGNAL_4=2, TRACK_QUALITY=37, MOTION_STATE=1, AGE=min(255, 1 + (k - ke + 20) // 5))
      return tracks

    rows = self.run_scene(scene, 1600, 20.0)
    ke = st['ke']
    after = [r for r in rows[ke + 30:] if r[0] % 5 == 0]  # radar cycles (the target is held between them)
    # known behavior of version 2.1 (task 8 of 2026-12-18, open): the lead's new track is not in the path by itself before
    # the second track is carried (both stationary, ego above V_STAND); the best-match choice does not come into play. The
    # target is the second track, 2.9 m beyond the lead: the ego stops about 1.5 m behind the lead (4.4 m as the target)
    self.assertTrue(all(r[2] and abs(r[3] - st['gaps'][r[0]] - 2.9) < 0.2 for r in after))
    self.assertTrue(rows[-1][1] == 0.0 and 1.0 < st['gaps'][-1] < 2.0)


class TestPartlySilentRadar(unittest.TestCase):
  """Radar frames 0x210-0x21E lost or failing their checksum while 0x21F still completes the cycles (third review of
  2026-12-18, finding 2; its proofs partial_radar.py and lost_run.py). Each of the 16 frames has its own time of last valid
  arrival; the radar is stale when one is older than radar_stale_s (0.3 s), an input fault rises after radar_fault_s (1.0 s).
  The real mode on packed radar frames, the ideal car of TestLostRadarFrame; openpilot stays engaged through an input fault
  here (in the car the fault disengages it)."""

  def setUp(self):
    self.CP = make_ci().CP

  def follow(self, how, back_at=None, n=700, again=None):
    # ego at 20 m/s follows a lead 30 m ahead at 18 m/s. From step 300 (3.0 s) the frames 0x210-0x21E of every cycle are lost
    # (how 'drop') or fail their checksum ('corrupt'); 0x21F arrives. They come back at step back_at; again: (start, end) steps
    # of a second loss
    acc = StockLikeAcc(self.CP)
    radar = RadarCan()
    v, d = 20.0, 30.0
    rows = []
    for k in range(n):
      t = T0 + k * 10 * MS
      frames = []
      if k % 5 == 0:
        frames = radar.cycle({0: track(d, 0.1, 18.0 - v, NEW_SIGNAL_4=2, TRACK_QUALITY=90, MOTION_STATE=2)})
        if (k >= 300 and (back_at is None or k < back_at)) or (again is not None and again[0] <= k < again[1]):
          if how == 'drop':
            frames = frames[-1:]
          else:
            frames = [(a, dat if a == 0x21F else dat[:9] + bytes([dat[9] ^ 0xFF]) + dat[10:], bus) for a, dat, bus in frames]
      cs = fake_cs(v=v)
      acc.update_inputs([(t, frames)], cs, cs.out)
      acc.step(fake_cc(set_speed=30.0, gap=2), cs, run_law=k % 2 == 0)
      self.assertFalse(acc.faulted)
      v = 0.0 if acc.output.stop_req else max(0.0, v + acc.output.a_req_value * 0.01)
      d += (18.0 - v) * 0.01
      rows.append((acc.radar_stale, acc.input_fault, acc.output.a_req_raw, acc.output.a_req_value, acc.inputs.radar_frame,
                   acc.selector_target.present))
    return acc, rows

  def test_partly_silent_radar(self):
    for how in ('drop', 'corrupt'):
      acc, rows = self.follow(how)
      # the last valid arrival of 0x210-0x21E: step 295. The cycles still complete (cycle age below one cycle), the parser
      # carries the target's slot for two cycles, then the radar reports no track
      self.assertTrue(all(r[5] for r in rows[100:310]), how)
      self.assertTrue(rows[-1][4].age_s < 0.06 and rows[-1][4].tracks == (), how)
      self.assertEqual(rows[-1][4].oldest_frame, 0x210, how)
      # stale after 0.3 s (step 325 is the boundary), from then on no positive request
      self.assertFalse(any(r[0] for r in rows[:325]), how)
      self.assertTrue(all(r[0] for r in rows[326:]), how)
      self.assertTrue(all(r[2] <= 0.0 and r[3] <= 0.0 for r in rows[326:]), how)
      # input fault after 1.0 s (step 395 is the boundary)
      self.assertFalse(any(r[1] for r in rows[:395]), how)
      self.assertTrue(all(r[1] for r in rows[396:]), how)
      self.assertTrue("frame 0x210 without a valid arrival" in acc.input_fault_reason, acc.input_fault_reason)
    # the frames come back at step 500: the fault clears after input_recover_s (2.0 s) of all frames healthy
    acc, rows = self.follow('drop', back_at=500, n=760)
    self.assertTrue(all(r[1] for r in rows[396:700]))
    self.assertFalse(any(r[1] or r[0] for r in rows[701:]))
    # ... and a second loss of 0.5 s during the recovery (stale, below the fault age) starts the 2.0 s again
    acc, rows = self.follow('drop', back_at=500, n=900, again=(560, 610))
    self.assertTrue(all(r[0] for r in rows[586:610]))
    self.assertTrue(all(r[1] for r in rows[396:810]))
    self.assertFalse(any(r[1] for r in rows[811:]))

  def approach(self, n_lost):
    # TestLostRadarFrame.approach with the target's frame 0x210 lost for n_lost cycles in a row (from the first cycle with the
    # lead stopped and classed stationary while the ego is above 16 m/s)
    acc = StockLikeAcc(self.CP)
    radar = RadarCan()
    v, d, lv = 20.0, 120.0, 8.0
    k0 = None
    rows = []
    for k in range(1600):
      t = T0 + k * 10 * MS
      lv = max(0.0, lv - 4.0 * 0.01) if k >= 40 else lv
      motion = 2 if lv > 0.5 else 1
      frames = []
      if k % 5 == 0:
        frames = radar.cycle({0: track(d, 0.1, lv - v, NEW_SIGNAL_4=2, TRACK_QUALITY=90, MOTION_STATE=motion)})
        if k0 is None and motion == 1 and v > 16.0:
          k0 = k
        if k0 is not None and k < k0 + 5 * n_lost:
          frames = frames[1:]
      cs = fake_cs(v=v)
      acc.update_inputs([(t, frames)], cs, cs.out)
      acc.step(fake_cc(set_speed=30.0, gap=2), cs, run_law=k % 2 == 0)
      v = 0.0 if acc.output.stop_req else max(0.0, v + acc.output.a_req_value * 0.01)
      d += (lv - v) * 0.01
      rows.append((acc.selector_target.present, acc.radar_stale, acc.input_fault, acc.output.a_req_value, v, d))
    return k0, rows

  def test_target_frame_lost_for_n_cycles(self):
    _, plain = self.approach(0)
    # from 3 cycles on the parser gives the lead a new track id when its frame returns. Version 2.1 of the selector carries the
    # target to it only once that new track is in the path by itself (a stopped car above V_STAND, rule 6): T_IN later
    for n_lost, no_target_cycles, stale_s in ((1, 0, 0.0), (2, 0, 0.0), (3, 6, 0.0), (6, 9, 0.05), (15, 18, 0.50)):
      k0, rows = self.approach(n_lost)
      self.assertGreater(rows[k0][4], 16.0)
      self.assertEqual(sum(1 for r in rows[k0:] if not r[0]) // 5, no_target_cycles, n_lost)
      # the radar is stale from 0.3 s after the last valid arrival (step k0 - 5) until the frame is back
      stale = [k for k, r in enumerate(rows) if r[1]]
      self.assertAlmostEqual(len(stale) * 0.01, stale_s, delta=0.015, msg=n_lost)
      if stale:  # (0.3 s exactly: stale or not by the float rounding of the CAN time difference)
        self.assertTrue(stale[0] in (k0 - 5 + 30, k0 - 5 + 31), n_lost)
        self.assertEqual(stale[-1], k0 + 5 * n_lost - 1, n_lost)
      self.assertFalse(any(r[2] for r in rows), n_lost)
      # the stop is completed as without the loss
      self.assertGreater(min(r[5] for r in rows), 4.0, n_lost)
      self.assertAlmostEqual(rows[-1][5], plain[-1][5], delta=0.5)
      if n_lost <= 2:
        self.assertTrue(all(r[0] for r in rows[k0:]))
      if n_lost <= 3:
        # up to 0.15 s: the same on every step as with the radar judged by its cycle age alone (before the per-frame timer)
        with mock.patch.object(RadarFrame, 'health_age_s', property(lambda f: f.age_s)):
          self.assertTrue(rows == self.approach(n_lost)[1], n_lost)
    # known gap of version 2.1 (task 8 of 2026-12-18, open): 16-19 cycles (0.80-0.95 s). The new track is not in the path by
    # itself before the carry-over window (RS_T) closes, the stopped lead is not taken again above V_STAND, and the loss is too
    # short for the input fault: no target to the end (in this ideal car the ego does not stop)
    for n_lost in (16, 19):
      k0, rows = self.approach(n_lost)
      self.assertFalse(any(r[0] for r in rows[k0 + 10:]), n_lost)  # (two cycles carried by the parser)
      self.assertFalse(any(r[2] for r in rows), n_lost)
    # 21 cycles (1.05 s): an input fault 1.0 s after the last valid arrival (in the car openpilot disengages with an alert)
    k0, rows = self.approach(21)
    fault = [k for k, r in enumerate(rows) if r[2]]
    self.assertTrue(fault[0] in (k0 - 5 + 100, k0 - 5 + 101), fault[0] - k0)


if __name__ == "__main__":
  unittest.main()
