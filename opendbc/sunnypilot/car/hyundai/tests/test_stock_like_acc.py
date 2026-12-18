"""
Tests of the stock-like cruise scaffold (opendbc/sunnypilot/car/hyundai/stock_acc/).
"""
import copy
import math
import unittest
from dataclasses import replace
from types import SimpleNamespace

from opendbc.can import CANPacker, CANParser
from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.car_helpers import interfaces
from opendbc.car.hyundai.radar_interface import RadarInterface
from opendbc.car.hyundai.values import CAR, CarControllerParams, HyundaiFlags
from opendbc.sunnypilot.car.hyundai.escc import ESCC_MSG
from opendbc.sunnypilot.car.hyundai.stock_acc import stock_like_acc_allowed, stock_like_acc_enabled
from opendbc.sunnypilot.car.hyundai.stock_acc.controller import StockLikeAcc, update_stock_like_acc_inputs
from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import CAMERA_DBC, StockAccInputs
from opendbc.sunnypilot.car.hyundai.stock_acc.law import AccLaw, AccOutput
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, StockAccParams
from opendbc.sunnypilot.car.hyundai.stock_acc.shaping import NonFiniteOutput, shape_output
from opendbc.sunnypilot.car.hyundai.stock_acc.target import NO_TARGET, Target, TargetSelector, TargetSource
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP, RadarType
from opendbc.sunnypilot.car.interfaces import setup_interfaces

PALISADE = CAR.HYUNDAI_PALISADE_2023
RADAR_DBC = "hyundai_radar_210_21f_generated"
LongCtrlState = structs.CarControl.Actuators.LongControlState
MS = 1_000_000  # ns
T0 = 1000 * MS  # CAN times are > 0 (the parsers read a time stamp of 0 as never received)


def palisade_fingerprint(escc: bool = False):
  fp = gen_empty_fingerprint()
  fp[0].update(dict.fromkeys(range(0x210, 0x220), 32))  # radar tracks on bus 0
  fp[2][0x50] = 16  # LKAS from the camera: LKA steering
  if escc:
    fp[1][ESCC_MSG] = 8
  return fp


def make_ci(stock_like: bool = True, alpha_long: bool = True, radar_tracks: int = RadarType.FULL_RADAR, escc: bool = False,
            long_tuning: int = 0, candidate=PALISADE):
  fp = palisade_fingerprint(escc)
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
    self.assertAlmostEqual(t0.rel_accel, -0.5, places=2)
    self.assertAlmostEqual(t0.rel_lat_speed, 0.3, places=2)
    self.assertEqual((t0.track_quality, t0.coast_age, t0.rcs, t0.object_id, t0.age, t0.motion_state, t0.state),
                     (90, 0, 12, 7, 20, 2, 3))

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
    tracks = {0: track(20.0), 2: track(40.0)}
    self.inputs.update([(T0, self.radar.cycle(tracks))])
    frames = self.radar.cycle(tracks)
    bad = bytearray(frames[1][1])  # 0x211 carries slot 2
    bad[9] ^= 0xFF
    frames[1] = (frames[1][0], bytes(bad), frames[1][2])
    self.inputs.update([(T0 + 50 * MS, frames)])
    self.assertEqual([t.slot for t in self.inputs.radar_frame.tracks], [0])

  def test_radar_backlog(self):
    # several cycles in one card step (CAN backlog at start): all counted, the newest one is the snapshot
    packets = [(T0, self.radar.cycle({0: track(10.0), 4: track(20.0)})),
               (T0 + 50 * MS, self.radar.cycle({0: track(11.0)})),
               (T0 + 100 * MS, self.radar.cycle({0: track(12.0), 6: track(33.0)}))]
    self.inputs.update(packets)
    rf = self.inputs.radar_frame
    self.assertEqual((rf.cycles, rf.t_nanos), (3, T0 + 100 * MS))
    self.assertEqual(list(self.inputs.radar.cycle_times), [T0, T0 + 50 * MS, T0 + 100 * MS])
    self.assertEqual([(t.slot, round(t.d_rel, 2)) for t in rf.tracks], [(0, 12.0), (6, 33.0)])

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

  def shape(self, out, long_active=True, gas=False, force_decel=False, planner=0.0, allow_positive=True):
    return shape_output(out, self.P, long_active=long_active, gas_pressed=gas, force_decel=force_decel,
                        planner_accel=planner, allow_positive=allow_positive)

  def test_passthrough_unchanged(self):
    out = AccOutput(-1.234, -0.987, 3.0, 5.0, 0.04, 0.02, True)
    shaped, reset = self.shape(out)
    self.assertEqual(shaped, out)
    self.assertFalse(reset)

  def test_accel_limits(self):
    shaped, _ = self.shape(AccOutput(a_req_raw=-9.0, a_req_value=4.0))
    self.assertEqual((shaped.a_req_raw, shaped.a_req_value), (CarControllerParams.ACCEL_MIN, CarControllerParams.ACCEL_MAX))
    self.assertEqual((self.P.accel_min, self.P.accel_max), (-3.5, 2.0))

  def test_zero_when_inactive_or_gas(self):
    out = AccOutput(a_req_raw=1.5, a_req_value=-2.0, jerk_upper=3.0, jerk_lower=5.0)
    for long_active, gas in ((False, False), (True, True), (False, True)):
      shaped, reset = self.shape(out, long_active=long_active, gas=gas, force_decel=True, planner=-1.0)
      self.assertTrue(reset)
      self.assertEqual((shaped.a_req_raw, shaped.a_req_value), (0.0, 0.0))
      self.assertEqual((shaped.jerk_upper, shaped.jerk_lower), (3.0, 5.0))

  def test_driver_monitoring_escalation(self):
    out = AccOutput(a_req_raw=0.5, a_req_value=-0.2)
    shaped, _ = self.shape(out, force_decel=True, planner=-1.0)
    self.assertEqual((shaped.a_req_raw, shaped.a_req_value), (-1.0, -1.0))
    shaped, _ = self.shape(out, force_decel=True, planner=-0.1)
    self.assertEqual((shaped.a_req_raw, shaped.a_req_value), (-0.1, -0.2))
    shaped, _ = self.shape(out, force_decel=False, planner=-1.0)
    self.assertEqual((shaped.a_req_raw, shaped.a_req_value), (0.5, -0.2))
    shaped, _ = self.shape(out, force_decel=True, planner=-8.0)  # still clipped to the car's limit
    self.assertEqual((shaped.a_req_raw, shaped.a_req_value), (-3.5, -3.5))

  def test_no_positive_request(self):
    shaped, _ = self.shape(AccOutput(a_req_raw=1.0, a_req_value=0.3), allow_positive=False)
    self.assertEqual((shaped.a_req_raw, shaped.a_req_value), (0.0, 0.0))
    shaped, _ = self.shape(AccOutput(a_req_raw=-1.0, a_req_value=-0.3), allow_positive=False)
    self.assertEqual((shaped.a_req_raw, shaped.a_req_value), (-1.0, -0.3))

  def test_jerk_and_comfort_ranges(self):
    shaped, _ = self.shape(AccOutput(jerk_upper=20.0, jerk_lower=-1.0, comfort_upper=3.0, comfort_lower=-0.5))
    self.assertEqual((shaped.jerk_upper, shaped.jerk_lower, shaped.comfort_upper, shaped.comfort_lower), (12.7, 0.0, 1.26, 0.0))

  def test_non_finite(self):
    for bad in (math.nan, math.inf, -math.inf):
      for field in ("a_req_raw", "a_req_value", "jerk_upper", "jerk_lower", "comfort_upper", "comfort_lower"):
        with self.assertRaises(NonFiniteOutput):
          self.shape(replace(AccOutput(), **{field: bad}))
      with self.assertRaises(NonFiniteOutput):
        self.shape(AccOutput(), force_decel=True, planner=bad)


# *** StockLikeAcc with fake CC / CS ***

def fake_cc(enabled=True, long_active=True, accel=0.0, dm=False, set_speed=25.0, gap=2):
  return SimpleNamespace(enabled=enabled, longActive=long_active, driverMonitoringEscalation=dm,
                         actuators=SimpleNamespace(accel=accel), cruiseControl=SimpleNamespace(override=False),
                         hudControl=SimpleNamespace(setSpeed=set_speed, leadDistanceBars=gap))


def fake_cs(v=20.0, gas=False):
  out = SimpleNamespace(vEgo=v, aEgo=0.0, steeringAngleDeg=0.0, gasPressed=gas, brakePressed=False, standstill=False,
                        leftBlinker=False, rightBlinker=False)
  return SimpleNamespace(out=out, adrv_yaw_rate=0.0, main_cruise_enabled=True)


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

  def update(self, t, target, ego, cruise):
    self.calls += 1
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

  def test_step_passes_inputs_and_shapes(self):
    acc = self.make()
    acc.update_inputs([(10 * MS, self.radar.cycle({0: track(30.0)}))])
    acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertFalse(acc.faulted)
    sel = acc.selector.calls[-1]
    self.assertAlmostEqual(sel[0], 0.01)
    self.assertEqual(sel[1].n_valid, 1)
    self.assertEqual((sel[3].v_ego, sel[4].set_speed, sel[4].gap, sel[4].long_active), (20.0, 25.0, 2, True))
    self.assertEqual(acc.target, acc.selector.target)
    self.assertEqual((acc.lead_data.lead_distance, acc.lead_data.lead_rel_speed, acc.lead_data.lead_visible), (30.0, -1.0, True))
    self.assertEqual((acc.tuning.desired_accel, acc.tuning.actual_accel, acc.tuning.jerk_upper), (1.0, 0.8, 3.0))
    # the law runs only on frames that send the cruise frame
    acc.step(fake_cc(), fake_cs(), run_law=False)
    self.assertEqual((acc.law.calls, len(acc.selector.calls)), (1, 2))

  def test_gas_and_inactive_reset_the_law(self):
    acc = self.make()
    acc.update_inputs([(T0, self.radar.cycle({}))])
    acc.step(fake_cc(), fake_cs(gas=True), run_law=True)
    self.assertEqual((acc.tuning.desired_accel, acc.tuning.actual_accel, acc.law.resets), (0.0, 0.0, 1))
    acc.step(fake_cc(long_active=False), fake_cs(), run_law=True)
    self.assertEqual((acc.tuning.desired_accel, acc.law.resets), (0.0, 2))
    acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertEqual((acc.tuning.desired_accel, acc.law.resets), (1.0, 2))

  def test_stale_radar(self):
    acc = self.make()
    acc.update_inputs([(T0, self.radar.cycle({0: track(30.0)}))])
    acc.update_inputs([(T0 + 290 * MS, self.cam.frames({}))])
    acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertFalse(acc.radar_stale)
    self.assertTrue(acc.target.present)

    acc.update_inputs([(T0 + 310 * MS, self.cam.frames({}))])
    acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertTrue(acc.radar_stale)
    self.assertEqual(acc.target, NO_TARGET)
    self.assertFalse(acc.lead_data.lead_visible)
    self.assertEqual((acc.tuning.desired_accel, acc.tuning.actual_accel), (0.0, 0.0))  # no positive request
    self.assertFalse(acc.faulted)

    # more than 1.0 s: a fault only while engaged
    acc.update_inputs([(T0 + 1010 * MS, self.cam.frames({}))])
    acc.step(fake_cc(enabled=False, long_active=False), fake_cs(), run_law=True)
    self.assertFalse(acc.faulted)
    acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertTrue(acc.faulted)
    self.assertTrue("radar" in acc.fault_reason)

    # a fresh cycle does not clear the latch
    acc.update_inputs([(T0 + 1020 * MS, self.radar.cycle({0: track(30.0)}))])
    acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertTrue(acc.faulted)

  def test_never_seen_radar_faults_on_engagement(self):
    acc = self.make()
    acc.update_inputs([(5000 * MS, self.cam.frames({}))])
    acc.step(fake_cc(enabled=False, long_active=False), fake_cs(), run_law=True)
    self.assertFalse(acc.faulted)
    acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertTrue(acc.faulted)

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
        acc.update_inputs([(T0, self.radar.cycle({}))])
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
        self.assertEqual(acc.faulted, expect)

    # a valid radar track resets the timer
    acc = self.make(params=StockAccParams(radar_empty_fault_s=0.5))
    for k in range(30):
      tracks = {0: track(30.0)} if k % 8 == 0 else {}
      acc.update_inputs([(T0 + k * 50 * MS, self.radar.cycle(tracks) + self.cam.frames(objs))])
      acc.step(fake_cc(), fake_cs(), run_law=True)
    self.assertFalse(acc.faulted)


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
                         ("ESCC", dict(escc=True)), ("not blended", dict(candidate=CAR.HYUNDAI_SONATA))):
      with self.subTest(name):
        ci = make_ci(**kwargs)
        self.assertFalse(stock_like_acc_enabled(ci.CP, ci.CP_SP))
        self.assertIsNone(ci.CC.stock_acc)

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
      frames += self.radar.cycle({0: track(d, 0.3, -1.0 + math.cos(k / 200)), 7: track(70.0, 3.5, 2.0), 12: track(25.0, -3.4, 0.0, state=1)})
    if k % 3 == 0:
      frames += self.cam.frames({0: {"STATUS": 0x2D, "AGE": min(k, 255), "LONG_DIST_RAW": 700, "LAT_DIST_RAW": 3, "REL_SPEED_RAW": -100}})
    return [(t, frames)] if frames else []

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


class TestFlagOnEqualsFlagOff(unittest.TestCase):
  def test_frames_identical(self):
    for tuning in (0, 1, 2):  # HyundaiLongitudinalTuning off / dynamic / predictive
      with self.subTest(tuning=tuning):
        ci_off = make_ci(stock_like=False, long_tuning=tuning)
        ci_on = make_ci(stock_like=True, long_tuning=tuning)
        self.assertIsNone(ci_off.CC.stock_acc)
        self.assertIsNotNone(ci_on.CC.stock_acc)
        seq = Sequence()
        n_cruise = 0
        accels = set()
        prev_accel_off = 0.0
        for k in range(seq.n):
          packets = seq.packets(k)
          cs_off, _ = ci_off.update(packets)
          cs_on, _ = ci_on.update(packets)
          self.assertEqual(cs_off.accFaulted, cs_on.accFaulted)
          CC, CC_SP = seq.controls(k)
          now = (k + 1) * 10 * MS
          act_off, sends_off = ci_off.apply(CC, CC_SP, now)
          act_on, sends_on = ci_on.apply(CC, copy.deepcopy(CC_SP), now)
          self.assertEqual(sends_off, sends_on, f"frame {k}")
          # carOutput reports the aReqValue sent; today's path reports its newest value, which goes out on the next
          # even frame: the two differ only on odd frames that update today's 20 Hz tuning
          self.assertAlmostEqual(act_on.accel, ci_on.CC.stock_acc.tuning.actual_accel, places=5)  # carOutput is a float32
          if k % 2 == 0 or k % 5 != 0:
            self.assertEqual(act_off.accel, act_on.accel, f"frame {k}")
          else:
            self.assertEqual(prev_accel_off, act_on.accel, f"frame {k}")
          prev_accel_off = act_off.accel
          n_cruise += sum(1 for addr, _, _ in sends_on if addr == 0x420)
          accels.add(round(act_on.accel, 2))
        self.assertFalse(ci_on.CC.stock_acc.faulted, ci_on.CC.stock_acc.fault_reason)
        self.assertEqual(n_cruise, seq.n // 2)  # SCC11 at 50 Hz
        self.assertGreater(len(accels), 50)  # the sequence really varies the request
        self.assertGreater(ci_on.CC.stock_acc.inputs.radar_frame.cycles, 500)


class TestFaultPath(unittest.TestCase):
  def test_fault_falls_back_and_reports(self):
    ci_off = make_ci(stock_like=False)
    ci_on = make_ci(stock_like=True)

    class Boom(TargetSelector):
      def update(self, *args):
        raise RuntimeError("boom")

    seq = Sequence()
    fault_at = 900
    for k in range(1200):
      if k == fault_at:
        ci_on.CC.stock_acc.selector = Boom()
      packets = seq.packets(k)
      cs_off, _ = ci_off.update(packets)
      cs_on, _ = ci_on.update(packets)
      self.assertEqual(cs_on.accFaulted, k > fault_at, k)  # reported from the next car state on
      self.assertFalse(cs_off.accFaulted)
      CC, CC_SP = seq.controls(k)
      _, sends_off = ci_off.apply(CC, CC_SP, k)
      _, sends_on = ci_on.apply(CC, CC_SP, k)
      self.assertEqual(sends_off, sends_on)  # before the fault the placeholders, after it today's path
    self.assertTrue(ci_on.CC.stock_acc.faulted)
    self.assertFalse(ci_on.CC.stock_acc_active)

  def test_hook_without_mode(self):
    out = structs.CarState()
    update_stock_like_acc_inputs(SimpleNamespace(), [], out)
    self.assertFalse(out.accFaulted)


if __name__ == "__main__":
  unittest.main()
