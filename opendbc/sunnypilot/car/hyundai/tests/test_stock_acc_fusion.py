"""
Tests of the camera fusion of the tuned cruise (controller 3): stock_acc/fusion.py, its parameters, and its reach through the car
controller. The frozen copy (controller 2) must ignore CarControlSP.leadOne entirely.
"""
import dataclasses
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from opendbc.car import structs
from opendbc.sunnypilot.car.hyundai.stock_acc.fusion import FUSE_GAP_S, FUSE_KEEP_S, FUSE_STALE_S, CommaLead, FusedTargetSelector, \
                                                           read_comma_lead
from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import CamFrame, CamObject, Cruise, Ego, RadarFrame, RadarTrack
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNABLE, TUNED_PARAMS, apply_live_tune
from opendbc.sunnypilot.car.hyundai.stock_acc.target import CAM_INLANE, StockTargetSelector, TargetSource
from opendbc.sunnypilot.car.hyundai.tests import test_stock_acc_freeze as freeze
from opendbc.sunnypilot.car.hyundai.tests.test_stock_acc_tuned import make_car

T0 = 1_000_000_000_000
MS = 1_000_000


def rtrack(tid, d, y=0.0, v=0.0, motion=2, lane=2, q=90, valid=True):
  return RadarTrack(slot=tid % 32, track_id=tid, valid=valid, d_rel=d, y_rel=y, v_rel=v, motion_state=motion, lane_flag=lane, age=10,
                    state=3, state_raw=3, state_alt=0, track_quality=q)


def cam_obj(d, y=0.0, v=0.0, status=CAM_INLANE, slot=0):
  return CamObject(slot=slot, t_nanos=1, status=status, age=10, d_rel=d, y_rel=y, v_rel=v, long_dist_raw=0, lat_dist_raw=0,
                   rel_speed_raw=0, byte_2=0, byte_3=0)


def lead(d, v=-3.0, y=0.0, prob=0.9, radar=False, present=True):
  return CommaLead(present, d, y, v, prob, radar)


class Run:
  """feeds one selector one radar cycle (50 ms) per call; the lead changes a little each cycle (a live radard's values are never equal)"""

  def __init__(self, params=TUNED_PARAMS, fused=True):
    self.sel = FusedTargetSelector(params) if fused else StockTargetSelector()
    self.k = 0

  def step(self, tracks=(), cams=(), ld=None, v=25.0):
    self.k += 1
    t_nanos = T0 + self.k * 50 * MS
    if isinstance(self.sel, FusedTargetSelector):
      self.sel.comma_lead = ld if ld is not None else CommaLead()
      if ld is not None and ld.present:
        self.sel.comma_lead = dataclasses.replace(ld, d_rel=ld.d_rel + 1e-3 * self.k)
    return self.sel.update(t_nanos * 1e-9, RadarFrame(t_nanos=t_nanos, tracks=tuple(tracks)), CamFrame(objects=tuple(cams)),
                           Ego(v_ego=v), Cruise())

  def run(self, n, **kw):
    return [self.step(**kw) for _ in range(n)]


class TestCommaLead(unittest.TestCase):
  def test_read(self):
    ref = SimpleNamespace(dRel=40.0, yRel=0.5, vRel=-2.0, modelProb=0.8, radar=True, status=True)
    self.assertEqual(read_comma_lead(ref), CommaLead(True, 40.0, 0.5, -2.0, 0.8, True))

  def test_unreadable_or_not_finite_is_no_lead(self):
    for ref in (None, {}, SimpleNamespace(), SimpleNamespace(dRel=float("nan"), yRel=0.0, vRel=0.0, modelProb=0.9, radar=False, status=True),
                SimpleNamespace(dRel=1.0, yRel=0.0, vRel=float("inf"), modelProb=0.9, radar=False, status=True)):
      with self.subTest(ref=ref):
        self.assertFalse(read_comma_lead(ref).present)

  def test_real_struct(self):
    c = structs.CarControlSP()
    c.leadOne.dRel, c.leadOne.vRel, c.leadOne.status, c.leadOne.modelProb = 55.0, -1.0, True, 0.9
    out = read_comma_lead(c.leadOne)
    self.assertTrue(out.present)
    self.assertEqual((out.d_rel, out.v_rel, out.model_prob), (55.0, -1.0, 0.9))


class TestCameraLead(unittest.TestCase):
  def test_a_camera_only_lead_is_taken_after_the_persistence_time(self):
    r = Run()
    out = r.run(12, ld=lead(60.0))
    first = next(i for i, t in enumerate(out) if t.present)
    self.assertAlmostEqual((first + 1) * 0.05, TUNED_PARAMS.fuse_take_s, places=6)  # the 6th cycle at 0.3 s
    self.assertEqual(out[first].source, TargetSource.CAMERA)
    self.assertTrue(all(t.present for t in out[first:]))
    self.assertAlmostEqual(out[-1].d_rel, 60.0, delta=1.0)
    # the copy's selector never takes it
    self.assertFalse(any(t.present for t in Run(fused=False).run(12, ld=None)))

  def test_the_persistence_time_is_a_parameter(self):
    for take_s in (0.1, 0.5, 1.0):
      r = Run(dataclasses.replace(TUNED_PARAMS, fuse_take_s=take_s))
      out = r.run(30, ld=lead(60.0))
      first = next(i for i, t in enumerate(out) if t.present)
      self.assertAlmostEqual((first + 1) * 0.05, take_s, places=6)

  def test_a_ghost_shorter_than_the_persistence_time_is_not_taken(self):
    r = Run()
    out = r.run(5, ld=lead(60.0))  # 0.25 s
    out += r.run(10, ld=None)
    out += r.run(5, ld=lead(60.0))  # again 0.25 s, after a gap longer than FUSE_GAP_S
    out += r.run(10, ld=None)
    self.assertFalse(any(t.present for t in out))

  def test_a_gap_up_to_the_hold_time_keeps_the_persistence(self):
    r = Run()
    out = r.run(4, ld=lead(60.0))
    out += r.run(int(FUSE_GAP_S / 0.05), ld=None)
    out += r.run(6, ld=lead(60.0))
    self.assertTrue(out[-1].present)

  def test_a_radar_match_takes_the_radars_values(self):
    r = Run()
    trk = rtrack(7, 62.0, y=0.2, v=-3.4, lane=0, q=10)  # a track the radar selector would not take (lane flag, quality)
    out = r.run(10, tracks=[trk], ld=lead(60.0, v=-1.0))
    t = out[-1]
    self.assertTrue(t.present)
    self.assertEqual((t.source, t.track_id, t.d_rel, t.v_rel), (TargetSource.RADAR, 7, 62.0, -3.4))
    self.assertFalse(any(x.present for x in Run(fused=False).run(10, tracks=[trk])))

  def test_the_radar_lead_of_radard_matches_closely(self):
    r = Run()
    out = r.run(10, tracks=[rtrack(7, 62.0, v=-3.4, lane=0, q=10), rtrack(8, 70.0, v=-3.0, lane=0, q=10)], ld=lead(62.1, v=-3.4, radar=True))
    self.assertEqual(out[-1].track_id, 7)

  def test_low_speed_override_and_low_probability_are_no_camera_lead(self):
    for ld in (lead(30.0, prob=0.0, radar=True), lead(30.0, prob=0.5), lead(30.0, present=False)):
      with self.subTest(ld=ld):
        self.assertFalse(any(t.present for t in Run().run(20, ld=ld)))

  def test_a_stale_lead_is_ignored(self):
    r = Run()
    r.run(10, ld=lead(60.0))
    frozen = lead(60.0)
    out = []
    for _ in range(int(2 * FUSE_STALE_S / 0.05) + 5):
      r.k += 1
      r.sel.comma_lead = frozen  # exactly the same values every cycle
      t_nanos = T0 + r.k * 50 * MS
      out.append(r.sel.update(t_nanos * 1e-9, RadarFrame(t_nanos=t_nanos), CamFrame(), Ego(v_ego=25.0), Cruise()))
    self.assertFalse(out[-1].present)

  def test_the_lead_in_another_lane_is_not_a_lead(self):
    self.assertFalse(any(t.present for t in Run().run(20, ld=lead(60.0, y=2.5))))

  def test_the_nearest_wins_and_the_same_object_is_one(self):
    r = Run()
    near = rtrack(1, 30.0, v=-1.0)  # the radar selector's own target
    out = r.run(20, tracks=[near], ld=lead(31.0, v=-1.0))
    self.assertEqual((out[-1].track_id, out[-1].source), (1, TargetSource.RADAR))
    # a nearer camera lead (a cut-in) beats the radar selector's farther target
    r = Run()
    out = r.run(20, tracks=[rtrack(1, 50.0, v=-1.0)], ld=lead(25.0, v=-2.0))
    self.assertAlmostEqual(out[-1].d_rel, 25.0, delta=1.0)


class TestFarRule(unittest.TestCase):
  FAR = 160.0

  def far(self, **kw):
    trk = rtrack(5, self.FAR, v=-5.0, lane=0, q=30)
    return Run(**{k: v for k, v in kw.items() if k == "params"}), trk

  def test_radar_alone_beyond_120_is_not_taken(self):
    r, trk = self.far()
    self.assertFalse(any(t.present for t in r.run(20, tracks=[trk])))

  def test_comma_camera_alone_beyond_120_is_not_taken(self):
    r, _ = self.far()
    self.assertFalse(any(t.present for t in r.run(20, ld=lead(self.FAR))))

  def test_car_camera_alone_beyond_120_is_not_taken(self):
    r, _ = self.far()
    self.assertFalse(any(t.present for t in r.run(20, cams=[cam_obj(self.FAR * 0.8)])))

  def test_two_cameras_without_a_radar_track_beyond_120_are_not_taken(self):
    r, _ = self.far()
    self.assertFalse(any(t.present for t in r.run(20, ld=lead(self.FAR), cams=[cam_obj(self.FAR * 0.85)])))

  def test_radar_and_comma_camera_beyond_120_are_taken_with_the_radars_values(self):
    r, trk = self.far()
    out = r.run(10, tracks=[trk], ld=lead(self.FAR * 1.05, v=-9.0, radar=False))
    t = out[-1]
    self.assertTrue(t.present)
    self.assertEqual((t.source, t.d_rel, t.v_rel), (TargetSource.RADAR, self.FAR, -5.0))

  def test_radar_and_car_camera_beyond_120_are_taken(self):
    # the car camera reads 18-27 % short beyond 100 m
    for share in (1.0, 0.82, 0.75, 0.72):
      r, trk = self.far()
      out = r.run(10, tracks=[trk], cams=[cam_obj(self.FAR * share)])
      self.assertTrue(out[-1].present, share)
      self.assertEqual(out[-1].d_rel, self.FAR)
    r, trk = self.far()
    # not at its place (and a car-camera object alone is not taken beyond 100 m)
    self.assertFalse(any(t.present for t in r.run(10, tracks=[trk], cams=[cam_obj(105.0)])))
    r, trk = self.far()
    self.assertFalse(any(t.present for t in r.run(10, tracks=[trk], cams=[cam_obj(self.FAR * 0.8, status=0x23)])))  # not in the lane

  def test_three_sensors_needed_with_fuse_far_sensors_3(self):
    params = dataclasses.replace(TUNED_PARAMS, fuse_far_sensors=3)
    r, trk = self.far(params=params)
    self.assertFalse(any(t.present for t in r.run(10, tracks=[trk], ld=lead(self.FAR))))
    r, trk = self.far(params=params)
    self.assertTrue(r.run(10, tracks=[trk], ld=lead(self.FAR), cams=[cam_obj(self.FAR * 0.85)])[-1].present)

  def test_the_reach_is_a_parameter(self):
    params = dataclasses.replace(TUNED_PARAMS, fuse_far_take_m=120.0)  # the copy's reach
    r, trk = self.far(params=params)
    self.assertFalse(any(t.present for t in r.run(10, tracks=[trk], ld=lead(self.FAR))))
    r = Run(dataclasses.replace(TUNED_PARAMS, fuse_far_take_m=150.0))
    self.assertFalse(any(t.present for t in r.run(10, tracks=[rtrack(5, 160.0, v=-5.0)], ld=lead(160.0))))
    r = Run()
    self.assertFalse(any(t.present for t in r.run(10, tracks=[rtrack(5, 210.0, v=-5.0)], ld=lead(210.0))))  # beyond 200 m

  def test_a_target_taken_far_stays_through_a_flicker_of_the_cameras(self):
    r, trk = self.far()
    out = r.run(10, tracks=[trk], cams=[cam_obj(self.FAR * 0.85)])
    self.assertTrue(out[-1].present)
    self.assertEqual(FUSE_KEEP_S, 1.5)
    out = r.run(28, tracks=[trk])  # the cameras let go, the radar track stays (1.4 s)
    self.assertTrue(all(t.present and t.track_id == 5 for t in out))
    out = r.run(10, tracks=[trk])  # but not for good
    self.assertFalse(out[-1].present)

  def test_a_lost_track_ends_a_kept_target(self):
    r, trk = self.far()
    r.run(10, tracks=[trk], cams=[cam_obj(self.FAR * 0.85)])
    out = r.run(10)  # track gone
    self.assertFalse(out[-1].present)


class TestStandingAndCarCamera(unittest.TestCase):
  def test_a_stopped_car_in_the_lane_is_taken_above_the_radar_selectors_speed_limit(self):
    # ego 25 m/s, the track stands (v_rel = -25) and the radar classes it stationary, in the ego lane with good quality
    stopped = rtrack(3, 100.0, y=0.3, v=-25.0, motion=1, lane=2, q=90)
    out = Run().run(10, tracks=[stopped], ld=lead(100.0, v=-14.0))
    self.assertTrue(out[-1].present)
    self.assertEqual((out[-1].track_id, out[-1].v_rel), (3, -25.0))
    self.assertFalse(any(t.present for t in Run(fused=False).run(10, tracks=[stopped])))

  def test_a_standing_track_that_does_not_look_like_a_stopped_car_is_not_matched(self):
    for trk in (rtrack(3, 100.0, y=0.3, v=-25.0, motion=1, lane=0, q=90), rtrack(3, 100.0, y=0.3, v=-25.0, motion=1, lane=2, q=40),
                rtrack(3, 100.0, y=1.9, v=-25.0, motion=1, lane=2, q=90)):
      with self.subTest(trk=trk):
        t = Run().run(10, tracks=[trk], ld=lead(100.0, v=-14.0))[-1]
        self.assertNotEqual(t.source, TargetSource.RADAR)  # falls back to the camera's own values

  def test_a_standing_track_classed_moving_by_the_radar_counts_as_moving(self):
    # the 12-17 queue: the radar class was moving (2) on a stopped car
    t = Run().run(10, tracks=[rtrack(3, 100.0, y=0.3, v=-24.0, motion=2, lane=1, q=31)], ld=lead(100.0, v=-12.0))[-1]
    self.assertEqual((t.source, t.track_id), (TargetSource.RADAR, 3))

  def test_a_car_camera_object_alone_is_taken_up_to_100_m_with_a_speed_from_its_distance(self):
    r = Run()
    out = []
    d = 90.0
    for _ in range(30):
      out.append(r.step(cams=[cam_obj(d, v=+30.0)], v=25.0))  # the camera's own speed field is nonsense and is not used
      d -= 0.05 * 3.0  # closing at 3 m/s
    t = out[-1]
    self.assertTrue(t.present)
    self.assertEqual(t.source, TargetSource.CAMERA)
    self.assertAlmostEqual(t.v_rel, -3.0, delta=0.4)
    self.assertFalse(any(x.present for x in Run().run(20, cams=[cam_obj(110.0)])))

  def test_a_car_camera_object_alone_is_not_taken_when_it_stands_at_highway_speed(self):
    r = Run()
    out = []
    d = 90.0
    for _ in range(30):
      out.append(r.step(cams=[cam_obj(d)], v=25.0))
      d -= 0.05 * 25.0  # closing at the ego speed: the object stands
    self.assertFalse(any(t.present for t in out))

  def test_the_car_camera_can_be_switched_off(self):
    params = dataclasses.replace(TUNED_PARAMS, fuse_car_camera=False)
    self.assertFalse(any(t.present for t in Run(params).run(20, cams=[cam_obj(60.0)])))
    self.assertTrue(any(t.present for t in Run().run(20, cams=[cam_obj(60.0)])))

  def test_the_radar_selector_is_unchanged_inside(self):
    sel = FusedTargetSelector(TUNED_PARAMS)
    base = StockTargetSelector()
    for k in range(40):
      tracks = (rtrack(1, 50.0 - 0.05 * k, v=-1.0),)
      t_nanos = T0 + k * 50 * MS
      args = (t_nanos * 1e-9, RadarFrame(t_nanos=t_nanos, tracks=tracks), CamFrame(), Ego(v_ego=25.0), Cruise())
      self.assertEqual(sel.update(*args), base.update(*args))


class TestParams(unittest.TestCase):
  def test_the_copy_has_the_fusion_off_and_the_tuned_set_has_it_on(self):
    self.assertFalse(DEFAULT_PARAMS.fuse_cameras)
    self.assertFalse(DEFAULT_PARAMS.fuse_car_camera)
    self.assertEqual(DEFAULT_PARAMS.fuse_far_take_m, 120.0)  # the copy's reach
    self.assertTrue(TUNED_PARAMS.fuse_cameras and TUNED_PARAMS.fuse_car_camera)
    self.assertEqual((TUNED_PARAMS.fuse_take_s, TUNED_PARAMS.fuse_far_take_m, TUNED_PARAMS.fuse_far_sensors), (0.3, 200.0, 2))

  def test_live_tune_of_the_fusion(self):
    text = '{"fuse_cameras": false, "fuse_take_s": 0.5, "fuse_far_take_m": 150, "fuse_far_sensors": 3, "fuse_car_camera": false}'
    out = apply_live_tune(TUNED_PARAMS, text)
    self.assertEqual((out.fuse_cameras, out.fuse_take_s, out.fuse_far_take_m, out.fuse_far_sensors, out.fuse_car_camera),
                     (False, 0.5, 150.0, 3, False))

  def test_bad_values_are_ignored_with_one_error_line(self):
    for key, value in (("fuse_take_s", 0.0), ("fuse_take_s", 5.0), ("fuse_take_s", "x"), ("fuse_far_take_m", 100.0), ("fuse_far_take_m", 400.0),
                       ("fuse_far_sensors", 1), ("fuse_far_sensors", 4), ("fuse_far_sensors", 2.5), ("fuse_far_sensors", True),
                       ("fuse_cameras", 1), ("fuse_car_camera", "yes")):
      with self.subTest(key=key, value=value), self.assertLogs("carlog", "ERROR") as cm:
        out = apply_live_tune(TUNED_PARAMS, '{"%s": %s}' % (key, repr(value).replace("'", '"').lower() if isinstance(value, (bool, str)) else value))
        self.assertEqual(out, TUNED_PARAMS)
        self.assertEqual(len(cm.records), 1)
        self.assertEqual(cm.records[0].msg["key"], key)

  def test_every_new_field_is_tunable_and_its_defaults_pass_the_check(self):
    for key in ("fuse_cameras", "fuse_car_camera", "fuse_take_s", "fuse_far_take_m", "fuse_far_sensors"):
      self.assertIn(key, TUNABLE)
      for params in (DEFAULT_PARAMS, TUNED_PARAMS):
        self.assertEqual(TUNABLE[key](getattr(params, key)), getattr(params, key))


_CCSP = structs.CarControlSP


def lead_cc_sp(d, v=-3.0, y=0.0, prob=0.9, radar=False, status=True):
  c = _CCSP()
  c.leadOne.dRel, c.leadOne.yRel, c.leadOne.vRel, c.leadOne.modelProb, c.leadOne.radar, c.leadOne.status = d, y, v, prob, radar, status
  return c


class TestThroughTheCarController(unittest.TestCase):
  """the comma camera's lead reaches the selector through CarControlSP.leadOne; the copy ignores it"""

  def run_window(self, mode, name, lead_fn=None, tune=None):
    """the freeze window `name` through the car interface in `mode`, with CarControlSP.leadOne from lead_fn(step)"""
    data = np.load(freeze.INPUTS)
    steps = freeze.window_steps(data, name)
    counter = [0]
    orig = _CCSP

    def factory():
      c = lead_fn(counter[0]) if lead_fn is not None else orig()
      counter[0] += 1
      return c
    with mock.patch.object(freeze, "make_car", lambda: make_car(mode, tune=tune)), mock.patch.object(structs, "CarControlSP", factory):
      return freeze.run_window(steps)

  def test_the_copy_ignores_the_lead_entirely(self):
    expected = np.load(freeze.EXPECTED)
    for name in ("notarget", "follow"):
      res = self.run_window("1", name, lambda k: lead_cc_sp(30.0 + 0.01 * k, v=-12.0, radar=True))
      out = freeze.pack_output(res)
      for key, arr in out.items():
        self.assertTrue(np.array_equal(arr, expected[f"{name}_{key}"], equal_nan=True), f"{name}.{key}")

  def test_the_copy_does_not_even_store_the_lead(self):
    ci = make_car("1")
    self.assertFalse(ci.CC.stock_acc.params.fuse_cameras)
    ci.CC.lead_one = lead_cc_sp(30.0).leadOne  # what LeadDataCarController.update_lead_data keeps
    with mock.patch.object(ci.CC.stock_acc, "step"):
      ci.CC.update_stock_acc(None, None)
    self.assertIsNone(ci.CC.stock_acc.lead_ref)
    self.assertIsInstance(ci.CC.stock_acc.selector, StockTargetSelector)

  def test_the_tuned_controller_takes_a_camera_lead_where_the_radar_sees_nothing(self):
    # window "notarget": no radar target at 17 m/s; the comma camera shows a slower car at 60 m, 8 m/s closing
    copy = self.run_window("1", "notarget")
    tuned = self.run_window("2", "notarget", lambda k: lead_cc_sp(60.0 - 0.01 * k, v=-8.0))
    col = freeze.STATE_COLS.index("t_present")
    self.assertEqual(copy["states"][:, col].max(), 0.0)
    self.assertGreater(tuned["states"][:, col].max(), 0.0)
    a = freeze.STATE_COLS.index("a_req_value")
    self.assertLess(tuned["states"][:, a].min(), copy["states"][:, a].min() - 0.1)
    self.assertEqual(tuned["states"][:, freeze.STATE_COLS.index("faulted")].max(), 0.0)

  def test_the_tuned_controller_stores_the_lead_reference(self):
    ci = make_car("2")
    ci.CC.lead_one = lead_cc_sp(30.0).leadOne
    with mock.patch.object(ci.CC.stock_acc, "step"):
      ci.CC.update_stock_acc(None, None)
    self.assertIs(ci.CC.stock_acc.lead_ref, ci.CC.lead_one)
    self.assertIsInstance(ci.CC.stock_acc.selector, FusedTargetSelector)

  def test_an_unreadable_lead_never_faults_the_mode(self):
    ci = make_car("2")
    acc = ci.CC.stock_acc
    acc.lead_ref = object()
    self.assertFalse(read_comma_lead(acc.lead_ref).present)
    self.assertFalse(acc.faulted)

  def test_the_cluster_follows_the_fused_target(self):
    tuned = self.run_window("2", "notarget", lambda k: lead_cc_sp(60.0 - 0.01 * k, v=-8.0))
    i = freeze.STATE_COLS.index("t_present")
    j = freeze.STATE_COLS.index("t_d_rel")
    k = int(np.flatnonzero(tuned["states"][:, i] > 0)[-1])
    self.assertAlmostEqual(tuned["states"][k, j], 60.0 - 0.01 * k, delta=4.0)


if __name__ == "__main__":
  unittest.main()
