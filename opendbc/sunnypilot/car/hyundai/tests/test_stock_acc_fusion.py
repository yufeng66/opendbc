"""
Tests of the camera fusion of the tuned cruise (controller 4): stock_acc/fusion.py, its parameters, and its reach through the car
controller. The frozen copy (controller 2) must ignore CarControlSP.leadOne entirely.
"""
import dataclasses
import json
import math
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from opendbc.car import structs
from opendbc.sunnypilot.car.hyundai.stock_acc.fusion import FUSE_GAP_S, FUSE_STALE_S, CommaLead, FusedTargetSelector, \
                                                           read_comma_lead
from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import CamFrame, CamObject, Cruise, Ego, RadarFrame, RadarTrack
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNABLE, TUNED_PARAMS, apply_live_tune
from opendbc.sunnypilot.car.hyundai.stock_acc.target import CAM_INLANE, StockTargetSelector, Target, TargetSource
from opendbc.sunnypilot.car.hyundai.tests import test_stock_acc_freeze as freeze
from opendbc.sunnypilot.car.hyundai.tests.test_stock_acc_tuned import make_car, unbound

T0 = 1_000_000_000_000
MS = 1_000_000
FUSION = "opendbc.sunnypilot.car.hyundai.stock_acc.fusion"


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

  def step(self, tracks=(), cams=(), ld=None, v=25.0, skip_ms=0, yaw_deg=0.0):
    self.k += 1
    self.skipped = getattr(self, "skipped", 0) + skip_ms  # a stall of the car process: the clock jumps
    t_nanos = T0 + self.k * 50 * MS + self.skipped * MS
    if isinstance(self.sel, FusedTargetSelector):
      self.sel.comma_lead = ld if ld is not None else CommaLead()
      if ld is not None and ld.present:
        self.sel.comma_lead = dataclasses.replace(ld, d_rel=ld.d_rel + 1e-3 * self.k)
    return self.sel.update(t_nanos * 1e-9, RadarFrame(t_nanos=t_nanos, tracks=tuple(tracks)), CamFrame(objects=tuple(cams)),
                           Ego(v_ego=v, yaw_rate_deg=yaw_deg), Cruise())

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
  def test_a_two_camera_lead_is_taken_after_the_persistence_time(self):
    r = Run()
    out = r.run(12, ld=lead(60.0), cams=[cam_obj(60.0)], v=15.0)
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
      out = r.run(30, ld=lead(60.0), cams=[cam_obj(60.0)], v=15.0)
      first = next(i for i, t in enumerate(out) if t.present)
      self.assertAlmostEqual((first + 1) * 0.05, take_s, places=6)

  def test_a_ghost_shorter_than_the_persistence_time_is_not_taken(self):
    r = Run()
    cams = [cam_obj(60.0)]
    out = r.run(5, ld=lead(60.0), cams=cams)  # 0.25 s
    out += r.run(10, ld=None, cams=cams)
    out += r.run(5, ld=lead(60.0), cams=cams)  # again 0.25 s, after a gap longer than FUSE_GAP_S
    out += r.run(10, ld=None, cams=cams)
    self.assertFalse(any(t.present for t in out))

  def test_a_gap_up_to_the_hold_time_keeps_the_persistence(self):
    r = Run()
    cams = [cam_obj(60.0)]
    out = r.run(4, ld=lead(60.0), cams=cams)
    out += r.run(int(FUSE_GAP_S / 0.05), ld=None, cams=cams)
    out += r.run(6, ld=lead(60.0), cams=cams)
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
    # a nearer lead of two cameras (a cut-in) beats the radar selector's farther target
    r = Run()
    out = r.run(20, tracks=[rtrack(1, 50.0, v=-1.0)], ld=lead(25.0, v=-2.0), cams=[cam_obj(25.0, v=-2.0)])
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
    self.assertEqual(TUNED_PARAMS.fuse_keep_s, 1.5)
    out = r.run(18, tracks=[trk])  # the cameras let go, the radar track stays (beyond 120 m only KEEP_FAR_S, 1.0 s)
    self.assertTrue(all(t.present and t.track_id == 5 for t in out))
    out = r.run(10, tracks=[trk])  # but not for good
    self.assertFalse(out[-1].present)
    # within the radar selector's reach the keep time of 1.5 s applies
    r = Run()
    near = rtrack(5, 100.0, v=-5.0, lane=0, q=30)
    r.run(10, tracks=[near], cams=[cam_obj(95.0)])
    out = r.run(28, tracks=[near])
    self.assertTrue(all(t.present and t.track_id == 5 for t in out))

  def test_a_lost_track_ends_a_kept_target(self):
    r, trk = self.far()
    r.run(10, tracks=[trk], cams=[cam_obj(self.FAR * 0.85)])
    out = r.run(10)  # track gone
    self.assertFalse(out[-1].present)


class TestStandingAndCarCamera(unittest.TestCase):
  def test_a_stopped_car_in_the_lane_is_taken_above_the_radar_selectors_speed_limit(self):
    # ego 25 m/s, the track stands (v_rel = -25) and the radar classes it stationary, in the ego lane with good quality
    stopped = rtrack(3, 100.0, y=0.3, v=-25.0, motion=1, lane=2, q=90)
    out = Run().run(16, tracks=[stopped], ld=lead(100.0, v=-22.0))  # a standing take at speed waits 0.6 s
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

  def test_two_cameras_without_a_radar_track_are_followed_with_the_nearer_distance_and_the_comma_speed(self):
    # no radar track: the comma camera sees the lead at 60 m, the car camera 4 m nearer (it reads short); speeds agree
    out = Run().run(15, ld=lead(60.0, v=-3.0), cams=[cam_obj(56.0, v=-3.0)], v=10.0)
    t = out[-1]
    self.assertTrue(t.present)
    self.assertEqual(t.source, TargetSource.CAMERA)
    self.assertAlmostEqual(t.d_rel, 56.0, delta=1.2)
    self.assertAlmostEqual(t.v_rel, -3.0, delta=0.2)
    # the car camera closing faster than the comma camera by more than CAMS_V_PICK (and within the agreement window): that speed
    t = Run().run(15, ld=lead(60.0, v=-3.0), cams=[cam_obj(56.0, v=-7.0)], v=10.0)[-1]
    self.assertAlmostEqual(t.v_rel, -7.0, delta=0.2)
    t = Run().run(15, ld=lead(60.0, v=-3.0), cams=[cam_obj(56.0, v=+0.5)], v=10.0)[-1]  # the car camera closing slower: the comma camera's
    self.assertAlmostEqual(t.v_rel, -3.0, delta=0.2)

  def test_two_cameras_that_disagree_are_not_followed(self):
    ld = lead(60.0, v=-3.0)
    for name, cams, v in (('far apart', [cam_obj(30.0, v=-3.0)], 10.0), ('sideways', [cam_obj(60.0, y=2.6, v=-3.0)], 10.0),
                          ('speed (field)', [cam_obj(60.0, v=-15.0)], 10.0), ('speed (slope)', [cam_obj(60.0, v=0.0)], 28.0)):
      with self.subTest(name):
        if name == 'speed (slope)':  # above 20 m/s the car camera's speed is the slope of its own distance: it closes at 12 m/s
          r, out, d = Run(), [], 60.0
          for _ in range(40):
            out.append(r.step(ld=lead(60.0, v=-3.0), cams=[cam_obj(d)], v=v))
            d -= 0.6
          self.assertFalse(out[-1].present)
        else:
          self.assertFalse(any(t.present for t in Run().run(20, ld=ld, cams=cams, v=v)))

  def test_the_car_cameras_slope_reads_short_far_away_and_still_agrees(self):
    # ego 38 m/s, a slow truck at 120 m closing at 36 m/s; the car camera reads 30 % short there (its slope 10.8 m/s slow): the window
    # of the speed check is widened by that bias beyond 70 m
    r, d = Run(), 120.0
    waited = []
    for _ in range(26):
      r.step(ld=lead(d, v=-36.0), cams=[cam_obj(0.70 * d)], v=38.0)
      waited.append(r.sel.comma.t)  # the build-up of the stream (it stands: it needs 0.6 s of consecutive sightings, after the 0.25 s of slope)
      d -= 1.8
    self.assertGreaterEqual(max(waited), 0.45)  # the two cameras agree through the whole window that the bias widens

  def test_one_camera_alone_is_never_followed(self):
    # whatever its speed, distance and the ego speed: the comma camera alone, the car camera alone (both statuses)
    for v in (0.0, 3.0, 6.0, 10.0, 25.0, 33.0):
      for d in (8.0, 30.0, 60.0, 110.0):
        with self.subTest(v=v, d=d):
          r = Run()
          out = r.run(40, ld=lead(d, v=-3.0, y=0.1), v=v)
          out += r.run(40, cams=[cam_obj(d, y=0.1, v=-3.0), cam_obj(d + 20, y=0.5, v=-3.0, status=0x28)], v=v)
          out += r.run(40, cams=[cam_obj(d, y=0.1, v=-3.0, status=0x28)], v=v)
          self.assertFalse(any(t.present for t in out))
    # also a moving car camera object that closes (the old slope source), at a highway speed
    r, d, out = Run(), 90.0, []
    for _ in range(40):
      out.append(r.step(cams=[cam_obj(d)], v=25.0))
      d -= 0.15
    self.assertFalse(any(t.present for t in out))

  def test_the_low_speed_status_counts_as_a_car_camera_sighting_below_10_m_s(self):
    ld = lead(30.0, v=-3.0)
    self.assertTrue(Run().run(20, ld=ld, cams=[cam_obj(30.0, v=-3.0, status=0x28)], v=5.0)[-1].present)
    self.assertFalse(any(t.present for t in Run().run(20, ld=ld, cams=[cam_obj(30.0, v=-3.0, status=0x28)], v=11.0)))
    self.assertFalse(any(t.present for t in Run().run(20, ld=ld, cams=[cam_obj(30.0, v=-3.0, status=0x23)], v=5.0)))  # not in the lane

  def test_a_standing_object_that_two_cameras_see_is_followed_without_a_radar_track(self):
    # route 000001e3: the radar sees nothing and a real car stands in the lane; at 25 m/s, closing at the ego speed
    r, d, out = Run(), 90.0, []
    for _ in range(40):
      out.append(r.step(ld=lead(d, v=-25.0), cams=[cam_obj(d)], v=25.0))
      d -= 1.25
    self.assertTrue(out[-1].present)
    self.assertAlmostEqual(out[-1].v_rel, -25.0, delta=0.5)

  def test_the_car_camera_can_be_switched_off(self):
    params = dataclasses.replace(TUNED_PARAMS, fuse_car_camera=False)
    self.assertFalse(any(t.present for t in Run(params).run(20, ld=lead(60.0), cams=[cam_obj(60.0)])))
    self.assertTrue(any(t.present for t in Run().run(20, ld=lead(60.0), cams=[cam_obj(60.0)])))

  def test_the_radar_selector_is_unchanged_inside(self):
    sel = FusedTargetSelector(TUNED_PARAMS)
    base = StockTargetSelector()
    for k in range(40):
      tracks = (rtrack(1, 50.0 - 0.05 * k, v=-1.0),)
      t_nanos = T0 + k * 50 * MS
      args = (t_nanos * 1e-9, RadarFrame(t_nanos=t_nanos, tracks=tracks), CamFrame(), Ego(v_ego=25.0), Cruise())
      self.assertEqual(sel.update(*args), base.update(*args))


class TestReviewFixes(unittest.TestCase):
  """the gaps that the review of the first version found, each on a synthetic scene (real events: routes 00000120 seg 6-7, 000001e8 seg 11)"""

  REAL = dict(d=81.0, y=-0.5, v=-2.0)

  def real(self, d=81.0):
    return rtrack(8, d, y=-0.5, v=-2.0, motion=2, lane=2, q=90)  # the moving lead that the radar selector follows

  CLUTTER = staticmethod(lambda d=67.0: rtrack(657, d, y=0.1, v=-28.0, motion=1, lane=2, q=90))  # a standing track in the lane

  def test_a_standing_track_is_not_matched_to_a_camera_lead_that_moves(self):
    # radard flips to a vision-only lead 20 % short of the real lead, at the distance of the clutter track (v_ego 28 m/s)
    r = Run()
    out = r.run(40, tracks=[self.real(), self.CLUTTER()], ld=lead(65.0, v=-1.0), v=28.0)
    self.assertTrue(all(t.present and t.track_id == 8 and t.v_rel == -2.0 for t in out[10:]), out[-1])
    self.assertFalse(any(t.track_id == 657 for t in out))

  def test_a_standing_candidate_nearer_than_a_moving_lead_is_not_taken_when_the_skip_is_on(self):
    # the camera lead claims a speed that looks standing and matches the clutter: with CLUTTER_SKIP_CONFIRMED the pick keeps the moving lead
    with mock.patch(FUSION + ".CLUTTER_SKIP_CONFIRMED", True):
      r = Run()
      out = r.run(40, tracks=[self.real(), self.CLUTTER()], ld=lead(66.0, v=-27.5), v=28.0)
    self.assertTrue(all(t.present and t.track_id == 8 for t in out[10:]), out[-1])

  def test_a_standing_radar_track_that_a_camera_confirmed_is_followed_in_front_of_a_moving_lead(self):
    # radar + comma camera agree on the standing track (the user's rule: two of three sensors see it, then react): followed, whatever is beyond
    out = Run().run(40, tracks=[self.real(), self.CLUTTER()], ld=lead(66.0, v=-27.5), v=28.0)
    self.assertEqual((out[-1].track_id, out[-1].d_rel), (657, 67.0))
    # the car camera instead of the comma camera
    stand = rtrack(657, 40.0, y=0.1, v=-12.0, motion=1, lane=2, q=90)
    out = Run().run(40, tracks=[self.real(), stand], cams=[cam_obj(40.0, y=0.1, v=-12.0)], v=12.0)
    self.assertEqual(out[-1].track_id, 657)
    # no camera shows it: the veto drops it, the moving lead stays
    out = Run().run(40, tracks=[self.real(), self.CLUTTER()], v=28.0)
    self.assertEqual(out[-1].track_id, 8)
    # two cameras on a standing object that no radar track shows (no radar measure of it): still skipped as clutter in front of the lead
    out = Run().run(40, tracks=[self.real()], ld=lead(40.0, v=-27.5), cams=[cam_obj(40.0, y=0.0, v=-27.5)], v=28.0)
    self.assertEqual(out[-1].track_id, 8)

  def test_a_taken_stream_does_not_hop_to_another_object_without_a_new_wait(self):
    r = Run()
    a = rtrack(1, 80.0, v=-2.0, lane=0, q=10)  # tracks the radar selector does not take
    b = rtrack(2, 81.0, v=-14.0, lane=0, q=10)  # another object at the same distance, 12 m/s faster closing
    out = r.run(10, tracks=[a], ld=lead(80.0, v=-2.0))
    self.assertEqual(out[-1].track_id, 1)
    out = r.run(10, tracks=[b], ld=lead(81.0, v=-14.0))
    self.assertFalse(any(t.present for t in out[:5]))  # a new wait of 0.3 s
    self.assertEqual(out[-1].track_id, 2)

  def test_the_same_object_on_a_new_track_id_keeps_its_wait(self):
    r = Run()
    out = r.run(10, tracks=[rtrack(1, 80.0, v=-2.0, lane=0, q=10)], ld=lead(80.0, v=-2.0))
    out = r.run(10, tracks=[rtrack(2, 79.9, v=-2.1, lane=0, q=10)], ld=lead(79.9, v=-2.1))  # the radar re-numbered its track
    self.assertTrue(all(t.present for t in out))
    self.assertEqual(out[-1].track_id, 2)

  def test_the_car_camera_slope_is_not_stale_after_a_radar_valued_interval(self):
    # 000001e8 seg 11: the radar track gives the values, then it vanishes; the two cameras go on. The comma camera reads the speed
    # too slow (-1 m/s, the object closes at 5): the car camera's slope, the object's own about -4.5 m/s (it reads 10 % short), is used
    r = Run()
    d, out = 90.0, []
    for k in range(60):
      trk = [rtrack(8, d, y=0.2, v=-5.0, lane=0, q=60)] if k < 30 else []
      out.append(r.step(tracks=trk, ld=lead(d, v=-1.0, y=0.2), cams=[cam_obj(d * 0.9, y=0.2)], v=30.0))
      d -= 0.25
    self.assertTrue(all(t.present for t in out[10:]))  # no drop at the switch from the track's values to the cameras'
    self.assertEqual((out[29].source, out[36].source), (TargetSource.RADAR, TargetSource.CAMERA))  # (the last radar values are held 0.15 s)
    for t in out[40:]:
      self.assertAlmostEqual(t.v_rel, -4.5, delta=0.7)

  def test_the_car_camera_slope_starts_again_after_a_gap_in_time(self):
    for gap_cycles, jump in ((20, 12.0), (8, 5.0)):  # one second, and 0.4 s (inside the 0.8 s window of the slope)
      r = Run()
      d = 90.0
      for _ in range(12):
        r.step(ld=lead(d, v=-3.0), cams=[cam_obj(d)], v=25.0)
        d -= 0.15
      r.k += gap_cycles  # no cycle for a time: the object is nearer by the closing and a little more
      d -= jump
      out = [r.step(ld=lead(d - 0.15 * k, v=-3.0), cams=[cam_obj(d - 0.15 * k)], v=25.0) for k in range(16)]
      # the history of the slope starts again: no stale slope disagrees, and no agreement without a usable speed (0.25 s of history)
      self.assertFalse(any(t.present for t in out[:5]), gap_cycles)
      self.assertTrue(out[-1].present, gap_cycles)
      for t in out:
        if t.present:
          self.assertAlmostEqual(t.v_rel, -3.0, delta=0.6, msg=gap_cycles)

  def test_the_match_keeps_its_track_inside_the_wider_window(self):
    r = Run()
    trk = rtrack(5, 60.0, v=-3.0, lane=0, q=10)
    out = r.run(10, tracks=[trk], ld=lead(71.0, v=-3.0))  # 11 m off: inside the window max(4 m, 20 %) of 14.2 m
    self.assertEqual(out[-1].track_id, 5)
    out = r.run(10, tracks=[trk], ld=lead(76.0, v=-3.0))  # 16 m off: outside the window of 15.2 m, inside 1.6 times of it
    self.assertEqual((out[-1].track_id, out[-1].d_rel), (5, 60.0))
    self.assertTrue(all(t.present for t in out))
    out = r.run(10, tracks=[trk], ld=lead(100.0, v=-3.0), cams=[cam_obj(100.0)])  # too far from the track: the cameras' own values
    self.assertTrue(any(t.present and t.track_id == -1 for t in out))

  def test_a_fresh_match_needs_the_narrow_window(self):
    out = Run().run(10, tracks=[rtrack(5, 60.0, v=-3.0, lane=0, q=10)], ld=lead(76.0, v=-3.0), cams=[cam_obj(76.0)], v=15.0)
    self.assertTrue(out[-1].present)
    self.assertEqual(out[-1].track_id, -1)

  def test_a_moving_track_outside_the_path_is_not_matched_to_a_comma_lead(self):
    sel = FusedTargetSelector(TUNED_PARAMS)
    trk = rtrack(5, 50.0, y=0.5, v=-3.0, lane=0, q=10)
    ld = lead(50.0, v=-3.0, y=0.0)
    self.assertIs(sel._match(ld, (4.0, 0.2), [trk], Ego(v_ego=25.0), 0.0, None), trk)
    # on a bend of 0.01 1/m the path is 12.5 m to the side at 50 m: the track at y 0.5 is far outside it
    self.assertIsNone(sel._match(ld, (4.0, 0.2), [trk], Ego(v_ego=25.0), 0.01, None))

  def test_a_vision_lead_short_of_a_moving_radar_target_is_the_same_object(self):
    # the radar selector follows the lead at 81 m; the vision lead 10-35 % short of it does not replace the radar's values
    for share in (0.9, 0.8, 0.7, 0.66):
      r = Run()
      out = r.run(20, tracks=[self.real()], ld=lead(81.0 * share, v=-1.0), cams=[cam_obj(81.0 * share, y=-0.5)])
      self.assertTrue(all(t.track_id == 8 and t.d_rel == 81.0 for t in out[8:]), share)
    out = Run().run(20, tracks=[self.real()], ld=lead(81.0 * 0.5, v=-1.0), cams=[cam_obj(81.0 * 0.5)])  # a car that cut in: not the same object
    self.assertAlmostEqual(out[-1].d_rel, 40.5, delta=1.0)

  def test_the_hand_over_from_the_comma_stream_to_the_car_stream_loses_no_cycle(self):
    # a radar track that the radar selector does not take: radar + comma camera, then (the comma lead vanishes) radar + car camera
    r, out, d = Run(), [], 80.0
    for k in range(100):
      ld = lead(d, v=-3.0, y=0.1) if not (50 <= k < 56) else None  # the comma lead vanishes for 0.3 s
      out.append(r.step(tracks=[rtrack(5, d, y=0.1, v=-3.0, lane=0, q=10)], cams=[cam_obj(d * 0.97, y=0.1)], ld=ld, v=25.0))
      d -= 0.15
    self.assertTrue(all(t.present for t in out[10:]), ''.join('X' if t.present else '.' for t in out))
    self.assertEqual(out[52].source, TargetSource.RADAR)
    self.assertEqual(out[52].track_id, 5)

  def test_an_exception_in_the_fused_part_gives_the_radar_selectors_target_and_no_fault(self):
    r = Run()
    trk = rtrack(1, 50.0, v=-1.0)
    base = Run(fused=False)
    with mock.patch.object(FusedTargetSelector, "_stream_step", side_effect=RuntimeError("boom")), self.assertLogs("carlog", "ERROR") as cm:
      out = [r.step(tracks=[trk]) for _ in range(12)]
      ref = [base.step(tracks=[trk]) for _ in range(12)]
    self.assertEqual(out, ref)
    self.assertTrue(r.sel.failed)
    self.assertEqual(len(cm.records), 1)  # logged once
    # for the rest of the drive: the fused part does not run again, also after the mock is gone
    out = [r.step(tracks=[trk], ld=lead(25.0, v=-5.0)) for _ in range(12)]
    ref = [base.step(tracks=[trk]) for _ in range(12)]
    self.assertEqual(out, ref)
    r.sel.reset()
    self.assertTrue(r.sel.failed)

  def test_an_exception_does_not_fault_the_mode(self):
    ci = make_car("3")
    acc = ci.CC.stock_acc
    with mock.patch.object(FusedTargetSelector, "_fuse", side_effect=RuntimeError("boom")), self.assertLogs("carlog", "ERROR"):
      acc._select(RadarFrame(t_nanos=T0, tracks=()), Ego(v_ego=25.0), Cruise())
    self.assertFalse(acc.faulted)

  def test_an_absurd_relative_speed_or_a_distance_below_1_m_is_a_read_error(self):
    for ld in (lead(50.0, v=-80.0), lead(50.0, v=120.0), lead(0.5, v=-2.0), lead(0.9, v=-2.0)):
      with self.subTest(ld=ld):
        self.assertFalse(any(t.present for t in Run().run(20, ld=ld)))
    self.assertFalse(any(t.present for t in Run().run(20, cams=[cam_obj(0.5)])))
    self.assertFalse(any(t.present for t in Run().run(20, cams=[cam_obj(1.0)])))
    self.assertTrue(any(t.present for t in Run().run(20, ld=lead(50.0, v=-79.0), cams=[cam_obj(50.0, v=-79.0)], v=10.0)))

  def test_a_lead_3_to_5_m_off_the_centre_line_on_a_bend_is_missed(self):
    # documented limit: FUSE_MAX_Y, 2 m
    for y in (2.5, 3.0, 5.0, -4.0):
      with self.subTest(y=y):
        self.assertFalse(any(t.present for t in Run().run(20, ld=lead(70.0, y=y), cams=[cam_obj(70.0, y=y)])))

  def test_the_wider_window_of_the_car_camera_has_no_jump_at_100_m(self):
    o = cam_obj(0.0)
    edge = []
    for d in (60.0, 70.0, 80.0, 90.0, 99.0, 100.0, 101.0, 110.0, 130.0):
      lo = next(x / 10 for x in range(2000) if FusedTargetSelector._car_agrees(cam_obj(x / 10), d, 0.0))
      edge.append(round(d - lo, 1))
    self.assertEqual(edge, sorted(edge))  # the short side widens steadily from 70 m to 100 m
    self.assertAlmostEqual(edge[0], 9.0, delta=0.2)   # 15 % at 60 m
    self.assertAlmostEqual(edge[1], 10.5, delta=0.2)  # 15 % at 70 m
    self.assertAlmostEqual(edge[5], 33.0, delta=0.2)  # 30 % + 3 m at 100 m
    self.assertAlmostEqual(edge[-1], 42.0, delta=0.2)  # 30 % + 3 m at 130 m
    self.assertLess(edge[5] - edge[4], 3.0)  # no jump at 100 m
    del o

  def test_a_fused_take_is_logged_once_and_at_most_once_a_second(self):
    r = Run()
    with self.assertLogs("carlog", "INFO") as cm:
      cams = [cam_obj(60.0)]
      r.run(8, ld=lead(60.0), cams=cams)  # taken at 0.3 s
      r.run(4, ld=None, cams=cams)  # lost
      r.run(8, ld=lead(60.0), cams=cams)  # taken again within one second: no second line
    lines = [x.msg for x in cm.records if isinstance(x.msg, dict) and x.msg.get("event") == "stock-like cruise fused take"]
    self.assertEqual(len(lines), 1)
    self.assertEqual((lines[0]["source"], lines[0]["radar_track"]), ("comma", None))
    self.assertAlmostEqual(lines[0]["d_rel"], 60.0, delta=1.0)
    r = Run()
    with self.assertLogs("carlog", "INFO") as cm:
      r.run(10, tracks=[rtrack(7, 62.0, v=-3.4, lane=0, q=10)], ld=lead(62.0, v=-3.4))
      r.run(60, ld=None)
      r.run(10, ld=lead(60.0), cams=[cam_obj(60.0)], v=15.0)
    lines = [x.msg for x in cm.records if isinstance(x.msg, dict) and x.msg.get("event") == "stock-like cruise fused take"]
    self.assertEqual([x["radar_track"] for x in lines], [7, None])

  def test_the_keep_time_is_a_parameter(self):
    for keep in (0.5, 3.0):
      r = Run(dataclasses.replace(TUNED_PARAMS, fuse_keep_s=keep))
      trk = rtrack(5, 100.0, v=-5.0, lane=0, q=30)
      r.run(10, tracks=[trk], cams=[cam_obj(95.0)])
      out = r.run(80, tracks=[trk])
      n = sum(1 for t in out if t.present)
      self.assertAlmostEqual(n * 0.05, keep + 0.15, delta=0.1)  # the keep, then the hold of a short gap
      far = rtrack(5, 160.0, v=-5.0, lane=0, q=30)  # beyond 120 m: at most KEEP_FAR_S
      r = Run(dataclasses.replace(TUNED_PARAMS, fuse_keep_s=keep))
      r.run(10, tracks=[far], cams=[cam_obj(135.0)])
      n = sum(1 for t in r.run(80, tracks=[far]) if t.present)
      self.assertAlmostEqual(n * 0.05, min(keep, 1.0) + 0.15, delta=0.1)


class TestRadarMeasuresCamerasConfirm(unittest.TestCase):
  """the rule of 12-19: the radar measures; a standing radar track is followed only while a camera confirms it (fuse_stand_confirm)"""

  def stopped(self, d=40.0, v=-10.0):
    return rtrack(3, d, y=0.2, v=v, motion=1, lane=2, q=90)  # never seen moving, in the ego lane

  def test_the_copy_takes_a_standing_track_alone_at_low_speed(self):
    out = Run(fused=False).run(15, tracks=[self.stopped()], cams=[cam_obj(40.0, y=0.2, v=-10.0)], v=10.0)  # the radar selector needs a car camera
    self.assertTrue(out[-1].present)

  def test_a_standing_track_without_a_camera_is_not_followed_at_low_speed(self):
    out = Run().run(30, tracks=[self.stopped()], v=10.0)
    self.assertFalse(any(t.present for t in out))
    # a car camera object that matches by its distance but shows a moving object: not a confirmation
    out = Run().run(30, tracks=[self.stopped()], cams=[cam_obj(40.0, y=0.2, v=-1.0)], v=10.0)
    self.assertFalse(any(t.track_id == 3 for t in out))

  def test_a_car_camera_object_outside_the_lane_does_not_confirm(self):
    # the radar selector takes the track with any car camera object that matches it; the fused selector wants the in-lane object
    cams = [cam_obj(40.0, y=0.2, v=-10.0, status=0x23)]
    self.assertTrue(Run(fused=False).run(15, tracks=[self.stopped()], cams=cams, v=10.0)[-1].present)
    self.assertFalse(any(t.present for t in Run().run(30, tracks=[self.stopped()], cams=cams, v=10.0)))

  def test_a_comma_lead_that_stands_confirms_the_standing_track(self):
    out = Run().run(30, tracks=[self.stopped()], ld=lead(41.0, v=-10.0), v=10.0)
    self.assertTrue(out[-1].present)
    self.assertEqual((out[-1].source, out[-1].track_id, out[-1].d_rel, out[-1].v_rel), (TargetSource.RADAR, 3, 40.0, -10.0))  # the radar's values

  def test_a_comma_lead_that_moves_does_not_confirm_the_standing_track(self):
    out = Run().run(30, tracks=[self.stopped()], ld=lead(41.0, v=-1.0), v=10.0)  # a moving car at the spot of a standing track
    self.assertFalse(any(t.track_id == 3 for t in out))

  def test_the_car_camera_confirms_with_its_speed_field_at_low_speed(self):
    r, out, d = Run(), [], 40.0
    for _ in range(40):
      out.append(r.step(tracks=[self.stopped(d, -10.0)], cams=[cam_obj(d, y=0.2, v=-10.0)], v=10.0))
      d -= 0.5  # closing at 10 m/s: standing
    self.assertTrue(out[-1].present)
    self.assertEqual(out[-1].track_id, 3)
    r, out, d = Run(), [], 40.0
    for _ in range(40):
      out.append(r.step(tracks=[self.stopped(d, -10.0)], cams=[cam_obj(d, y=0.2, v=-2.0)], v=10.0))
      d -= 0.1  # closing at 2 m/s: a moving car in front of a standing track
    self.assertFalse(any(t.track_id == 3 for t in out))

  def test_the_confirmation_is_dropped_half_a_second_after_the_camera_lets_go(self):
    r = Run()
    out = r.run(30, tracks=[self.stopped()], ld=lead(41.0, v=-10.0), v=10.0)
    self.assertTrue(out[-1].present)
    out = r.run(20, tracks=[self.stopped()], v=10.0)
    n = sum(1 for t in out if t.present)
    self.assertAlmostEqual(n * 0.05, 0.5 + 0.15, delta=0.1)  # the hold of a short gap, then CONFIRM_HOLD_S of the keep
    self.assertFalse(out[-1].present)

  def test_the_rule_can_be_switched_off(self):
    params = dataclasses.replace(TUNED_PARAMS, fuse_stand_confirm=False)
    out = Run(params).run(30, tracks=[self.stopped()], cams=[cam_obj(40.0, y=0.2, v=-10.0)], v=10.0)
    self.assertTrue(out[-1].present)

  def test_above_16_m_s_a_camera_confirmed_standing_track_is_taken(self):
    stopped = rtrack(3, 90.0, y=0.2, v=-25.0, motion=1, lane=2, q=90)
    out = Run().run(15, tracks=[stopped], ld=lead(91.0, v=-24.0))
    self.assertTrue(out[-1].present)
    self.assertEqual((out[-1].track_id, out[-1].d_rel), (3, 90.0))
    r, d, out = Run(), 90.0, []
    for _ in range(40):  # the car camera alone confirms it by the slope of its own distance (its speed field wraps: not used)
      out.append(r.step(tracks=[rtrack(3, d, y=0.2, v=-25.0, motion=1, lane=2, q=90)], cams=[cam_obj(d * 0.95)], v=25.0))
      d -= 1.25
      if d < 40:
        break
    self.assertTrue(any(t.present and t.track_id == 3 for t in out))
    # a standing track at the spot of a moving car that the car camera shows: not taken
    r, d, out = Run(), 90.0, []
    for _ in range(30):
      out.append(r.step(tracks=[rtrack(3, d, y=0.2, v=-25.0, motion=1, lane=2, q=90)], cams=[cam_obj(d)], v=25.0))
      d -= 0.2
    self.assertFalse(any(t.track_id == 3 for t in out))

  def test_a_standing_track_outside_the_lane_is_not_confirmed(self):
    out = Run().run(30, tracks=[rtrack(3, 40.0, y=0.2, v=-10.0, motion=1, lane=0, q=90)], ld=lead(41.0, v=-10.0), v=10.0)
    self.assertFalse(any(t.track_id == 3 for t in out))

  def test_a_moving_track_in_the_path_is_followed_on_the_radar_alone(self):
    trk = rtrack(4, 60.0, v=-2.0, motion=2, lane=2, q=90)
    for v_ego in (10.0, 28.0):
      out = Run().run(15, tracks=[trk], v=v_ego)
      self.assertEqual((out[-1].source, out[-1].track_id), (TargetSource.RADAR, 4))
    # the radar's distance and speed, never the camera's, while a camera lead sits at the same car
    out = Run().run(15, tracks=[trk], ld=lead(52.0, v=-5.0), v=28.0)
    self.assertEqual((out[-1].d_rel, out[-1].v_rel), (60.0, -2.0))

  def test_a_standing_track_that_was_seen_moving_is_a_moving_track(self):
    # a car that stopped in front of us keeps the radar's moving class: the radar alone follows it
    out = Run().run(15, tracks=[rtrack(4, 40.0, y=0.1, v=-10.0, motion=2, lane=2, q=90)], v=10.0)
    self.assertTrue(out[-1].present)

  def test_the_camera_values_are_the_exception(self):
    # no radar track at the lead's place: the camera's own values (kept conservative: smoothed, after the wait)
    out = Run().run(15, tracks=[rtrack(4, 20.0, y=3.5, v=-2.0)], ld=lead(60.0, v=-3.0), cams=[cam_obj(60.0)], v=25.0)
    self.assertEqual((out[-1].source, out[-1].track_id), (TargetSource.CAMERA, -1))

  def test_the_copys_selector_is_not_vetoed(self):
    sel = FusedTargetSelector(DEFAULT_PARAMS)
    self.assertFalse(sel.params.fuse_stand_confirm)


class TestTwoOfThree(unittest.TestCase):
  """the rule of 12-19: a lead needs two of the three sensors (radar, comma camera, car camera) to agree, except a moving radar track in
  the path, which the radar selector follows alone (the copy's floor: it is never dropped)"""

  def test_a_moving_radar_track_alone_is_followed_and_never_dropped(self):
    r = Run()
    trk = rtrack(4, 60.0, v=-2.0, motion=2, lane=2, q=90)
    out = r.run(20, tracks=[trk], v=28.0)
    # the cameras show up with another object, disagree, vanish: the target stays the radar track
    out += r.run(20, tracks=[trk], ld=lead(40.0, v=-20.0), cams=[cam_obj(40.0, v=-20.0)], v=28.0)
    out += r.run(20, tracks=[trk], cams=[cam_obj(61.0, status=0x23)], v=28.0)
    out += r.run(20, tracks=[trk], v=28.0)
    ref = Run(fused=False).run(80, tracks=[trk], v=28.0)
    self.assertTrue(all(t.present for t in out[8:]))
    self.assertTrue(all(t.track_id == 4 for t in out[8:20] + out[60:]))
    self.assertTrue(all(a.present for a in ref[8:]))

  def test_radar_and_one_camera_follow_a_standing_track_either_camera(self):
    stopped = rtrack(3, 40.0, y=0.2, v=-10.0, motion=1, lane=2, q=90)
    comma = Run().run(30, tracks=[stopped], ld=lead(41.0, v=-10.0), v=10.0)
    car = Run().run(30, tracks=[stopped], cams=[cam_obj(40.0, y=0.2, v=-10.0)], v=10.0)
    for out in (comma, car):
      self.assertTrue(out[-1].present)
      self.assertEqual(out[-1].track_id, 3)
    # radar alone: not followed
    self.assertFalse(any(t.present for t in Run().run(30, tracks=[stopped], v=10.0)))

  def test_radar_and_one_camera_follow_a_lead_the_radar_selector_does_not_take(self):
    trk = rtrack(5, 80.0, v=-3.0, lane=0, q=10)  # the radar selector's lane and quality tests fail
    self.assertFalse(any(t.present for t in Run().run(20, tracks=[trk], v=25.0)))
    self.assertTrue(Run().run(20, tracks=[trk], ld=lead(80.0, v=-3.0), v=25.0)[-1].present)
    self.assertTrue(Run().run(20, tracks=[trk], cams=[cam_obj(78.0)], v=25.0)[-1].present)

  def test_the_override_lead_of_radard_is_not_a_camera_sighting(self):
    # radar = True, probability 0 below 4 m/s: it names a radar point; it counts neither as the comma camera nor confirms by itself
    ld = lead(30.0, v=0.0, prob=0.0, radar=True)
    self.assertFalse(any(t.present for t in Run().run(30, ld=ld, cams=[cam_obj(30.0, status=0x28)], v=2.0)))
    self.assertFalse(any(t.present for t in Run().run(30, tracks=[rtrack(3, 30.0, y=0.2, v=-2.0, motion=1, lane=2, q=90)], ld=ld, v=2.0)))


class TestFourthReview(unittest.TestCase):
  """the findings of the fourth review: the floor must agree with the veto, the lateral tolerance in a bend, the vouch needs the place,
  the keep path gates, the same-object test knows speeds"""

  @staticmethod
  def S(v=10.0):
    return rtrack(3, 30.0, y=0.2, v=-v, motion=1, lane=2, q=90)

  @staticmethod
  def M(v=10.0):
    return rtrack(4, 50.0, y=0.1, v=-v + 8.0, motion=2, lane=2, q=90)

  def test_one_confirming_frame_does_not_let_the_floor_hand_back_the_vetoed_track(self):
    for n in (12, 16, 20):
      with self.subTest(n=n):
        r, out = Run(), []
        for k in range(200):
          cams = [cam_obj(30.0, y=0.2, v=-10.0, status=CAM_INLANE if k % n == 0 else 0x23)]  # one in-lane frame every n cycles
          out.append(r.step(tracks=[self.S(), self.M()], cams=cams, v=10.0))
        self.assertTrue(all(o.present and o.track_id == 4 for o in out[10:]))  # the moving lead all the time, never the standing track
    # control: a confirmation every second cycle is a confirmation: the standing track is followed
    r, out = Run(), []
    for k in range(100):
      out.append(r.step(tracks=[self.S(), self.M()], cams=[cam_obj(30.0, y=0.2, v=-10.0, status=CAM_INLANE if k % 2 == 0 else 0x23)], v=10.0))
    self.assertEqual(out[-1].track_id, 3)

  def test_the_floor_skips_the_vetoed_track_and_the_unconfirmed_standing_ones(self):
    ego, cruise = Ego(v_ego=10.0), Cruise()
    X = rtrack(6, 40.0, y=0.1, v=-10.0, motion=1, lane=2, q=90)  # another standing track in the lane, no camera shows it
    conf = [cam_obj(30.0, y=0.2, v=-10.0)]  # shows S
    sel = FusedTargetSelector(TUNED_PARAMS)
    for k in range(40):  # S confirmed by a camera now: the floor follows it (the floor is the radar selector on the frame it is given)
      radar = RadarFrame(t_nanos=T0 + k * 50 * MS, tracks=(self.S(), X, self.M()))
      tgt = sel._floor_target(k * 0.05, radar, CamFrame(objects=tuple(conf)), ego, cruise, list(radar.tracks), CommaLead(), conf)
    self.assertEqual(tgt.track_id, 3)
    radar = RadarFrame(t_nanos=T0 + 40 * 50 * MS, tracks=(self.S(), X, self.M()))
    tgt = sel._floor_target(2.0, radar, CamFrame(objects=tuple(conf)), ego, cruise, list(radar.tracks), CommaLead(), conf, vetoed_id=3)
    self.assertNotEqual(tgt.track_id, 3)  # the veto dropped S: the floor agrees with it, in that very cycle
    # closed over the whole selector: S vetoed, X unconfirmed too: the moving lead
    cams = [cam_obj(30.0, y=0.2, v=-10.0, status=0x23), cam_obj(40.0, y=0.1, v=-10.0, status=0x23)]  # the radar selector takes either (not in lane)
    ref = Run(fused=False).run(40, tracks=[self.S(), X], cams=cams, v=10.0)
    self.assertEqual(ref[-1].track_id, 3)
    ref = Run(fused=False).run(40, tracks=[X, self.M()], cams=cams, v=10.0)
    self.assertEqual(ref[-1].track_id, 6)  # the copy would follow X
    out = Run().run(40, tracks=[self.S(), X, self.M()], cams=cams, v=10.0)
    self.assertEqual(out[-1].track_id, 4)

  def test_the_kept_standing_track_follows_the_veto_state_not_the_raw_speed(self):
    stand = rtrack(5, 40.0, y=0.1, v=-3.1, motion=1, lane=2, q=90)
    for on, expect in ((False, True), (True, False)):
      sel = FusedTargetSelector(TUNED_PARAMS)
      sel.veto_on = on
      sel.car.last = Target(True, TargetSource.RADAR, 5, 40.0, -3.1)
      sel.car.trk_v = -3.1
      sel.car.keep_s = 0.6  # past the hold of a confirmation flicker
      self.assertEqual(sel._keep_candidate(sel.car, [stand], Ego(v_ego=3.1), 0.0) is not None, expect, on)

  def test_a_standing_track_beside_the_camera_lead_is_not_matched_in_the_default_configuration(self):
    # the f3 geometry without any patch: a parked car at the lane edge (y 1.9, radard's lead) and a standing clutter track C in the lane, 1.8 m
    # to the side and inside the distance window; the moving lead M beyond. The place gate of `_match` (not the vouch) keeps C out.
    C = rtrack(3, 71.5, y=0.1, v=-28.0, motion=1, lane=2, q=90)
    A = rtrack(5, 70.0, y=2.6, v=-28.0, motion=1, lane=0, q=90)
    M = rtrack(4, 100.0, y=0.2, v=-8.0, motion=2, lane=2, q=90)
    for radar in (True, False):
      r = Run()
      out = r.run(60, tracks=[C, A, M], ld=lead(70.0, v=-27.5, y=1.9, radar=radar), v=28.0)
      self.assertEqual(out[-1].track_id, 4, radar)
      self.assertFalse(any(o.present and o.track_id == 3 for o in out), radar)
    # at its own place the standing track is matched (after the wait of a standing take at speed)
    out = Run().run(60, tracks=[C, M], ld=lead(71.0, v=-27.5, y=0.3, radar=True), v=28.0)
    self.assertEqual(out[-1].track_id, 3)

  def test_a_standing_take_at_speed_needs_consecutive_sightings_and_waits_longer(self):
    # an overpass-like standing radar return in the lane at 100 m; the vision lead sees an object at its place
    stand = rtrack(657, 100.0, y=0.1, v=-28.0, motion=1, lane=2, q=90)
    ld = lead(95.0, v=-28.0, y=0.05)
    out = Run().run(40, tracks=[stand], ld=ld, v=28.0)
    self.assertFalse(any(o.present for o in out[:11]))  # not after 0.3 s ...
    self.assertTrue(out[-1].present and out[-1].track_id == 657)  # ... but after 0.6 s of consecutive sightings
    for on, period in ((2, 3), (3, 4), (1, 2), (5, 6)):  # a flicker never builds up the wait
      r, out = Run(), []
      for k in range(40):
        out.append(r.step(tracks=[stand], ld=ld if k % period < on else None, v=28.0))
      self.assertFalse(any(o.present for o in out), (on, period))
    # below 20 m/s, and for a track that moves, the wait stays at fuse_take_s
    out = Run().run(12, tracks=[rtrack(3, 60.0, y=0.1, v=-15.0, motion=1, lane=2, q=90)], ld=lead(58.0, v=-15.0, y=0.05), v=15.0)
    self.assertTrue(out[-1].present)
    out = Run().run(12, tracks=[rtrack(3, 100.0, y=0.1, v=-10.0, motion=2, lane=2, q=90)], ld=lead(98.0, v=-10.0, y=0.05), v=25.0)
    self.assertTrue(out[-1].present)
    # a taken standing lead is held through a flicker as before
    r = Run()
    r.run(40, tracks=[stand], ld=ld, v=28.0)
    out = [r.step(tracks=[stand], ld=ld if k % 3 else None, v=28.0) for k in range(12)]
    self.assertTrue(all(o.present for o in out))

  def test_the_observation_log_of_the_veto_does_not_change_the_output(self):
    # a standing radar-only track at 30 m, closing, quality 90, in the ego lane; a car camera object that is not in the lane (0x23)
    S = rtrack(3, 30.0, y=0.2, v=-10.0, motion=1, lane=2, q=90)
    cams = [cam_obj(30.0, y=0.2, v=-10.0, status=0x23)]
    with self.assertLogs("carlog", "INFO") as cm:
      out = Run().run(60, tracks=[S], cams=cams, v=10.0)
    lines = [x.msg for x in cm.records if isinstance(x.msg, dict) and x.msg.get("event") == "stock-like cruise veto dropped a standing track"]
    self.assertEqual(len(lines), 1)  # once per episode
    self.assertEqual((lines[0]["radar_track"], lines[0]["quality"]), (3, 90))
    with mock.patch.object(FusedTargetSelector, "_observe_veto"):
      ref = Run().run(60, tracks=[S], cams=cams, v=10.0)
    self.assertEqual(out, ref)
    # no line: low quality, far, or not closing
    for trk in (rtrack(3, 30.0, y=0.2, v=-10.0, motion=1, lane=2, q=70), rtrack(3, 45.0, y=0.2, v=-10.0, motion=1, lane=2, q=90),
                rtrack(3, 30.0, y=0.2, v=-10.0, motion=1, lane=1, q=90)):
      with self.assertNoLogs("carlog", "INFO"):
        Run().run(60, tracks=[trk], cams=cams, v=10.0)

  def test_the_car_stream_accepts_a_lead_in_a_bend_far_off_the_centre_line(self):
    # radar lane flag 0 (the radar selector does not take it), the car camera's lane puts the object nearer the centre
    # the tolerance grows only where the path arc (the yaw rate) explains the offset; no bend (yaw 0) and the offset is not explained
    d_arc = StockTargetSelector().p['D_ARC']
    for d, y, dy, bend, expect in ((30.0, 3.0, 1.1, True, True), (20.0, 3.5, 1.2, True, True), (50.0, 3.5, 1.3, True, True), (30.0, 1.0, 1.1, True, False),
                                   (30.0, 3.0, 1.9, True, False), (30.0, 5.0, 1.1, False, False), (50.0, 8.0, 1.3, False, False)):
      with self.subTest(d=d, y=y, dy=dy, bend=bend):
        trk = rtrack(7, d, y=y, v=-5.0, motion=2, lane=0, q=60)
        yaw = math.degrees(2.0 * y / min(d, d_arc) ** 2 * 15.0) if bend else 0.0  # curvature of the arc through (d, y), at 15 m/s
        out = Run().run(40, tracks=[trk], cams=[cam_obj(d * 0.98, y=y - dy, v=-5.0)], v=15.0, yaw_deg=yaw)
        self.assertEqual(out[-1].present and out[-1].track_id == 7, expect)

  def test_the_bend_tolerance_holds_while_the_yaw_rate_lags_behind_the_path(self):
    # round 7: the yaw rate ramps over 1 s while the path ahead already curves (a bend entry): the track 3.5 m off the centre line at 30 m is
    # inside W_OUT + W_D_OUT * d + BEND_PATH_MARGIN (2.0 m) at yaw 0, and a car-camera object 1.1 m from it is followed all through the ramp
    d, y, dy = 30.0, 3.5, 1.1
    yaw_full = math.degrees(2.0 * y / min(d, StockTargetSelector().p['D_ARC']) ** 2 * 15.0)
    trk = rtrack(7, d, y=y, v=-5.0, motion=2, lane=0, q=60)
    cams = [cam_obj(d * 0.98, y=y - dy, v=-5.0)]

    def ramp(n):
      r = Run()
      return [r.step(tracks=[trk], cams=cams, v=15.0, yaw_deg=yaw_full * min(k * 0.05 / 1.0, 1.0)) for k in range(n)]
    out = ramp(60)
    self.assertTrue(all(o.present and o.track_id == 7 for o in out[10:]))
    with mock.patch(FUSION + ".BEND_PATH_MARGIN", 1.0):  # the old margin: not followed while the yaw rate lags
      out = ramp(60)
      self.assertFalse(all(o.present and o.track_id == 7 for o in out[10:30]))

  def test_radard_vouches_only_for_a_track_at_its_own_lateral_place(self):
    # radard's lead is a parked car on the shoulder (y 1.9, matched to its own track A); a standing clutter track C in the lane is within
    # the distance window of it: it is not that car
    C = rtrack(3, 71.5, y=0.1, v=-28.0, motion=1, lane=2, q=90)
    A = rtrack(5, 70.0, y=2.6, v=-28.0, motion=1, lane=0, q=90)
    M = rtrack(4, 100.0, y=0.2, v=-8.0, motion=2, lane=2, q=90)
    with mock.patch(FUSION + ".CLUTTER_SKIP_CONFIRMED", True):
      out = Run().run(60, tracks=[C, A, M], ld=lead(70.0, v=-27.5, y=1.9, radar=True), v=28.0)
      self.assertEqual(out[-1].track_id, 4)
      # the same lead at the clutter's own place vouches for it: a stopped car, followed
      out = Run().run(60, tracks=[C, M], ld=lead(71.0, v=-27.5, y=0.3, radar=True), v=28.0)
      self.assertEqual(out[-1].track_id, 3)

  def test_a_much_slower_nearer_car_is_not_merged_into_a_farther_radar_lead(self):
    # a radar lead at 100 m moving away (+5 m/s); two cameras see a car at 82 m closing at 10 m/s: within the 35 % window by distance
    r, out = Run(), []
    for k in range(14):
      m = rtrack(4, 100.0 + 5.0 * 0.05 * k, y=0.1, v=5.0, motion=2, lane=2, q=90)
      dc = 82.0 - 10.0 * 0.05 * k
      out.append(r.step(tracks=[m], ld=lead(dc, v=-10.0, y=0.0, radar=False), cams=[cam_obj(dc * 0.95, 0.0, -10.0)], v=25.0))
    self.assertEqual((out[-1].source, round(out[-1].v_rel)), (TargetSource.CAMERA, -10))
    self.assertLess(out[-1].d_rel, 80.0)

  def test_the_radar_selectors_nearer_lead_is_not_traded_for_a_farther_object(self):
    # the streams hold track 10 (111 m, moving away); the radar selector follows track 11 (102 m, closing). Track 10 drops out of the radar frame
    # for good: the comma camera's own lead (94 m) is nearer than track 11 and the same object as the car stream's held track 10 (111 m):
    # that pick must not replace track 11, which is nearer than 10
    r, out = Run(), []
    for k in range(30):
      t11 = rtrack(11, 106.0 - 0.18 * k, y=-0.3, v=-3.6, motion=2, lane=2, q=90)
      t10 = rtrack(10, 111.0, y=1.9, v=2.9, motion=2, lane=2, q=90)
      if k < 20:
        out.append(r.step(tracks=[t11, t10], ld=lead(111.0, v=2.9, y=1.9, radar=True), cams=[cam_obj(93.0, 1.9, 2.9)], v=6.6))
      else:
        out.append(r.step(tracks=[t11], ld=lead(94.0, v=3.5, y=1.9, radar=False), cams=[cam_obj(93.0, 1.9, 2.9)], v=6.6))
    self.assertTrue(all(o.present and o.d_rel <= 103.0 for o in out[20:25]), [(o.track_id, round(o.d_rel)) for o in out[20:25]])
    self.assertEqual(out[20].track_id, 11)  # at the drop-out itself

  def test_the_kept_track_passes_the_oncoming_gate_and_must_not_jump_in_speed(self):
    ego = Ego(v_ego=20.0)
    for v_now, v_before, expect in ((-3.0, -3.0, True), (-3.0, -9.0, False), (-35.0, -35.0, False)):
      with self.subTest(v_now=v_now, v_before=v_before):
        sel = FusedTargetSelector(TUNED_PARAMS)
        sel.car.last = Target(True, TargetSource.RADAR, 5, 100.0, v_before)
        sel.car.trk_v = v_before
        cand = sel._keep_candidate(sel.car, [rtrack(5, 100.0, v=v_now, lane=2, q=90)], ego, 0.0)
        self.assertEqual(cand is not None, expect)

  def test_the_stored_speed_of_the_held_track_ends_a_hold_over_a_jump(self):
    # radard's lead at 80 m is matched to track 8 (80 m); the track then reads 64 m and 6 m/s faster closing: another object under the same id
    # (the held window reaches 16 m off the lead only for the same object)
    r = Run()
    trk = rtrack(8, 80.0, v=-3.0, motion=2, lane=0, q=30)
    r.run(10, tracks=[trk], ld=lead(80.0, v=-3.0, radar=True))
    jumped = rtrack(8, 64.0, v=-9.0, motion=2, lane=0, q=30)
    out = r.run(2, tracks=[jumped], ld=lead(80.0, v=-3.0, radar=True))
    self.assertFalse(any(o.present and abs(o.d_rel - 64.0) < 1.0 for o in out))
    r = Run()
    r.run(10, tracks=[trk], ld=lead(80.0, v=-3.0, radar=True))
    out = r.run(4, tracks=[rtrack(8, 64.0, v=-3.0, motion=2, lane=0, q=30)], ld=lead(80.0, v=-3.0, radar=True))  # without the jump: still held
    self.assertTrue(out[-1].present and out[-1].track_id == 8)


class TestThirdReview(unittest.TestCase):
  """the findings of the third review: route 000001c6 seg 9-10 t 7179-7181 (an oncoming radar track matched to the comma lead), scenes h1-h5"""

  def test_an_oncoming_radar_track_is_not_matched_to_the_comma_lead(self):
    # ego 20 m/s; the track is oncoming (absolute speed -14.6 m/s) at 60 m in the lane's lateral window; radard's lead sits on it
    trk = rtrack(4150, 60.0, y=0.3, v=-34.6, motion=2, lane=0, q=30)  # one that the radar selector itself does not take (the copy had no target)
    out = Run().run(40, tracks=[trk], ld=lead(61.0, v=-34.6, y=0.3), v=20.0)
    self.assertFalse(any(t.present for t in out))
    # the same track as the car stream (radar + car camera)
    out = Run().run(40, tracks=[trk], cams=[cam_obj(60.0, y=0.3, v=-34.6)], v=20.0)
    self.assertFalse(any(t.present for t in out))
    # a track that moves away slower than the ego (absolute -1 m/s: nearly standing, not oncoming) is still matched
    slow = rtrack(4151, 60.0, y=0.3, v=-19.0, motion=2, lane=0, q=30)
    self.assertTrue(Run().run(40, tracks=[slow], ld=lead(61.0, v=-19.0, y=0.3), v=20.0)[-1].present)

  def test_the_held_track_passes_the_oncoming_gate_and_must_not_jump_in_speed(self):
    sel = FusedTargetSelector(TUNED_PARAMS)
    ego = Ego(v_ego=20.0)
    ld = lead(80.0, v=-3.0)
    trk = rtrack(8, 62.0, v=-3.0, lane=0, q=10)  # 18 m off the lead: only the held window reaches it
    self.assertIsNone(sel._match(ld, (4.0, 0.2), [trk], ego, 0.0, None))
    self.assertIs(sel._match(ld, (4.0, 0.2), [trk], ego, 0.0, 8, -3.0), trk)
    self.assertIsNone(sel._match(ld, (4.0, 0.2), [trk], ego, 0.0, 8, -9.0))  # its speed jumped by 6 m/s since the last cycle: no hold
    oncoming = rtrack(8, 62.0, v=-35.0, lane=0, q=10)
    self.assertIsNone(sel._match(ld, (4.0, 0.2), [oncoming], ego, 0.0, 8, -35.0))  # held, but oncoming

  def test_the_held_track_of_the_car_stream_must_not_jump_in_speed(self):
    sel = FusedTargetSelector(TUNED_PARAMS)
    ego = Ego(v_ego=15.0)
    trk = rtrack(5, 60.0, y=0.0, v=-3.0, lane=0, q=10)
    o = cam_obj(59.0, y=1.9, v=-3.0)  # 1.9 m sideways: outside 1.4 m at 60 m, inside the held window (x 1.5)
    self.assertIsNone(sel._car_candidate([o], [trk], None, ego, 0.0, 0.0))
    sel.car.trk_id, sel.car.trk_v = 5, -3.0
    self.assertEqual(sel._car_candidate([o], [trk], None, ego, 0.0, 0.0).track_id, 5)
    sel.car.trk_v = -9.0  # the track's speed jumped by 6 m/s since the last cycle
    self.assertIsNone(sel._car_candidate([o], [trk], None, ego, 0.0, 0.0))

  def test_two_cameras_obey_the_120_m_reach_by_the_farther_reading(self):
    for dl, dc, expect in ((140.0, 100.0, False), (150.0, 110.0, False), (160.0, 125.0, False), (110.0, 90.0, True), (120.0, 100.0, True)):
      with self.subTest(dl=dl, dc=dc):
        r, out = Run(), []
        for k in range(30):
          out.append(r.step(ld=lead(dl - 0.5 * k, v=-10.0), cams=[cam_obj(dc - 0.5 * k, v=-10.0)], v=15.0))
        self.assertEqual(any(t.present for t in out[:10]), expect)

  def test_the_veto_does_not_hide_a_moving_radar_lead_behind_it(self):
    # the radar selector takes the standing track S (a car camera object that is not in the lane matches it); the veto drops it; the
    # moving lead M behind it stays the target (the floor: the radar selector without S)
    cams = [cam_obj(30.0, y=0.2, v=-10.0, status=0x23)]
    S = rtrack(3, 30.0, y=0.2, v=-10.0, motion=1, lane=2, q=90)
    M = rtrack(4, 50.0, y=0.1, v=-2.0, motion=2, lane=2, q=90)
    ref = Run(fused=False).run(40, tracks=[S, M], cams=cams, v=10.0)
    only = Run(fused=False).run(40, tracks=[M], cams=cams, v=10.0)
    out = Run().run(40, tracks=[S, M], cams=cams, v=10.0)
    self.assertEqual(ref[-1].track_id, 3)  # the copy follows S
    self.assertEqual([t.present for t in out], [t.present for t in only])
    self.assertEqual((out[-1].track_id, out[-1].d_rel), (4, 50.0))
    # confirmed S: followed (the nearer one)
    out = Run().run(40, tracks=[S, M], cams=[cam_obj(30.0, y=0.2, v=-10.0)], v=10.0)
    self.assertEqual(out[-1].track_id, 3)
    # with the veto off (fuse_stand_confirm = 0) the floor does not run; with it on, it runs warm at every speed, but is used only while vetoed
    off = Run(dataclasses.replace(TUNED_PARAMS, fuse_stand_confirm=False))
    off.run(5, tracks=[S, M], cams=cams, v=10.0)
    self.assertFalse(off.sel.floor_on)
    r = Run()
    out = r.run(5, tracks=[rtrack(3, 30.0, y=0.2, v=-2.0, motion=1, lane=2, q=90), M], cams=[cam_obj(30.0, y=0.2, v=-2.0, status=0x23)], v=2.0)
    self.assertTrue(r.sel.floor_on)  # warm at 2 m/s ...
    self.assertEqual(out[-1].track_id, 3)  # ... but the veto is off: the radar selector's own target

  def test_the_floor_is_warm_at_the_border_and_the_veto_does_not_flap(self):
    S, M = TestFourthReview.S, TestFourthReview.M
    # A: ego ramps 1 -> 8 m/s, S unconfirmed: from the crossing the moving lead follows at once, no empty cycle
    r, ids = Run(), []
    for k in range(160):
      v = min(8.0, 1.0 + 0.045 * k)
      ids.append(r.step(tracks=[S(v), M(v)], cams=[cam_obj(30.0, y=0.2, v=-v, status=0x23)], v=v))
    first = next(k for k, o in enumerate(ids) if o.present and o.track_id == 4)
    self.assertTrue(all(o.present for o in ids[10:]))  # never an empty cycle after the first target
    self.assertTrue(all(o.track_id == 4 for o in ids[first:]))
    self.assertGreaterEqual(1.0 + 0.045 * first, 3.3)  # not before the veto turns on (3.3 m/s)
    # C: creeping 2.8-3.2 m/s: the veto never turns on, the radar selector's target does not flap
    r, ids = Run(), []
    for k in range(160):
      v = 3.0 + 0.2 * math.sin(k * 0.5)
      ids.append(r.step(tracks=[S(v), M(v)], cams=[cam_obj(30.0, y=0.2, v=-v, status=0x23)], v=v))
    self.assertEqual({o.track_id for o in ids[10:]}, {3})
    # a veto that is on stays on down to 2.7 m/s: ego 4 -> 3.0 -> 2.8 keeps M, then 2.6 gives S back
    r = Run()
    r.run(30, tracks=[S(4.0), M(4.0)], cams=[cam_obj(30.0, y=0.2, v=-4.0, status=0x23)], v=4.0)
    out = r.run(10, tracks=[S(3.0), M(3.0)], cams=[cam_obj(30.0, y=0.2, v=-3.0, status=0x23)], v=3.0)
    self.assertTrue(all(o.track_id == 4 for o in out))
    out = r.run(10, tracks=[S(2.8), M(2.8)], cams=[cam_obj(30.0, y=0.2, v=-2.8, status=0x23)], v=2.8)
    self.assertTrue(all(o.track_id == 4 for o in out))
    out = r.run(10, tracks=[S(2.6), M(2.6)], cams=[cam_obj(30.0, y=0.2, v=-2.6, status=0x23)], v=2.6)
    self.assertEqual(out[-1].track_id, 3)

  def test_a_stopped_car_that_radard_matched_is_not_clutter_in_front_of_a_moving_track(self):
    S = rtrack(3, 70.0, y=0.2, v=-28.0, motion=1, lane=2, q=90)
    M = rtrack(4, 100.0, y=1.2, v=-8.0, motion=2, lane=2, q=90)
    with mock.patch(FUSION + ".CLUTTER_SKIP_CONFIRMED", True):
      out = Run().run(60, tracks=[S, M], ld=lead(70.5, v=-27.0, y=0.2, radar=True), v=28.0)
      self.assertEqual((out[-1].track_id, out[-1].d_rel), (3, 70.0))
      # a vision lead (radar = False) that claims a standing speed does not lift the clutter rule: the moving lead stays
      out = Run().run(60, tracks=[S, M], ld=lead(70.5, v=-27.0, y=0.2, radar=False), v=28.0)
      self.assertEqual(out[-1].track_id, 4)

  def test_a_first_sighting_after_a_stall_counts_at_most_a_tenth_of_a_second(self):
    r = Run()
    r.run(10, v=15.0)
    o = r.step(ld=lead(60.0), cams=[cam_obj(58.0)], v=15.0, skip_ms=400)
    self.assertFalse(o.present)
    out = r.run(8, ld=lead(60.0), cams=[cam_obj(58.0)], v=15.0)
    self.assertTrue(out[-1].present)
    self.assertFalse(out[2].present)  # 0.1 s for the stall cycle and 0.05 s each: still short of fuse_take_s
    self.assertTrue(out[3].present)

  def test_a_non_nearest_car_camera_object_without_a_speed_check_does_not_agree_at_highway_speed(self):
    near, far = cam_obj(20.0, y=1.5, v=-3.0), cam_obj(60.0, v=-3.0)
    out = Run().run(40, ld=lead(60.0), cams=[near, far], v=25.0)  # the slope history is the nearest object's
    self.assertFalse(any(t.present for t in out))
    out = Run().run(40, ld=lead(60.0), cams=[far], v=25.0)  # the nearest object itself: its slope is usable after 0.25 s
    self.assertTrue(out[-1].present)
    out = Run().run(40, ld=lead(60.0), cams=[near, far], v=15.0)  # below 20 m/s the speed field is used for every object
    self.assertTrue(out[-1].present)

  def test_the_car_stream_needs_the_track_within_the_measured_lateral_difference(self):
    # (a + b d) clipped to 0.8 .. 2.0 m: 1.1 m at 40 m, 2.0 m from 100 m
    for d, dy, expect in ((40.0, 0.5, True), (40.0, 1.5, False), (100.0, 1.5, True), (100.0, 2.3, False), (10.0, 0.9, False)):
      with self.subTest(d=d, dy=dy):
        trk = rtrack(5, d, y=0.0, v=-3.0, lane=0, q=10)  # a track the radar selector does not take
        out = Run().run(20, tracks=[trk], cams=[cam_obj(d * 0.98, y=dy, v=-3.0)], v=15.0)
        self.assertEqual(out[-1].present and out[-1].track_id == 5, expect)


class TestSecondReview(unittest.TestCase):
  """the findings of the second review (route 000001df seg 1-4: a stopped car 6.5 m ahead, status 0x28 of the car camera, comma lead
  with probability 0; closed-loop scenes s1-s9 of review2)"""

  def stopped(self, d=6.5, tid=11):
    return rtrack(tid, d, y=0.2, v=0.0, motion=1, lane=2, q=90)  # never seen moving, the ego stands

  def test_an_engage_at_standstill_behind_a_stopped_car_holds_the_target(self):
    # the car camera marks its in-lane object 0x28 at low speed; radard's low-speed override sends probability 0
    r, ref = Run(), Run(fused=False)
    cams = [cam_obj(6.1, y=0.09, v=0.0, status=0x28)]
    ld = lead(6.4, v=0.0, y=0.2, prob=0.0, radar=True)
    out = [r.step(tracks=[self.stopped()], cams=cams, ld=ld, v=0.0) for _ in range(40)]
    expect = [ref.step(tracks=[self.stopped()], cams=cams, v=0.0) for _ in range(40)]
    self.assertTrue(expect[-1].present)
    first, first_ref = (next(i for i, t in enumerate(x) if t.present) for x in (out, expect))
    self.assertLessEqual(first - first_ref, 3)  # the camera must confirm for CONFIRM_MIN_S (0.1 s) first
    self.assertTrue(all(t.present for t in out[first:]))
    self.assertEqual(out[-1].track_id, 11)

  def test_the_veto_is_off_below_3_m_s_and_on_above(self):
    # a standing track that the car camera shows only as not in the lane (0x23): the copy follows it; the fused selector follows it too at
    # standstill and creeping, and drops it from 3 m/s
    for v, expect in ((0.0, True), (1.5, True), (2.9, True), (3.0, True), (3.25, True), (3.35, False), (3.5, False), (12.0, False)):  # on above 3.3 m/s
      with self.subTest(v=v):
        trk = rtrack(7, 30.0, y=0.9, v=-v, motion=1, lane=2, q=90)
        cams = [cam_obj(29.8, y=0.8, v=-v, status=0x23)]
        ref = Run(fused=False).run(30, tracks=[trk], cams=cams, v=v)
        out = Run().run(30, tracks=[trk], cams=cams, v=v)
        self.assertTrue(ref[-1].present)
        self.assertEqual(out[-1].present, expect)
        if expect:
          self.assertEqual((out[-1].track_id, out[-1].d_rel), (ref[-1].track_id, ref[-1].d_rel))

  def test_a_kept_standing_track_follows_the_same_limit(self):
    # a taken standing track after the camera lets go: held for the keep time below 3 m/s, for half a second from 3 m/s
    for v, secs in ((2.0, 1.5 + 0.15), (6.0, 0.5 + 0.15)):
      with self.subTest(v=v):
        r = Run()
        trk = rtrack(7, 30.0, y=0.2, v=-v, motion=1, lane=2, q=90)
        r.run(20, tracks=[trk], ld=lead(30.5, v=-v, y=0.2), v=v)
        out = r.run(60, tracks=[trk], v=v)
        self.assertAlmostEqual(sum(1 for x in out if x.present) * 0.05, secs, delta=0.15)

  def test_the_low_speed_status_is_a_confirmation_only_not_a_source(self):
    self.assertFalse(any(t.present for t in Run().run(30, cams=[cam_obj(30.0, status=0x28)], v=3.0)))
    # a 0x28 object that shows a moving object does not confirm; above 10 m/s of ego speed 0x28 does not count
    for v, ov in ((0.0, 6.0), (11.0, -11.0)):
      with self.subTest(v=v):
        trk = rtrack(11, 30.0, y=0.2, v=-v, motion=1, lane=2, q=90)
        cams = [cam_obj(29.7, y=0.1, v=ov if v == 0.0 else -v, status=0x28)]
        base = Run(fused=False).run(20, tracks=[trk], cams=cams, v=v)
        out = Run().run(20, tracks=[trk], cams=cams, v=v)
        if v == 0.0:
          self.assertFalse(base[-1].present)  # the radar selector needs the speed to match, too
        else:
          self.assertTrue(base[-1].present)
          self.assertFalse(out[-1].present)

  def test_a_track_the_radar_selector_saw_moving_is_never_vetoed(self):
    # a car in front slows down and stops: the radar flips its class to stationary while it is the target; no camera confirms
    r = Run()
    moving = rtrack(4, 40.0, y=0.1, v=-10.0, motion=2, lane=2, q=90)
    flipped = rtrack(4, 40.0, y=0.1, v=-10.0, motion=1, lane=2, q=90)
    out = r.run(10, tracks=[moving], v=10.0)
    out += r.run(60, tracks=[flipped], v=10.0)
    self.assertTrue(all(t.present for t in out[8:]))
    # the same track that was never seen moving is vetoed when no camera confirms (it needs the car camera of the radar selector)
    out = Run().run(60, tracks=[flipped], cams=[cam_obj(40.0, y=0.1, v=-10.0, status=0x23)], v=10.0)
    self.assertFalse(any(t.present for t in out))

  def test_a_slow_truck_does_not_confirm_clutter_by_the_wide_gate(self):
    # ego 28 m/s; a truck at 150 m, 12 m/s; a standing in-lane track at 120 m; the comma lead (vision) reads the truck 20 % short
    for vt, dt in ((12.0, 150.0), (8.0, 150.0), (14.0, 180.0)):
      with self.subTest(vt=vt):
        r, picks = Run(), []
        for k in range(60):
          d = dt - (28.0 - vt) * 0.05 * k
          tracks = [rtrack(21, d, y=-0.3, v=vt - 28.0, motion=2, lane=2, q=90), rtrack(657, d * 0.8, y=0.1, v=-28.0, motion=1, lane=2, q=90)]
          picks.append(r.step(tracks=tracks, ld=lead(d * 0.8, v=vt - 28.0, y=-0.3), v=28.0).track_id)
        self.assertNotIn(657, picks)

  def test_the_car_camera_must_show_the_standing_tracks_own_speed(self):
    sel = FusedTargetSelector(TUNED_PARAMS)
    trk = rtrack(3, 60.0, y=0.2, v=-15.0, motion=1, lane=2, q=90)
    ego = Ego(v_ego=15.0)
    self.assertTrue(sel._car_stands(cam_obj(60.0, y=0.2, v=-14.0), ego, 0.0, trk))
    self.assertFalse(sel._car_stands(cam_obj(60.0, y=0.2, v=-8.0), ego, 0.0, trk))  # 7 m/s apart: looks slow, but not that track's speed
    out = Run().run(40, tracks=[rtrack(3, 60.0, y=0.2, v=-15.0, motion=1, lane=2, q=90)], ld=lead(60.0, v=-8.0, y=0.2), v=15.0)
    self.assertFalse(any(t.track_id == 3 for t in out))

  def test_a_comma_lead_must_show_the_standing_tracks_own_speed_to_confirm_it(self):
    trk = rtrack(3, 40.0, y=0.2, v=-10.0, motion=1, lane=2, q=90)
    cams = [cam_obj(40.0, y=0.2, v=-10.0, status=0x23)]  # lets the radar selector take it, not in the lane for the fusion
    for v_lead, expect in ((-10.0, True), (-9.0, True), (-4.0, False)):  # -4: 6 m/s apart, looks slow (7.2 m/s gate) but not that track
      out = Run().run(30, tracks=[trk], cams=cams, ld=lead(40.5, v=v_lead, y=0.2), v=10.0)
      self.assertEqual(any(t.present and t.track_id == 3 for t in out), expect, v_lead)

  def test_the_slope_does_not_mix_two_objects(self):
    # two cameras follow an object (the comma lead at its true distance, closing at 4 m/s); the car camera's nearest object then
    # switches to another one, with a step smaller than the old 25 % jump limit: the history of the slope starts again
    for d_a, frac in ((40.0, -0.12), (40.0, 0.10), (70.0, -0.12), (70.0, 0.10), (100.0, -0.12)):
      with self.subTest(d_a=d_a, frac=frac):
        r, d, out = Run(), d_a, []
        for k in range(80):
          out.append(r.step(ld=lead(d, v=-4.0, y=0.1), cams=[cam_obj(d * (1.0 + (frac if k >= 40 else 0.0)), y=0.1)], v=25.0))
          d -= 0.2
        for t in out[40:]:
          if t.present:
            self.assertAlmostEqual(t.v_rel, -4.0, delta=0.8)
        self.assertTrue(out[-1].present)

  def test_a_flip_of_the_comma_lead_between_radar_and_vision_does_not_restart_the_wait(self):
    # beyond 120 m only the fused streams can follow; the lead flips every few cycles between radar-matched and vision-only (30 % short)
    for dt, period, vc in ((140.0, 8, 2), (140.0, 4, 1), (170.0, 6, 3)):
      with self.subTest(dt=dt, period=period):
        r, out = Run(), []
        for k in range(80):
          d = dt - 0.15 * k
          trk = rtrack(8, d, y=-0.5, v=-3.0, motion=2, lane=2, q=90)
          vis = (k % period) < vc
          ld = lead(d * 0.7, v=-1.0, y=0.0, radar=False) if vis else lead(d + 0.2, v=-3.0, y=-0.5, radar=True)
          out.append(r.step(tracks=[trk], ld=ld, v=28.0))
        self.assertTrue(all(t.present and t.track_id == 8 for t in out[12:]), ''.join('X' if t.present else '.' for t in out))

  def test_a_held_radar_track_stays_matched_to_a_vision_lead_that_reads_short(self):
    # beyond 120 m: radar + comma camera take the track; then radard's lead turns vision-only for 4 s (longer than the keep time of
    # 1.5 s) and reads 30 % short: the held track stays matched in the wider window
    r, out, d = Run(), [], 140.0
    for k in range(100):
      trk = rtrack(8, d, y=-0.5, v=-3.0, motion=2, lane=2, q=90)
      ld = lead(d + 0.2, v=-3.0, y=-0.5, radar=True) if k < 20 else lead(d * 0.7, v=-1.0, y=0.0, radar=False)
      out.append(r.step(tracks=[trk], ld=ld, v=28.0))
      d -= 0.15
    self.assertTrue(all(t.present and t.track_id == 8 for t in out[12:]), ''.join('X' if t.present else '.' for t in out))

  def test_a_flickering_confirmation_does_not_drop_a_followed_standing_track(self):
    r, out = Run(), []
    trk = rtrack(3, 40.0, y=0.2, v=-10.0, motion=1, lane=2, q=90)
    for k in range(120):
      prob = 0.9 if (k // 4) % 2 else 0.45  # the comma lead flickers every 0.2 s
      out.append(r.step(tracks=[trk], cams=[cam_obj(40.0, y=0.2, v=-10.0, status=0x23)], ld=lead(40.5, v=-10.0, y=0.2, prob=prob), v=10.0))
    first = next(i for i, t in enumerate(out) if t.present)
    self.assertTrue(all(t.present for t in out[first:]), ''.join('X' if t.present else '.' for t in out))

  def test_the_same_object_share_is_smaller_below_40_m(self):
    # radar-selector target moving at 30 m; a vision lead 20 % nearer is another car (a cut-in); at 60 m the same share is the same car
    out = Run().run(20, tracks=[rtrack(1, 30.0, v=-1.0)], ld=lead(24.0, v=-2.0), cams=[cam_obj(24.0, v=-2.0)])
    self.assertAlmostEqual(out[-1].d_rel, 24.0, delta=1.0)
    out = Run().run(20, tracks=[rtrack(1, 60.0, v=-1.0)], ld=lead(49.0, v=-2.0), cams=[cam_obj(49.0, v=-2.0)])
    self.assertEqual((out[-1].track_id, out[-1].d_rel), (1, 60.0))


class TestSeventhReview(unittest.TestCase):
  """round 7: association first, a missing cycle bridged, three sensors wait the plain time, the wait kept down to 18.5 m/s, bend_lead"""

  STAND = dict(v=-28.0, motion=1, lane=2, q=90)

  def first_take(self, run, n=60, **kw):
    out = run.run(n, **kw)
    return next((i for i, o in enumerate(out) if o.present), None), out

  def test_a_stopped_car_with_a_persistent_lateral_offset_of_the_vision_lead_is_taken(self):
    # a vision-only lead (radar False) that is off the radar track by 0.9 ... 1.5 m for ever (the model's lateral error): taken, the wait of 0.6 s
    for off, expect in ((0.0, True), (0.9, True), (1.1, True), (1.5, True), (1.7, True), (1.9, False), (2.2, False)):
      stand = rtrack(11, 80.0, y=0.2, **self.STAND)
      with self.subTest(off=off):
        k, out = self.first_take(Run(), tracks=[stand], ld=lead(77.0, v=-28.0, y=0.2 + off, radar=False), v=28.0)
        self.assertEqual(k is not None, expect)
        if expect:
          self.assertEqual(out[k].track_id, 11)
          self.assertAlmostEqual((k + 1) * 0.05, 0.6, delta=0.06)

  def test_the_lateral_gate_of_a_vision_lead_grows_with_the_distance(self):
    # 1.5 m up to 50 m, 2.0 m from 100 m
    for d, off, expect in ((40.0, 1.45, True), (40.0, 1.6, False), (75.0, 1.7, True), (75.0, 1.9, False), (100.0, 1.95, True), (100.0, 2.1, False)):
      stand = rtrack(11, d + 3.0, y=0.0, **self.STAND)  # (the lead's own |y| is limited to FUSE_MAX_Y, 2 m, beside this)
      with self.subTest(d=d, off=off):
        k, _ = self.first_take(Run(), tracks=[stand], ld=lead(d, v=-28.0, y=off, radar=False), v=28.0)
        self.assertEqual(k is not None, expect)

  def test_a_radar_lead_takes_a_standing_track_only_within_1_m_inclusive(self):
    for off, expect in ((0.0, True), (1.0, True), (1.05, False), (1.5, False)):
      stand = rtrack(11, 80.0, y=0.2, **self.STAND)
      with self.subTest(off=off):
        k, _ = self.first_take(Run(), tracks=[stand], ld=lead(80.0, v=-28.0, y=0.2 + off, radar=True), v=28.0)
        self.assertEqual(k is not None, expect)

  def test_the_best_fitting_standing_track_is_picked_before_the_checks(self):
    # the parked car at the lane edge has its own track A (y 1.9), the clutter C (y 0.1) is 1.8 m from the lead: A fits, and A fails the lane
    # checks, so nothing is taken (C is not the next best). Without A, C is 1.8 m off: beyond the gate at this distance.
    C = rtrack(3, 71.5, y=0.1, **self.STAND)
    A = rtrack(5, 70.0, y=1.9, lane=0, v=-28.0, motion=1, q=90)
    E = rtrack(6, 70.5, y=2.6, lane=0, v=-28.0, motion=1, q=90)
    for radar in (False, True):
      for tracks in ([C, A, E], [C, A], [C, E], [C]):
        with self.subTest(radar=radar, n=len(tracks)):
          k, _ = self.first_take(Run(), tracks=tracks, ld=lead(70.0, v=-27.5, y=1.9, radar=radar), v=28.0)
          self.assertIsNone(k)
    # the best fit that fails the checks is no reason to take the next one: A (y 1.3, not in the ego lane by the radar's flag) fits a lead at
    # y 1.0 better than the in-lane clutter C2 (y 0.0, 1.0 m off, inside the gate)
    A2 = rtrack(8, 70.0, y=1.3, lane=0, v=-28.0, motion=1, q=90)
    C2 = rtrack(9, 71.0, y=0.0, **self.STAND)
    k, _ = self.first_take(Run(), tracks=[A2, C2], ld=lead(70.0, v=-27.5, y=1.0, radar=False), v=28.0)
    self.assertIsNone(k)
    k, _ = self.first_take(Run(), tracks=[C2], ld=lead(70.0, v=-27.5, y=1.0, radar=False), v=28.0)
    self.assertIsNotNone(k)  # (without A2 the clutter is the object)
    # the real queue car of route 00000134 (t 8227): radard's own track (y equal to the lead's) is in the lane but of quality 34; a second track
    # of the same car (q 87, 0.5 m beside it) is taken, as before: a low quality is passed over, only a track outside the lane ends the search
    T1 = rtrack(6183, 70.0, y=-0.9, v=-16.0, motion=1, lane=2, q=34)
    T2 = rtrack(6085, 72.0, y=-1.4, v=-16.0, motion=1, lane=2, q=87)
    k, out = self.first_take(Run(), tracks=[T1, T2], ld=lead(70.0, v=-16.0, y=-0.9, radar=True), v=16.0)
    self.assertIsNotNone(k)
    self.assertEqual(out[-1].track_id, 6085)
    k, _ = self.first_take(Run(), tracks=[T1], ld=lead(70.0, v=-16.0, y=-0.9, radar=True), v=16.0)
    self.assertIsNone(k)  # the low quality track alone is no stopped car
    # a good in-lane track nearer to the lead's place than the clutter wins
    G = rtrack(7, 70.0, y=0.3, **self.STAND)
    k, out = self.first_take(Run(), tracks=[C, G], ld=lead(70.0, v=-27.5, y=0.3, radar=True), v=28.0)
    self.assertEqual(out[-1].track_id, 7)

  def test_one_missing_cycle_is_bridged_a_flicker_is_not(self):
    stand = rtrack(11, 80.0, y=0.2, **self.STAND)
    ld = lead(77.0, v=-28.0, y=0.2, radar=False)

    def run_pattern(period):
      r, out = Run(), []
      for k in range(80):
        out.append(r.step(tracks=[stand], ld=None if period and k % period == 0 and k > 0 else ld, v=28.0))
      return next((i for i, o in enumerate(out) if o.present), None)
    self.assertIsNotNone(run_pattern(0))
    for period in (24, 16, 12, 10, 9, 8):
      with self.subTest(period=period):
        k = run_pattern(period)
        self.assertIsNotNone(k)
        self.assertLessEqual((k + 1) * 0.05, 0.85)
    for period in (7, 6, 4, 3, 2):
      with self.subTest(period=period):
        self.assertIsNone(run_pattern(period))
    # two missing cycles in a row are no bridge
    r, out = Run(), []
    for k in range(80):
      out.append(r.step(tracks=[stand], ld=None if k in (7, 8) else ld, v=28.0))
    self.assertTrue(out[-1].present)  # it is taken later, from a new start: 0.6 s after cycle 8
    self.assertFalse(any(o.present for o in out[:20]))

  def test_three_sensors_on_a_standing_object_wait_the_plain_time_at_any_speed(self):
    stand = rtrack(11, 80.0, y=0.2, **self.STAND)
    cams = [cam_obj(76.0, y=0.2, v=-28.0, status=0x2d)]
    k, _ = self.first_take(Run(), tracks=[stand], cams=cams, ld=lead(77.0, v=-28.0, y=0.2, radar=False), v=28.0)
    self.assertAlmostEqual((k + 1) * 0.05, 0.3, delta=0.06)
    # two sensors: 0.6 s
    k, _ = self.first_take(Run(), tracks=[stand], ld=lead(77.0, v=-28.0, y=0.2, radar=False), v=28.0)
    self.assertAlmostEqual((k + 1) * 0.05, 0.6, delta=0.06)
    # the constant is the one knob: STAND_TAKE3_S = STAND_TAKE_S gives the 0.6 s back
    with mock.patch(FUSION + ".STAND_TAKE3_S", 0.6):
      k, _ = self.first_take(Run(), tracks=[stand], cams=cams, ld=lead(77.0, v=-28.0, y=0.2, radar=False), v=28.0)
      self.assertAlmostEqual((k + 1) * 0.05, 0.6, delta=0.06)

  def test_the_wait_of_a_standing_candidate_is_kept_down_to_18_5_m_s(self):
    stand = rtrack(11, 100.0, y=0.2, v=-19.0, motion=1, lane=2, q=90)
    ld = lead(97.0, v=-19.0, y=0.2, radar=False)
    # started at 20.5 m/s, the speed falls below 20 (no cliff): still 0.6 s
    r, out = Run(), []
    for k in range(40):
      out.append(r.step(tracks=[stand], ld=ld, v=20.5 if k < 3 else 19.0))
    k = next(i for i, o in enumerate(out) if o.present)
    self.assertAlmostEqual((k + 1) * 0.05, 0.6, delta=0.06)
    # below 18.5 it is dropped: the plain wait
    r, out = Run(), []
    for k in range(40):
      out.append(r.step(tracks=[rtrack(11, 100.0, y=0.2, v=-18.0, motion=1, lane=2, q=90)], ld=lead(97.0, v=-18.0, y=0.2, radar=False),
                        v=20.5 if k < 2 else 18.0))
    k = next(i for i, o in enumerate(out) if o.present)
    self.assertAlmostEqual((k + 1) * 0.05, 0.3, delta=0.06)
    # started at 19 m/s: the plain wait (the border is 20 on the way up)
    k, _ = self.first_take(Run(), tracks=[stand], ld=ld, v=19.0)
    self.assertAlmostEqual((k + 1) * 0.05, 0.3, delta=0.06)

  def bend_scene(self, prob=0.9, radar=True, y=-14.7, d=70.0, v_rel=-10.0, motion=2, **params):
    trk = rtrack(10051, d, y=y, v=v_rel, motion=motion, lane=0, q=80)
    r = Run(dataclasses.replace(TUNED_PARAMS, **{"bend_lead": True, **params}))  # (bend_lead is off in TUNED: the tests switch it on)
    return r.run(30, tracks=[trk], ld=lead(d, v=v_rel, y=y, prob=prob, radar=radar), v=24.0)

  def test_a_sure_radar_lead_on_a_moving_track_in_a_bend_is_taken_off_the_straight_path(self):
    self.assertFalse(TUNED_PARAMS.bend_lead or DEFAULT_PARAMS.bend_lead)  # eighth review: off in both, a live tune switches it on
    out = self.bend_scene()
    self.assertTrue(out[-1].present and out[-1].track_id == 10051)
    k = next(i for i, o in enumerate(out) if o.present)
    self.assertAlmostEqual((k + 1) * 0.05, 0.3, delta=0.06)
    # not with the param off, a lead that is not sure, a vision-only lead, a standing track, or an offset a 150 m bend does not make
    for name, kw in (("param off", dict(bend_lead=False)), ("prob 0.6", dict(prob=0.6)), ("vision only", dict(radar=False)),
                     ("standing", dict(v_rel=-24.0, motion=1)), ("too far off", dict(y=-25.0)), ("near and off", dict(y=-8.0, d=30.0))):
      with self.subTest(name):
        out = self.bend_scene(**kw)
        self.assertFalse(any(o.present for o in out))
    # the limit is 1 m + d^2 / 300: at 60 m, 13 m
    self.assertTrue(self.bend_scene(y=-12.9, d=60.0)[-1].present)
    self.assertFalse(self.bend_scene(y=-13.5, d=60.0)[-1].present)

  def test_bend_lead_exempts_only_the_leads_own_track(self):
    # the 000001e8 pattern: the held track 676 (next lane, y -4.4, 69 m) is not the lead any more; radard's lead is the track 1037 (80 m,
    # y -3.9, closing at the same speed) and 676 lies 0.5 m beside it and nearer. bend_lead on: only 1037 may leave the straight window.
    adj = rtrack(676, 69.0, y=-4.4, v=-7.0, motion=2, lane=0, q=80)
    own = rtrack(1037, 80.0, y=-3.9, v=-7.2, motion=2, lane=0, q=80)
    r = Run(dataclasses.replace(TUNED_PARAMS, bend_lead=True))
    out = r.run(20, tracks=[adj], ld=lead(69.0, v=-7.0, y=-4.4, prob=0.9, radar=True), v=24.0)  # first the adjacent track is the lead (held)
    self.assertTrue(out[-1].present and out[-1].track_id == 676)
    out = r.run(20, tracks=[adj, own], ld=lead(80.0, v=-7.2, y=-3.9, prob=0.9, radar=True), v=24.0)
    self.assertTrue(out[-1].present and out[-1].track_id == 1037)
    self.assertFalse(any(o.present and o.track_id == 676 for o in out[4:]))
    # a nearer off-path track beside the lead's own off-path track is not taken in its place either
    own2 = rtrack(10051, 70.0, y=-14.7, v=-10.0, motion=2, lane=0, q=80)
    near = rtrack(676, 66.0, y=-12.0, v=-10.0, motion=2, lane=0, q=80)
    out = Run(dataclasses.replace(TUNED_PARAMS, bend_lead=True)).run(30, tracks=[near, own2], ld=lead(70.0, v=-10.0, y=-14.7, prob=0.9, radar=True), v=24.0)
    self.assertTrue(out[-1].present and out[-1].track_id == 10051)

  def test_without_bend_lead_a_radar_lead_in_another_lane_of_a_straight_road_is_refused(self):
    # the s12_adj pattern (yaw 0): radard's lead is a car in the next lane, 2.5 ... 7 m off the centre line
    for y in (-2.5, -3.5, -7.0):
      for d in (40.0, 80.0):
        with self.subTest(y=y, d=d):
          trk = rtrack(8, d, y=y, v=-5.0, motion=2, lane=0, q=90)
          out = Run().run(40, tracks=[trk], ld=lead(d, v=-5.0, y=y, prob=0.9, radar=True), v=30.0)
          self.assertFalse(any(o.present for o in out))
    self.assertFalse(TUNED_PARAMS.bend_lead)

  def test_a_bend_lead_without_a_radar_track_is_no_candidate(self):
    # a sure radar lead far off the straight path whose track is not in the list (or not a match): the camera values never make a target
    cams = [cam_obj(68.0, y=-12.0, v=-10.0)]
    for tracks in ([], [rtrack(5, 69.0, y=-3.0, v=-10.0, motion=2, lane=0, q=80)]):
      out = Run().run(40, tracks=tracks, cams=cams, ld=lead(70.0, v=-10.0, y=-12.0, prob=0.9, radar=True), v=24.0)
      self.assertFalse(any(o.present for o in out))

  def test_the_selector_reports_a_candidate_being_built_up(self):
    r = Run()
    stand = rtrack(11, 80.0, y=0.2, **self.STAND)
    self.assertFalse(r.sel.pending)
    r.step(tracks=[stand], ld=lead(77.0, v=-28.0, y=0.2, radar=False), v=28.0)
    self.assertTrue(r.sel.pending)  # seen, not taken
    # a comma lead that is refused (a vision-only lead with no second sensor) is no candidate
    r = Run()
    r.run(10, tracks=[], ld=lead(60.0, v=-5.0, y=0.0, radar=False), v=15.0)
    self.assertFalse(r.sel.pending)
    r.run(10, tracks=[], ld=None, v=15.0)
    self.assertFalse(r.sel.pending)


class TestATakenLeadStaysTaken(unittest.TestCase):
  """The wait is a rule of the take. It was applied again in every cycle: a standing lead that all three sensors took after 0.3 s was
  dropped again, for up to 0.3 s, when one camera let go of it before 0.6 s (the wait of two sensors)."""

  @staticmethod
  def scene(car_cycles, comma_cycles, n=16, v=25.0):
    r, out = Run(), []
    for k in range(n):  # a standing car in the lane, first seen at 110 m, the ego car at 25 m/s
      d = 110.0 - v * 0.05 * k
      out.append(r.step(tracks=[rtrack(7, d, v=-v, motion=1)], cams=[cam_obj(d)] if k in car_cycles else [],
                        ld=lead(d, v=-v) if k in comma_cycles else None, v=v).present)
    return out

  def test_three_sensors_take_after_the_short_wait_and_two_after_the_long_one(self):
    every = range(20)
    self.assertEqual(self.scene(every, every, n=20).index(True), 5)  # the 6th cycle: 0.3 s
    self.assertEqual(self.scene((), every, n=20).index(True), 11)  # radar + comma camera, the 12th cycle: 0.6 s
    # radar + car camera: 0.6 s after the car camera's distance has the 0.25 s of history that its speed is read from
    self.assertEqual(self.scene(every, (), n=20).index(True), 16)

  def test_a_camera_that_lets_go_after_the_take_does_not_drop_the_lead(self):
    every = range(16)
    for name, car, comma in (("the car camera for good", range(7), every), ("the car camera for one cycle", [k for k in every if k != 7], every),
                             ("the comma camera for good", every, range(7)), ("the car camera at the take", range(6), every)):
      with self.subTest(name):
        out = self.scene(car, comma)
        self.assertEqual(out.index(True), 5)
        self.assertTrue(all(out[5:]), out)

  def test_a_standing_lead_that_both_cameras_let_go_is_still_dropped(self):
    out = self.scene(range(7), range(7), n=30)
    self.assertTrue(all(out[5:18]), out)  # held for the confirmation hold and the short gap
    self.assertFalse(any(out[19:]), out)  # a standing track is followed only while a camera confirms it

  def test_another_object_waits_again(self):
    r = Run()
    self.assertTrue(r.run(8, tracks=[rtrack(7, 110.0, v=-25.0, motion=1)], cams=[cam_obj(110.0)], ld=lead(110.0, v=-25.0), v=25.0)[-1].present)
    out = r.run(8, tracks=[rtrack(9, 60.0, v=-25.0, motion=1)], cams=[cam_obj(60.0)], ld=lead(60.0, v=-25.0), v=25.0)
    self.assertFalse(any(o.present for o in out[:5]), [o.present for o in out])
    self.assertTrue(out[-1].present and out[-1].track_id == 9)


class TestParams(unittest.TestCase):
  def test_the_copy_has_the_fusion_off_and_the_tuned_set_has_it_on(self):
    self.assertFalse(DEFAULT_PARAMS.fuse_cameras)
    self.assertFalse(DEFAULT_PARAMS.fuse_car_camera)
    self.assertEqual(DEFAULT_PARAMS.fuse_far_take_m, 120.0)  # the copy's reach
    self.assertTrue(TUNED_PARAMS.fuse_cameras and TUNED_PARAMS.fuse_car_camera)
    self.assertEqual((TUNED_PARAMS.fuse_take_s, TUNED_PARAMS.fuse_far_take_m, TUNED_PARAMS.fuse_far_sensors), (0.3, 200.0, 2))
    self.assertEqual((TUNED_PARAMS.fuse_keep_s, TUNED_PARAMS.fuse_stand_confirm), (1.5, True))
    self.assertEqual((TUNED_PARAMS.bend_lead, DEFAULT_PARAMS.bend_lead), (False, False))
    self.assertTrue(apply_live_tune(TUNED_PARAMS, '{"bend_lead": true}').bend_lead)
    self.assertEqual((DEFAULT_PARAMS.fuse_keep_s, DEFAULT_PARAMS.fuse_stand_confirm), (1.5, False))  # the copy never reads them

  def test_live_tune_of_the_fusion(self):
    text = json.dumps(dict(fuse_cameras=False, fuse_take_s=0.5, fuse_far_take_m=150, fuse_far_sensors=3, fuse_car_camera=False,
                           fuse_keep_s=2.0, fuse_stand_confirm=False))
    out = apply_live_tune(TUNED_PARAMS, text)
    self.assertEqual((out.fuse_cameras, out.fuse_take_s, out.fuse_far_take_m, out.fuse_far_sensors, out.fuse_car_camera, out.fuse_keep_s,
                      out.fuse_stand_confirm), (False, 0.5, 150.0, 3, False, 2.0, False))

  def test_bad_values_are_ignored_with_one_error_line(self):
    for key, value in (("fuse_take_s", 0.0), ("fuse_take_s", 5.0), ("fuse_take_s", "x"), ("fuse_far_take_m", 100.0), ("fuse_far_take_m", 400.0),
                       ("fuse_far_take_m", 210.0),
                       ("fuse_keep_s", 0.1), ("fuse_keep_s", 5.0), ("fuse_stand_confirm", 1),
                       ("fuse_far_sensors", 1), ("fuse_far_sensors", 4), ("fuse_far_sensors", 2.5), ("fuse_far_sensors", True),
                       ("fuse_cameras", 1), ("fuse_car_camera", "yes"), ("bend_lead", 1)):
      with self.subTest(key=key, value=value), self.assertLogs("carlog", "ERROR") as cm:
        out = apply_live_tune(TUNED_PARAMS, '{"%s": %s}' % (key, repr(value).replace("'", '"').lower() if isinstance(value, (bool, str)) else value))
        self.assertEqual(out, TUNED_PARAMS)
        self.assertEqual(len(cm.records), 1)
        self.assertEqual(cm.records[0].msg["key"], key)

  def test_every_new_field_is_tunable_and_its_defaults_pass_the_check(self):
    for key in ("fuse_cameras", "fuse_car_camera", "fuse_take_s", "fuse_far_take_m", "fuse_far_sensors", "fuse_keep_s", "fuse_stand_confirm",
                "bend_lead"):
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
    """the freeze window `name` through the car interface in `mode`, with CarControlSP.leadOne from lead_fn(step). In mode 3 the planner's
    request never binds (unbound): what is tested is the fused selector's target, not the minimum with the planner's request"""
    data = np.load(freeze.INPUTS)
    steps = freeze.window_steps(data, name)
    if mode == "3":
      steps = unbound(steps)
    counter = [0]
    orig = _CCSP

    def factory():
      c = lead_fn(counter[0]) if lead_fn is not None else orig()
      counter[0] += 1
      return c
    with mock.patch.object(freeze, "make_car", lambda: make_car(mode, tune=tune)), mock.patch.object(structs, "CarControlSP", factory):
      return freeze.run_window(steps)

  def test_the_copy_ignores_the_lead_entirely(self):
    expected = freeze.load_expected()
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

  def test_the_tuned_controller_takes_a_two_camera_lead_where_the_radar_sees_nothing(self):
    # window "notarget": no radar target at 17 m/s; the comma camera shows a slower car at 60 m, 8 m/s closing, and the car camera too
    # (the car camera's object is injected: the window has none)
    copy = self.run_window("1", "notarget")
    with mock.patch.object(FusedTargetSelector, "_car_objects", staticmethod(lambda cam, ego: [cam_obj(58.0, v=-8.0)])):
      tuned = self.run_window("3", "notarget", lambda k: lead_cc_sp(60.0 - 0.01 * k, v=-8.0))
    with mock.patch.object(FusedTargetSelector, "_car_objects", staticmethod(lambda cam, ego: [])):
      alone = self.run_window("3", "notarget", lambda k: lead_cc_sp(60.0 - 0.01 * k, v=-8.0))
    col = freeze.STATE_COLS.index("t_present")
    self.assertEqual(copy["states"][:, col].max(), 0.0)
    self.assertGreater(tuned["states"][:, col].max(), 0.0)
    a = freeze.STATE_COLS.index("a_req_value")
    self.assertLess(tuned["states"][:, a].min(), copy["states"][:, a].min() - 0.1)
    self.assertEqual(tuned["states"][:, freeze.STATE_COLS.index("faulted")].max(), 0.0)
    self.assertEqual(alone["states"][:, col].max(), 0.0)  # the comma camera alone is not followed

  def test_the_tuned_controller_stores_the_lead_reference(self):
    ci = make_car("3")
    ci.CC.lead_one = lead_cc_sp(30.0).leadOne
    with mock.patch.object(ci.CC.stock_acc, "step"):
      ci.CC.update_stock_acc(None, None)
    self.assertIs(ci.CC.stock_acc.lead_ref, ci.CC.lead_one)
    self.assertIsInstance(ci.CC.stock_acc.selector, FusedTargetSelector)

  def test_an_unreadable_lead_never_faults_the_mode(self):
    ci = make_car("3")
    acc = ci.CC.stock_acc
    acc.lead_ref = object()
    self.assertFalse(read_comma_lead(acc.lead_ref).present)
    self.assertFalse(acc.faulted)

  def test_the_cluster_follows_the_fused_target(self):
    with mock.patch.object(FusedTargetSelector, "_car_objects", staticmethod(lambda cam, ego: [cam_obj(58.0, v=-8.0)])):
      tuned = self.run_window("3", "notarget", lambda k: lead_cc_sp(60.0 - 0.01 * k, v=-8.0))
    i = freeze.STATE_COLS.index("t_present")
    j = freeze.STATE_COLS.index("t_d_rel")
    k = int(np.flatnonzero(tuned["states"][:, i] > 0)[-1])
    self.assertAlmostEqual(tuned["states"][k, j], 60.0 - 0.01 * k, delta=4.0)


if __name__ == "__main__":
  unittest.main()
