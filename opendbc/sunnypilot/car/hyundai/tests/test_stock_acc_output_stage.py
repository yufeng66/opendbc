"""
Tests of the last step between the law and the cruise frame (shaping.py), the tuned controller only: raw_to_value (the sent aReqRaw is
never above the sent aReqValue) and release_start (after an accelerator release aReqValue continues from the car's own acceleration).

Two controllers with the real law run side by side on the same inputs: one with both switches on, one with both off (the code as it was
before 12-21). Proved here:
  - switches off: ReleaseStart does not exist, the copy never has it; without an offset the law's output object is passed on as it is
  - the sent aReqRaw is never above the one without the switches; aReqValue is above it only while the law's target is at or above 0
  - the frame in which the law's target falls below 0 carries exactly the law's aReqValue; a release into a braking target changes nothing
  - the jerk fields, the comfort fields, StopReq and the status are the same in every frame
  - with the accelerator pressed, or openpilot not driving, both acceleration fields are exactly 0.0
"""
import dataclasses
import math
import unittest
from types import SimpleNamespace

from opendbc.sunnypilot.car.hyundai.stock_acc.controller import StockLikeAcc
from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import CamFrame, RadarFrame
from opendbc.sunnypilot.car.hyundai.stock_acc.law import DT, AccOutput
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNABLE, TUNED_PARAMS, apply_live_tune
from opendbc.sunnypilot.car.hyundai.stock_acc.shaping import RELEASE_FALL, ReleaseStart, shape_output
from opendbc.sunnypilot.car.hyundai.tests.test_stock_acc_net import LongCtrlState, get_cp
from opendbc.sunnypilot.car.hyundai.tests.test_stock_like_acc import fake_cs

ON = dataclasses.replace(TUNED_PARAMS, urgent=True)
OFF = apply_live_tune(ON, '{"raw_to_value": false, "release_start": false}')
OTHER_FIELDS = ("jerk_upper", "jerk_lower", "comfort_upper", "comfort_lower", "stop_req", "status", "ref_distance")


class Pair:
  """The mode with the switches on and with them off, on the same inputs. rows: (output on, output off)"""

  def __init__(self, params=ON):
    self.accs = [StockLikeAcc(get_cp(), params=p) for p in (params, OFF)]
    for acc in self.accs:
      acc.inputs = SimpleNamespace(t_nanos=0, radar_frame=RadarFrame(t_nanos=1, age_s=0.0, cycles=1, frames_age_s=0.0), camera_frame=CamFrame())
    self.k = 0
    self.rows = []

  def run(self, n, *, accel=2.0, a_ego=0.0, gas=False, long_active=True, enabled=True, v=20.0, set_speed=30.0):
    first = len(self.rows)
    for _ in range(n):
      self.k += 1
      CC = SimpleNamespace(enabled=enabled, longActive=long_active, driverMonitoringEscalation=False,
                           actuators=SimpleNamespace(accel=accel, longControlState=LongCtrlState.pid), cruiseControl=SimpleNamespace(override=False),
                           hudControl=SimpleNamespace(setSpeed=set_speed, leadDistanceBars=3))
      cs = fake_cs(v=v, gas=gas)
      cs.out.aEgo = a_ego
      for acc in self.accs:
        acc.inputs.t_nanos = int(self.k * DT * 1e9) + 1_000_000_000
        acc.step(CC, cs, run_law=True)
        assert not acc.faulted, acc.fault_reason
      self.rows.append((self.accs[0].output, self.accs[1].output))
    return self.rows[first:]

  def release(self, a_foot=0.8, **kw):
    """2 s of our own, 3 s of accelerator, 2 frames until openpilot drives again, then 1 s of our own"""
    self.run(100, **kw)
    self.run(150, gas=True, long_active=False, a_ego=a_foot, **kw)
    self.run(2, long_active=False, a_ego=a_foot, **kw)
    return self.run(50, a_ego=a_foot, **kw)


class TestOutputStage(unittest.TestCase):
  def check_all(self, pair, raw_to_value=True):
    """what holds in every frame of every scene"""
    for i, (on, off) in enumerate(pair.rows):
      self.assertLessEqual(on.a_req_raw, off.a_req_raw, i)
      if raw_to_value:
        self.assertLessEqual(on.a_req_raw, on.a_req_value, i)
      self.assertGreaterEqual(on.a_req_value, off.a_req_value, i)
      if off.a_req_raw < 0.0:  # the frame's target with the switches off is the law's own
        self.assertEqual(on.a_req_value, off.a_req_value, i)
      for name in OTHER_FIELDS:
        self.assertEqual(getattr(on, name), getattr(off, name), (i, name))

  def test_params(self):
    self.assertEqual((DEFAULT_PARAMS.raw_to_value, DEFAULT_PARAMS.release_start), (False, False))
    self.assertEqual((TUNED_PARAMS.raw_to_value, TUNED_PARAMS.release_start), (True, True))
    for key in ("raw_to_value", "release_start"):
      self.assertIs(getattr(apply_live_tune(TUNED_PARAMS, '{"%s": false}' % key), key), False)
      with self.assertRaises(ValueError):
        TUNABLE[key](0)

  def test_off_does_not_exist(self):
    self.assertIsNone(StockLikeAcc(get_cp()).release_start)
    self.assertIsNone(StockLikeAcc(get_cp(), params=OFF).release_start)
    self.assertIsNotNone(StockLikeAcc(get_cp(), params=ON).release_start)
    out = AccOutput(a_req_raw=1.5, a_req_value=0.123)
    self.assertEqual(shape_output(out, OFF, long_active=True, gas_pressed=False), (out, False))
    self.assertIs(ReleaseStart().update(out, enabled=True, long_active=True, gas_pressed=False, a_ego=1.0, v_ego=20.0), out)  # no press before

  def test_release_into_an_accelerating_target(self):
    pair = Pair()
    rows = pair.release(a_foot=0.8)
    self.check_all(pair)
    self.assertGreater(rows[0][1].a_req_raw, 0.8)  # the target is above the foot's level
    self.assertLess(rows[0][1].a_req_value, 0.05)  # without the switch the request starts at 0
    self.assertEqual((rows[0][0].a_req_raw, rows[0][0].a_req_value), (0.8, 0.8))
    values = [on.a_req_value for on, _ in rows]
    self.assertEqual(values, sorted(values))  # no sag after the start

  def test_release_then_braking(self):
    pair = Pair()
    pair.release(a_foot=0.8)
    self.assertGreater(pair.rows[-1][0].a_req_value, pair.rows[-1][1].a_req_value + 0.3)
    rows = pair.run(100, accel=-1.5, a_ego=0.8)
    self.check_all(pair)
    self.assertLess(rows[0][1].a_req_raw, 0.0)  # braking is asked from the first frame, and from that frame on the frames are the law's
    self.assertEqual([on.a_req_value for on, _ in rows], [off.a_req_value for _, off in rows])
    self.assertLess(rows[-1][0].a_req_value, -1.0)

  def test_release_into_a_braking_target(self):
    pair = Pair()
    rows = pair.release(a_foot=0.8, accel=-1.0)
    self.check_all(pair)
    self.assertEqual([on for on, _ in rows], [off for _, off in rows])

  def test_a_lower_positive_target_ends_the_offset_in_time(self):
    pair = Pair()
    pair.release(a_foot=0.8)
    offset = pair.accs[0].release_start.offset
    pair.run(math.ceil(offset / RELEASE_FALL / DT), accel=0.0, a_ego=0.8)
    self.check_all(pair)
    on, off = pair.run(1, accel=0.0, a_ego=0.8)[0]
    self.assertAlmostEqual(on.a_req_value, max(off.a_req_raw, off.a_req_value), delta=0.0051)

  def test_no_offset_cases(self):
    # below the launch speed, a foot that slows the car, a press that ends with the cruise off
    for kw in ({"v": 4.4}, {"a_foot": -0.3}):
      pair = Pair()
      rows = pair.release(**kw)
      self.check_all(pair)
      self.assertEqual([on.a_req_value for on, _ in rows], [off.a_req_value for _, off in rows], kw)
    pair = Pair()
    pair.run(100, gas=True, long_active=False, a_ego=0.8)
    pair.run(50, long_active=False, enabled=False)
    self.assertTrue(all(on.a_req_value == off.a_req_value for on, off in pair.run(50)))

  def test_not_finite(self):
    r, out = ReleaseStart(), AccOutput(a_req_raw=1.0)
    kw = {"enabled": True, "v_ego": 20.0}
    r.update(out, long_active=False, gas_pressed=True, a_ego=0.5, **kw)
    r.update(out, long_active=False, gas_pressed=True, a_ego=math.nan, **kw)
    self.assertIs(r.update(out, long_active=True, gas_pressed=False, a_ego=0.5, **kw), out)
    r.update(out, long_active=False, gas_pressed=True, a_ego=0.5, **kw)
    self.assertEqual(r.update(out, long_active=True, gas_pressed=False, a_ego=0.5, **kw).a_req_value, 0.5)
    for bad in ({"a_req_raw": math.nan}, {"a_req_value": math.nan}):  # the law's NaN still reaches shape_output, which faults on it
      self.assertFalse(r.update(AccOutput(**bad), long_active=True, gas_pressed=False, a_ego=0.5, **kw).finite(), bad)

  def test_zero_when_openpilot_does_not_drive(self):
    pair = Pair()
    pair.release(a_foot=0.8)
    self.assertGreater(pair.accs[0].release_start.offset, 0.3)
    for kw in ({"gas": True}, {"long_active": False}, {"gas": True, "long_active": False}, {"enabled": False, "long_active": False}):
      for on, _ in pair.run(5, a_ego=0.8, **kw):
        self.assertEqual((on.a_req_raw, on.a_req_value, on.stop_req), (0.0, 0.0, False), kw)
    self.check_all(pair)


if __name__ == "__main__":
  unittest.main()
