"""
Tests of item 12, stops as the car's own cruise unit makes them (StockAccParams.unit_stop, unit_389, unit_421_398, hold_watch; all off by default): the keys of
the live tune, the unit's rule for StopReq, never earlier and never weaker than the copied law before the hold, a target lost in the last metres, and
the encoding of the frames 0x389, 0x421 and 0x398 against frames that the car's own unit sent (logs of 2026-09-30 and 12-09),
only with a target, and the watch on the car's hold (speeds after StopReq as in the logs of 12-29 and 12-30).
"""
import dataclasses
import json
import math
import random
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest import mock

import numpy as np

from opendbc.can import CANPacker
from opendbc.car import structs
from opendbc.car.hyundai import hyundaican
from opendbc.car.hyundai.hyundaican import hyundai_checksum
from opendbc.car.hyundai.hyundaicanfd import create_radar_aux_messages
from opendbc.car.hyundai.values import HyundaiFlags
from opendbc.sunnypilot.car.hyundai.lead_data_ext import CanLeadData
from opendbc.sunnypilot.car.hyundai.stock_acc import params as P
from opendbc.sunnypilot.car.hyundai.stock_acc import law as L
from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import Cruise, Ego
from opendbc.sunnypilot.car.hyundai.stock_acc.law import V_STOPREQ, HoldWatch, StockAccel, StockLikeLaw
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNABLE, TUNED_PARAMS, PlannerSwitches, apply_live_tune, \
                                                           planner_switches_from_tune
from opendbc.sunnypilot.car.hyundai.stock_acc.target import NO_TARGET, Target
from opendbc.sunnypilot.car.hyundai.tests import stock_acc_sim as sim
from opendbc.sunnypilot.car.hyundai.tests import test_stock_acc_freeze as freeze
from opendbc.sunnypilot.car.hyundai.tests.test_stock_acc_tuned import make_car

MPH = 0.44704
KEYS = ("unit_stop", "unit_389", "unit_421_398", "hold_watch")
ALL_ON = json.dumps(dict.fromkeys(KEYS, True))
ALL_OFF = json.dumps(dict.fromkeys(KEYS, False))
DEFAULT_C4 = dataclasses.replace(TUNED_PARAMS, urgent=True)  # controller 4 as it starts without a tune (the four keys are on)
C4 = dataclasses.replace(DEFAULT_C4, **dict.fromkeys(KEYS, False))  # without the four
UNIT = dataclasses.replace(C4, unit_stop=True)
WATCH = dataclasses.replace(UNIT, hold_watch=True)


def step(m, n=1, **kw):
  args = dict(engaged=True, v=0.7, ax=-0.5, vset_mph=40.0, gap_level=3, target=True, d=4.0, rel=-0.7)
  args.update(kw)
  args.setdefault("vclu_mph", args["v"] / MPH)
  for _ in range(n):
    out = m.update(**args)
  return out


class TestKeys(unittest.TestCase):
  def test_on_by_default_in_controller_4_alone_and_switched_by_the_tune(self):
    for key in KEYS:
      self.assertIs(getattr(DEFAULT_PARAMS, key), False)
      self.assertIs(getattr(TUNED_PARAMS, key), True)
      for on in (True, False):
        with mock.patch.object(P.carlog, "error") as err:
          for base in (C4, DEFAULT_C4):
            self.assertEqual(apply_live_tune(base, json.dumps({key: on})), dataclasses.replace(base, **{key: on}))
          self.assertEqual(planner_switches_from_tune(json.dumps({key: on})), PlannerSwitches())  # the planner takes the key without an error line
        err.assert_not_called()
      for bad in (1, "true", None):
        with mock.patch.object(P.carlog, "error") as err:
          self.assertEqual(apply_live_tune(DEFAULT_C4, json.dumps({key: bad})), DEFAULT_C4)
        self.assertEqual(err.call_count, 1)
        self.assertRaises(ValueError, TUNABLE[key], bad)

  def test_the_kill_switch_of_all_four(self):
    self.assertEqual(make_car("3").CC.stock_acc.params, DEFAULT_C4)
    self.assertEqual(make_car("3", ALL_OFF).CC.stock_acc.params, C4)

  def test_items_4_and_11_are_off_in_the_law_with_unit_stop(self):
    for params in (UNIT, C4):
      law = StockLikeLaw(params)
      for m in (law.model, law.shadow, law.twin, law.twin_shadow):
        t = m.tune
        self.assertEqual((t.stop_end_a, t.stop_ref_shift, t.hard_ease_j), (0.0, 0.0, 0.0) if params is UNIT else (0.30, 1.0, 1.7))
        self.assertEqual((t.ant_k, t.rel_jerk, t.net_mode), (C4.ant_k, C4.rel_jerk, C4.net_mode))  # nothing else changes

  def test_the_copy_never_gets_them(self):
    data = np.load(freeze.INPUTS)
    out = {}
    for mode, tune in (("1", None), ("1", ALL_ON), ("3", None), ("3", ALL_OFF), ("3", ALL_ON)):
      with mock.patch.object(freeze, "make_car", lambda mode=mode, tune=tune: make_car(mode, tune)):
        out[mode, tune] = freeze.pack_output(freeze.run_window(freeze.window_steps(data, "stop")))["scc_dat"]
    self.assertTrue(np.array_equal(out["1", None], out["1", ALL_ON]))
    self.assertFalse(np.array_equal(out["3", ALL_OFF], out["3", ALL_ON]))
    self.assertTrue(np.array_equal(out["3", None], out["3", ALL_ON]))


class TestStopFlag(unittest.TestCase):
  def flag(self, params, **kw):
    """StopReq after 0.6 s of constant inputs"""
    return bool(step(StockLikeLaw(params).model, 30, **kw)["stopreq"])

  def test_the_three_conditions(self):
    # d: the radar's distance; the unit reports it 0.05 m shorter, cut to 0.1 m: 4.24 -> 4.1, 4.26 -> 4.2
    for d, v, v_lead, unit, copy in ((4.0, 0.7, 0.0, True, True), (4.24, 0.7, 0.0, True, True), (4.26, 0.7, 0.0, False, True), (5.5, 0.8, 0.0, False, True),
                                     (4.0, 0.7, 0.4, False, True), (4.0, 0.84, 0.0, True, True), (4.0, 0.86, 0.0, False, False),
                                     (4.0, 1.5, 0.0, False, False), (9.0, 0.5, 0.0, False, False)):
      kw = dict(d=d, v=v, rel=v_lead - v)
      self.assertEqual((self.flag(UNIT, **kw), self.flag(C4, **kw)), (unit, copy), kw)

  def test_a_car_that_another_request_stopped_farther_back_is_held(self):
    kw = dict(d=6.0, rel=0.0, net_max=-0.5, ax=0.0)
    self.assertFalse(self.flag(UNIT, v=0.15, **kw))
    self.assertTrue(self.flag(UNIT, v=0.05, **kw))
    self.assertTrue(self.flag(UNIT, v=0.25, net_stop=True, **kw))  # the planner is stopping the car here: held at once, its request is not sent on
    self.assertFalse(self.flag(UNIT, v=0.25, net_stop=True, **{**kw, "d": 8.5}))
    m = StockLikeLaw(UNIT).model
    step(m, 30, v=0.0, **kw)
    self.assertFalse(step(m, 1, v=0.0, **{**kw, "net_max": 2.0})["stopreq"])  # released as before: the law asks to move up to the car ahead

  def test_the_request_goes_on_until_the_flag(self):
    m = StockLikeLaw(UNIT).model
    out = step(m, 60, v=0.8, rel=-0.8, d=4.6)
    self.assertFalse(out["stopreq"])
    self.assertLess(out["aReqValue"], -0.3)
    out = step(m, 10, v=0.7, rel=-0.7, d=4.2)
    self.assertTrue(out["stopreq"])
    self.assertEqual((out["aReqRaw"], out["aReqValue"]), (0.0, 0.0))

  def test_a_target_lost_in_the_last_metres_is_a_hold(self):
    m = StockLikeLaw(UNIT).model
    self.assertFalse(step(m, 60, v=0.8, rel=-0.8, d=5.0)["stopreq"])
    out = step(m, 1, v=0.8, target=False)
    self.assertTrue(out["stopreq"])
    self.assertTrue(step(m, 200, v=0.0, target=False)["stopreq"])  # no move-off without a target, as the copy
    self.assertFalse(step(m, 1, v=0.0, target=False, gas=True)["stopreq"])
    # after a request to move, after gas, without engagement and after a reset there is no such hold
    for kw in (dict(v=0.5, rel=1.5, d=7.0), dict(v=0.8, rel=-0.8, d=5.0, gas=True), dict(engaged=False)):
      m = StockLikeLaw(UNIT).model
      step(m, 60, v=0.8, rel=-0.8, d=5.0)
      step(m, 60, **kw)
      self.assertFalse(step(m, 1, v=kw.get("v", 0.8), target=False)["stopreq"], kw)
    law = StockLikeLaw(UNIT)
    step(law.model, 60, v=0.8, rel=-0.8, d=5.0)
    law.reset()
    self.assertFalse(step(law.model, 1, v=0.8, target=False)["stopreq"])

  def test_no_such_hold_above_the_stopreq_speed(self):
    m = StockLikeLaw(UNIT).model
    step(m, 60, v=0.8, rel=-0.8, d=5.0)
    self.assertTrue(m.near_stop)
    step(m, 1, v=0.9, rel=-0.9, d=5.0)  # (the request still brakes)
    self.assertFalse(m.near_stop)
    self.assertFalse(step(m, 1, v=0.9, target=False)["stopreq"])

  def test_never_earlier_and_never_weaker_than_the_copied_law_before_its_hold(self):
    """the copied law at the same following distance on the same inputs: until it holds, the request with unit_stop is at or below its request at every
    step; the flag never comes before the copy's rule is true"""
    rng = random.Random(12)
    held = later = 0
    for k in range(150):
      gap = 1 + k % 4
      unit = StockLikeLaw(dataclasses.replace(UNIT, decel_soft=False))  # (item 10, bar 4 above 7 m/s only, is lighter by its own design)
      copy = StockAccel(gap3_profile="flat", hold_without_target=True, gap_mix=TUNED_PARAMS.gap_mix)
      v, d, vl, dec = rng.uniform(2, 14), rng.uniform(12, 45), rng.uniform(0, 8), rng.uniform(0.5, 4)
      a, copy_held = 0.0, False
      for i in range(1200):
        kw = dict(v=v, ax=a, vset_mph=50.0, gap_level=gap, d=d, rel=vl - v, target=True)
        ou, oc = step(unit.model, **kw), step(copy, **kw)
        copy_rule = v < V_STOPREQ and d < 8.2
        copy_held = copy_held or bool(oc["stopreq"])
        if ou["stopreq"]:
          self.assertTrue(copy_held and copy_rule, (k, i))
          held += 1
          break
        if not copy_held:
          self.assertLessEqual(ou["aReqValue"], oc["aReqValue"] + 1e-9, (k, i, kw))
        else:
          later += 1
        a += (ou["aReqValue"] - a) * 0.02 / 0.3
        d += (vl - v) * 0.02
        v = max(v + a * 0.02, 0.0)
        vl = max(vl - dec * 0.02, 0.0)
    self.assertGreater(held, 130)
    self.assertGreater(later, 1000)

  def test_closed_loop_stops(self):
    # the plant of the tests: at rest at 3 to 4.6 m, or no closer than the copied law, held, and with one stop
    for scene in sim.stop_scenes() + sim.low_speed_scenes()[:3]:
      name, lead, v0, T, present = scene
      r = {n: sim.run(p, lead, T, v0, set_mph=max(3, round(v0 * 1.3 / MPH)), present=present, d_take=400.0)
           for n, p in (("unit", UNIT), ("copy", DEFAULT_PARAMS))}
      u, c = r["unit"], r["copy"]
      self.assertGreater(np.nanmin(u["gap"]), min(3.0, np.nanmin(c["gap"]) - 0.1), name)
      self.assertLess(u["gap"][-1], 4.6, name)
      self.assertEqual((u["stop"][-1], u["v"][-1]), (1.0, 0.0), name)
      self.assertTrue((np.diff(u["stop"]) >= 0).all(), name)  # one hold, no second move


def cruise_frames(idx=4, lead=None, status=2, **kw):
  lead = lead or CanLeadData(2, 3.59, 0.0, True)
  tuning = SimpleNamespace(desired_accel=0.0, actual_accel=0.0, jerk_upper=1.7, jerk_lower=1.0, comfort_band_upper=0.0, comfort_band_lower=0.2, stopping=True)
  frames = hyundaican.create_acc_commands_can_canfd_blended(
    CANPacker("hyundai_palisade_2023_generated"), True, 0.0, 1.0, idx, lead, SimpleNamespace(leadDistanceBars=2), 40, True, False, False,
    SimpleNamespace(flags=HyundaiFlags.CAN_CANFD_BLENDED.value), True, tuning, SimpleNamespace(ECAN=1), 0.0, obj_status=status, obj_dist_ref=3.5, **kw)
  return {addr: dat for addr, dat, _ in frames}


def field(dat, start, size):
  return int.from_bytes(dat, "little") >> start & ((1 << size) - 1)


class TestFrames(unittest.TestCase):
  def test_0x389_is_the_units_own_frame(self):
    # (counter, relative speed, a frame of the unit): behind a standing car, closing at 0.7, 1.0, 1.3, 1.7, 2.0 and 2.8 m/s
    for idx, rel, want in ((4, 0.0, "5040a4860c001400"), (10, 0.0, "40a0a4860c001400"), (2, -0.75, "91209d860c001400"), (5, -1.05, "56509a860c001400"),
                           (14, -1.35, "68e097860c001400"), (11, -1.75, "0ab093860c001400"), (14, -2.05, "a7e090860c001400"),
                           (9, -2.85, "b19088860c001400")):
      dat = cruise_frames(idx, CanLeadData(2, 5.0, rel, True), unit_scc14=True)[0x389]
      self.assertEqual(dat.hex(), want, rel)

  def test_relative_speed_code(self):
    for rel, code in ((0.0, 164), (0.09, 164), (-0.09, 164), (0.1, 165), (-0.1, 163), (0.3, 167), (-0.3, 161), (-0.87, 156), (3.0, 194), (-16.0, 4), (-40.0, 0),
                      (60.0, 509)):
      dat = cruise_frames(lead=CanLeadData(2, 5.0, rel, True), unit_scc14=True)[0x389]
      self.assertEqual((field(dat, 16, 9), field(dat, 27, 1)), (code, 0), rel)
      self.assertEqual(dat[0], hyundai_checksum(dat[1:8]))
    fields = {*range(16), *range(16, 25), 27, 51, 52, 53}  # checksum, counter, relative speed, ObjValid, ObjStatus
    self.assertEqual([b for b in range(64) if field(dat, b, 1) and b not in fields], [25, 26, 31, 34, 35, 50])

  def test_distance_code(self):
    for d, code in ((3.59, 35), (3.64, 35), (3.65, 36), (4.24, 41), (4.26, 42), (0.02, 0), (57.3, 572), (150.0, 1499), (250.0, 2045)):
      dat = cruise_frames(lead=CanLeadData(2, d, 0.0, True), unit_scc12=True)[0x421]
      self.assertEqual(field(dat, 16, 11), code, d)
      self.assertEqual(dat[0], hyundai_checksum(dat[1:8]))

  def test_each_switch_changes_its_frame_and_no_other(self):
    base = cruise_frames()
    self.assertEqual(field(base[0x389], 16, 9), 200)  # today's encoding: the DBC's offset
    for kw, addr in ((dict(unit_scc14=True), 0x389), (dict(unit_scc12=True), 0x421)):
      new = cruise_frames(**kw)
      self.assertEqual({a for a in base if base[a] != new[a]}, {addr})
    # the bits of 0x421 outside the distance and the checksum stay
    x = int.from_bytes(base[0x421], "little") ^ int.from_bytes(new[0x421], "little")
    self.assertEqual(x & ~(0x7FF << 16 | 0xFF), 0)

  def test_0x398_byte_6(self):
    def frames(**kw):
      return {a: d for a, d, _ in create_radar_aux_messages(CANPacker("hyundai_palisade_2023_generated"), SimpleNamespace(ECAN=1), 0, 3, **kw)}
    off, on = frames(), frames(unit_398=True)
    self.assertEqual({a for a in off if off[a] != on[a]}, {0x398})
    self.assertEqual((off[0x398][2:].hex(), on[0x398][2:].hex()), ("0000805d0000", "0000805d0100"))
    self.assertEqual((on[0x398].hex()), "8e000000805d0100")  # a frame of the unit with counter 0
    self.assertEqual(on[0x398][0], hyundai_checksum(on[0x398][1:8]))

  def test_only_with_a_target_and_all_three_together(self):
    # the frames of the whole car controller, target on for a while: without one every byte is as with the switches off
    CC = structs.CarControl().as_reader()
    cis = [make_car("3", tune) for tune in (ALL_OFF, ALL_ON)]
    for ci in cis:
      ci.CS.lfa_block_msg = defaultdict(int)
    seen = {}  # the last frames: address -> (off, on)
    diffs = {True: set(), False: set()}
    for i in range(400):
      target = Target(present=True, d_rel=12.34, v_rel=-1.2) if 101 <= i < 253 else NO_TARGET
      sent = []
      for ci in cis:
        acc = ci.CC.stock_acc
        with mock.patch.object(type(acc), "_update_input_fault"):
          acc.inputs.radar_frame = dataclasses.replace(acc.inputs.radar_frame, age_s=0.0, frames_age_s=0.0)
          acc.selector_target = target
          sent.append({m[0]: bytes(m[1]) for m in ci.CC.update(CC, structs.CarControlSP(), ci.CS, 0)[1]})
        self.assertFalse(acc.faulted, acc.fault_reason)
      self.assertEqual(sent[0].keys(), sent[1].keys())
      seen.update({a: (sent[0][a], sent[1][a]) for a in sent[0]})
      if not {0x421, 0x389, 0x398} <= seen.keys():
        continue
      has = field(seen[0x389][0], 27, 1) == 0
      for a in sent[0]:
        if sent[0][a] != sent[1][a]:
          diffs[has].add(a)
        elif has:
          self.assertNotIn(a, (0x421, 0x389, 0x398), i)
    self.assertEqual(diffs, {True: {0x421, 0x389, 0x398}, False: set()})

  def stop_run(self, scene):
    """the whole car controller with all keys on, the planner in its stopping state. scene: (seconds, speed, distance of a car at rest or None) in a row.
    -> per 50 Hz step: (scene, StopReq, the watch brakes, the unit's content), the last (in 0x421, 0x389 and 0x398) equal in all three from then on"""
    CC = structs.CarControl(enabled=True, longActive=True)
    CC.actuators.longControlState = structs.CarControl.Actuators.LongControlState.stopping
    CC.actuators.accel = -1.0
    CC.hudControl.leadDistanceBars = 3
    CC = CC.as_reader()
    ci = make_car("3", ALL_ON)
    ci.CS.lfa_block_msg = defaultdict(int)
    ci.CS.main_cruise_enabled = True
    acc, seen, out = ci.CC.stock_acc, {}, []
    for k, (T, v, d) in enumerate(scene):
      for _ in range(round(T * 100)):
        ego = Ego(v_ego=v, v_wheels_rear=v, v_cluster_mph=v / MPH)
        acc.selector_target = NO_TARGET if d is None else Target(present=True, d_rel=d, v_rel=-v)
        with mock.patch.object(type(acc), "_update_input_fault"), mock.patch.object(L.Ego, "from_car_state", return_value=ego):
          acc.inputs.radar_frame = dataclasses.replace(acc.inputs.radar_frame, age_s=0.0, frames_age_s=0.0)
          sent = {m[0]: bytes(m[1]) for m in ci.CC.update(CC, structs.CarControlSP(), ci.CS, 0)[1]}
        self.assertFalse(acc.faulted, acc.fault_reason)
        seen.update(sent)
        bits = [field(seen[0x389], b, 1) for b in (25, 26, 31, 34, 35, 50)]
        unit = bits == [1] * 6
        self.assertTrue(unit or bits == [0] * 6)
        if 0x398 in sent:
          self.assertEqual(sent[0x398][6], int(unit))
        if 0x421 in sent:
          has = field(seen[0x389], 27, 1) == 0
          self.assertEqual(field(sent[0x421], 16, 11), (int((d - 0.05) * 10 + 1e-6) if unit else int(d) * 10) if has else 0)
          out.append((k, field(sent[0x421], 49, 1), acc.law.no_hold, unit))
    return out

  def part(self, out, k):
    return {x[1:] for x in out if x[0] == k}

  def test_a_far_target_during_a_stop_never_gets_the_units_content(self):
    out = self.stop_run([(0.4, 1.0, None), (1.0, 0.0, None), (1.0, 0.0, 35.4), (0.5, 0.0, None), (0.5, 0.0, 3.5)])
    self.assertEqual(self.part(out, 0), {(0, False, False)})
    for k in (1, 2, 3, 4):  # also a near target that comes during this stop
      self.assertEqual(self.part(out, k), {(1, False, False)}, k)
    # a far target alone sets no StopReq in the law. If StopReq ever comes with one, the content is today's from the first frame on
    acc = make_car("3", ALL_ON).CC.stock_acc
    for stop, d, unit in ((False, 35.4, True), (True, 35.4, False), (True, 3.5, False), (False, 35.4, True), (True, 7.9, True), (True, 8.0, False),
                          (True, 7.9, False), (False, 7.9, True), (True, math.nan, False)):
      acc.lead_data = mock.Mock(lead_visible=True, lead_distance=d)
      acc._update_unit_target(stop)
      self.assertEqual(acc.unit_target, unit, (stop, d))

  def test_the_content_leaves_the_units_once_during_a_stop(self):
    out = self.stop_run([(0.5, 1.0, 3.5), (0.5, 0.0, 3.5), (0.5, 0.0, 9.5), (0.5, 0.0, 3.5), (0.5, 0.0, None), (0.5, 1.0, None), (0.1, 1.0, 3.5)])
    self.assertEqual(self.part(out, 1), {(1, False, True)})
    for k in (2, 3, 4):
      self.assertEqual(self.part(out, k), {(1, False, False)}, k)

  def test_the_watch_does_not_switch_the_content(self):
    # the car ahead is lost, the car rolls off, stands and is held again: today's content all the time, although the near target is back
    out = self.stop_run([(0.5, 0.0, 3.5), (0.3, 0.0, None), (0.5, 0.3, 3.5), (0.5, 0.0, 3.5)])
    self.assertEqual(self.part(out, 0), {(1, False, True)})
    self.assertEqual(self.part(out, 1), {(1, False, False)})
    self.assertEqual(self.part(out, 2), {(1, False, False), (0, True, False)})
    self.assertEqual(self.part(out, 3), {(0, True, False), (1, False, False)})

  def test_a_faulted_mode_sends_todays_frames(self):
    ci = make_car("3", ALL_ON)
    self.assertEqual(ci.CC.stock_acc_unit_fields(), (False, False))  # no target yet
    ci.CC.stock_acc.unit_target = True
    self.assertEqual(ci.CC.stock_acc_unit_fields(), (True, True))
    ci.CC.stock_acc.latch_fault("test")
    self.assertEqual(ci.CC.stock_acc_unit_fields(), (False, False))
    ci = make_car("3", ALL_OFF)
    ci.CC.stock_acc.unit_target = True
    self.assertEqual(ci.CC.stock_acc_unit_fields(), (False, False))
    self.assertEqual(make_car("1", ALL_ON).CC.stock_acc_unit_fields(), (False, False))


def speeds(text, T=6.0):
  """speeds every 0.25 s after StopReq (the last one stays) -> one per law step"""
  v = [float(x) for x in text.split()]
  return [float(x) for x in np.interp(np.arange(0.0, T, 0.02), np.arange(len(v)) * 0.25, v)]


# rear wheel speed after StopReq in the logs
FAILED = {  # route 0000024f, no car ahead: (speeds, latest trigger in s)
  "B": ("0.79 0.70 0.65 0.61 0.59 0.57 0.54 0.52 0.49 0.47 0.45 0.43 0.42 0.40 0.38", 1.0),
  "C": ("0.76 0.65 0.57 0.54 0.54 0.52 0.52 0.52 0.53 0.56 0.58 0.61 0.64 0.66 0.71 0.75 0.78 0.81 0.85 0.89 0.92", 1.0),
  "D": ("0.27 0.18 0.10 0.06 0.04 0.03 0.03 0.04 0.06 0.09 0.11 0.14 0.17", 2.7),
  "E": ("0.28 0.18 0.10 0.07 0.04 0.03 0.07 0.12 0.20 0.25 0.32 0.37 0.44", 1.8)}
HELD_SIGN = ("0.30 0.27 0.23 0.16 0.08 0.05 0.04 0.04 0.03 0.03 0.02", "0.26 0.18 0.12 0.09 0.06 0.04 0.03 0.03 0.02", "0.28 0.13 0.07 0.05 0.04 0.03")
HELD_CAR = ("0.85 0.79 0.70 0.62 0.49 0.36 0.22 0.13 0.08 0.04 0.03 0.03 0.02", "0.84 0.76 0.65 0.55 0.43 0.32 0.20 0.11 0.06 0.05 0.04 0.03")
HELD_UNIT = ("0.37 0.28 0.22 0.19 0.20 0.22 0.24 0.26 0.29 0.30 0.28 0.25 0.21 0.16 0.11 0.06 0.04 0.03",  # the car's own cruise, light holds
             "0.36 0.44 0.45 0.43 0.40 0.38 0.34 0.29 0.19 0.12 0.08 0.05 0.03", "0.47 0.43 0.37 0.33 0.29 0.26 0.22 0.20 0.16 0.13 0.10 0.07 0.04 0.03")


class TestHoldWatch(unittest.TestCase):
  def setUp(self):
    patch = mock.patch.object(L.carlog, "info")
    self.log = patch.start()
    self.addCleanup(patch.stop)

  def first(self, v, gap=math.inf):
    w = HoldWatch()
    gap = gap if callable(gap) else lambda i, g=gap: g
    return next((round((i + 1) * 0.02, 2) for i, x in enumerate(v) if w.update(True, x, gap(i))), None)

  def test_the_logged_holds(self):
    for name, (text, latest) in FAILED.items():
      t = self.first(speeds(text))
      self.assertIsNotNone(t, name)
      self.assertLessEqual(t, latest, name)
    self.assertEqual(self.log.call_count, 4)  # one line per trigger
    self.log.reset_mock()
    for text in HELD_SIGN + HELD_CAR:
      for gap in (math.inf, 5.0, 2.8):
        self.assertIsNone(self.first(speeds(text), gap), (text, gap))
    for text in HELD_UNIT:
      self.assertIsNone(self.first(speeds(text), 3.6), text)
    for v in (0.02, 0.04, 0.05):  # at rest on a slope the wheels can read this much
      self.assertIsNone(self.first([v] * 5000), v)
    self.log.assert_not_called()

  def test_behind_a_car(self):
    slow = speeds(HELD_UNIT[0])
    self.assertIsNotNone(self.first(slow, 2.9))                                   # the same light hold, but close: it acts
    self.assertIsNotNone(self.first(speeds(FAILED["D"][0]), 3.6))                 # it stood and rolls off: as without a car
    self.assertAlmostEqual(self.first([0.5] * 400, 5.0), 1.5 / 0.5, delta=0.05)   # a steady roll: after 1.5 m
    self.assertAlmostEqual(self.first([0.5] * 400, lambda i: 3.5 - 0.01 * i), 1.02, delta=0.05)  # or when the gap falls below 3 m
    self.assertIsNotNone(self.first(slow, lambda i: 3.6 if i < 45 else math.inf))  # the target is lost while the car rolls: the strict rules

  def test_the_strict_rules_after_a_first_failure_behind_a_car(self):
    slow = [0.0] * 5 + [0.2] * 5  # not a rise of more than 0.2 m/s, but the car stood: it fails at once
    light = speeds("0.12 0.20 0.20", 0.6)  # after a start above 0.05 m/s: a rise that is normal behind a car ...
    for again in (False, True):
      w = HoldWatch()
      if again:
        self.assertTrue([w.update(True, v, 5.0) for v in slow][-1])
        for _ in range(L.WATCH_STAND_N):
          held = w.update(True, 0.0, 5.0)
        self.assertFalse(held)
        w.low = 0.12  # (the car stood between the two: without this the rule of a car that stood acts too)
      self.assertEqual(any(w.update(True, v, 5.0) for v in light), again)  # ... but not when this hold failed before

  def test_a_creep_below_the_standstill_speed(self):
    for gap in (math.inf, 5.0):
      for v in (0.06, 0.08, 0.099, 0.14):
        self.assertAlmostEqual(self.first([v] * 400, gap), (L.WATCH_CREEP_FROM_N + L.WATCH_CREEP_N) * 0.02 if v < 0.1 or gap < 9 else 3.0, delta=0.021)
      self.assertIsNone(self.first(([0.08] * 45 + [0.04]) * 20, gap))  # with breaks
      self.assertIsNone(self.first([0.05] * 4000, gap))
    w = HoldWatch()
    while not w.update(True, 0.08, 5.0):
      pass
    self.assertTrue(all(w.update(True, 0.08, 5.0) for _ in range(500)))  # still creeping: StopReq does not come back
    self.assertEqual([w.update(True, 0.05, 5.0) for _ in range(L.WATCH_STAND_N)], [True] * (L.WATCH_STAND_N - 1) + [False])
    n = next(i for i in range(500) if w.update(True, 0.08, 5.0))
    self.assertLess(n * 0.02, 1.05)  # a second creep: after 1 s
    self.assertEqual([c.args[0]["why"] for c in self.log.call_args_list][-2:], ["creeps", "creeps"])

  def test_one_or_two_wrong_readings_do_not_end_the_flag(self):
    for gap in (math.inf, 5.0, 2.5):
      still = [0.27, 0.15, 0.05] + [0.03] * 50
      for wrong in (0.12, 0.3):
        self.assertIsNone(self.first(still + [wrong, wrong, 0.03] * 100, gap))
      self.assertAlmostEqual(self.first(still + [0.15] * 10, gap), (len(still) + 3) * 0.02, places=6)
    self.assertIsNone(self.first([0.2] + [0.45, 0.45, 0.2] * 5, 5.0))
    self.assertAlmostEqual(self.first([0.2] + [0.45] * 5, 5.0), 0.08, places=6)

  def law_step(self, law, n=1, v=0.27, target=None, bound=math.inf, stop=False, gas=False, enabled=True):
    ego = Ego(v_ego=v, v_wheels_rear=v, v_cluster_mph=v / MPH, gas_pressed=gas)
    for _ in range(n):
      out = law.update(0.0, target or NO_TARGET, ego, Cruise(enabled=enabled, gap=3, main_on=True, set_speed_mph=40.0), 2.0, net_stop=stop, net_bound=bound)
    return out

  def test_off_the_flag_stays(self):
    law = StockLikeLaw(UNIT)
    self.law_step(law, bound=-0.7, stop=True)
    for v in speeds(FAILED["E"][0]):
      out = self.law_step(law, v=v, bound=-2.0, stop=True)
      self.assertEqual((out.stop_req, out.a_req_raw, out.a_req_value), (True, 0.0, 0.0))
    self.log.assert_not_called()

  def test_a_failed_planner_hold_brakes_until_the_standstill(self):
    law = StockLikeLaw(WATCH)
    self.assertTrue(self.law_step(law, bound=-0.7, stop=True).stop_req)
    out = next(o for v in speeds(FAILED["C"][0]) if not (o := self.law_step(law, v=v, bound=-1.5, stop=True)).stop_req)
    self.assertEqual(out.a_req_raw, -1.5)
    prev = 0.0
    for _ in range(50):
      self.assertAlmostEqual(out.a_req_value, max(prev - 2.0 * 0.02, -1.5), places=6)  # from 0 at 2 m/s^3: no step
      prev = out.a_req_value
      out = self.law_step(law, v=0.5, bound=-1.5, stop=True)
      self.assertFalse(out.stop_req)
    # the planner left its stopping state and asks for little: the hold is not over, so the law still brakes to the standstill
    self.assertEqual(self.law_step(law, 50, v=0.5, bound=-0.1).a_req_value, -0.5)
    self.assertEqual(self.law_step(law, 1, v=0.5, bound=-0.1).a_req_raw, -0.5)
    self.assertFalse(self.law_step(law, L.WATCH_STAND_N - 1, v=0.05, bound=-0.1).stop_req)
    out = self.law_step(law, v=0.05, bound=-0.1)
    self.assertEqual((out.stop_req, out.a_req_raw, out.a_req_value), (True, 0.0, 0.0))
    self.assertEqual(self.log.call_count, 1)
    self.assertFalse(self.law_step(law, 5, v=0.12, bound=-0.1).stop_req)  # it creeps off again
    self.assertEqual(self.log.call_count, 2)

  def test_every_ramp_starts_at_zero_after_a_failure(self):
    # a planner hold with a car 4.5 m ahead: the copy of the law without the planner's bound is not in a hold and brakes on its own; no step to its request
    law = StockLikeLaw(WATCH)
    car = Target(present=True, d_rel=4.5, v_rel=-0.5)
    self.law_step(law, 60, v=0.5, target=car, bound=-0.6)
    for _ in range(300):
      deep = law.shadow.areq
      out = self.law_step(law, v=0.5, target=car, bound=-0.6, stop=True)
      if law.no_hold:
        break
      self.assertTrue(out.stop_req)
    self.assertLess(deep, -0.2)
    self.assertFalse(out.stop_req)
    self.assertGreaterEqual(out.a_req_value, -out.jerk_lower * 0.02 - 0.005)

  def test_a_failed_hold_behind_a_car(self):
    law = StockLikeLaw(WATCH)
    car = lambda d, v, vl=0.0: Target(present=True, d_rel=d, v_rel=vl - v)  # noqa: E731
    self.assertTrue(self.law_step(law, 10, v=0.5, target=car(3.9, 0.5)).stop_req)
    out = self.law_step(law, 60, v=0.5, target=car(2.9, 0.5))
    self.assertFalse(out.stop_req)
    self.assertLess(out.a_req_value, -0.3)
    # the target is lost: no other request is there, the law brakes on and does not move off
    self.assertEqual(self.law_step(law, 100, v=0.5).a_req_value, -0.5)
    self.assertTrue(self.law_step(law, L.WATCH_STAND_N, v=0.0).stop_req)

  def test_the_end_of_a_hold_is_not_delayed(self):
    car = lambda v, vl: Target(present=True, d_rel=5.0, v_rel=vl - v)  # noqa: E731
    for rolls in (False, True):  # at rest, and while the watch brakes
      laws = [StockLikeLaw(p) for p in (UNIT, WATCH)]
      for law in laws:
        self.law_step(law, 5, v=0.05, target=car(0.05, 0.0), bound=-0.5, stop=True)
        for _ in range(100 if rolls else 0):
          self.law_step(law, v=0.3, target=car(0.3, 0.0), bound=-0.5, stop=True)
      self.assertEqual([law.no_hold for law in laws], [False, rolls])
      v = 0.3 if rolls else 0.0
      n = [next(i for i in range(200) if self.law_step(law, v=v, target=car(v, 3.0), bound=1.0).a_req_raw > 0.0) for law in laws]
      self.assertEqual(n[0], n[1])
      self.assertFalse(laws[1].no_hold and laws[1].model.stopreq)
    for kw in (dict(gas=True), dict(enabled=False)):
      law = StockLikeLaw(WATCH)
      self.law_step(law, bound=-0.7, stop=True)
      self.law_step(law, 80, v=0.5, bound=-2.0, stop=True)
      self.assertTrue(law.no_hold)
      out = self.law_step(law, v=0.5, bound=-2.0, stop=True, **kw)
      self.assertEqual((law.no_hold, out.stop_req, out.a_req_value), (False, False, 0.0))

  def test_a_hold_that_works_is_the_law_without_the_watch(self):
    for text in HELD_SIGN + HELD_CAR:
      a, b = StockLikeLaw(UNIT), StockLikeLaw(WATCH)
      for v in speeds(text):
        self.assertEqual(self.law_step(a, v=v, bound=-1.0, stop=True), self.law_step(b, v=v, bound=-1.0, stop=True))


if __name__ == "__main__":
  unittest.main()
