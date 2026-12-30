"""
Tests of item 12, stops as the car's own cruise unit makes them (StockAccParams.unit_stop, unit_389, unit_421_398; all off by default): the keys of the
live tune, the unit's rule for StopReq, never earlier and never weaker than the copied law before the hold, a target lost in the last metres, and
the encoding of the frames 0x389, 0x421 and 0x398 against frames that the car's own unit sent (logs of 2026-09-30 and 12-09).
"""
import dataclasses
import json
import random
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from opendbc.can import CANPacker
from opendbc.car.hyundai import hyundaican
from opendbc.car.hyundai.hyundaican import hyundai_checksum
from opendbc.car.hyundai.hyundaicanfd import create_radar_aux_messages
from opendbc.car.hyundai.values import HyundaiFlags
from opendbc.sunnypilot.car.hyundai.lead_data_ext import CanLeadData
from opendbc.sunnypilot.car.hyundai.stock_acc import params as P
from opendbc.sunnypilot.car.hyundai.stock_acc.law import V_STOPREQ, StockAccel, StockLikeLaw
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNABLE, TUNED_PARAMS, PlannerSwitches, apply_live_tune, \
                                                           planner_switches_from_tune
from opendbc.sunnypilot.car.hyundai.tests import stock_acc_sim as sim
from opendbc.sunnypilot.car.hyundai.tests import test_stock_acc_freeze as freeze
from opendbc.sunnypilot.car.hyundai.tests.test_stock_acc_tuned import make_car

MPH = 0.44704
KEYS = ("unit_stop", "unit_389", "unit_421_398")
ALL_ON = json.dumps(dict.fromkeys(KEYS, True))
C4 = dataclasses.replace(TUNED_PARAMS, urgent=True)
UNIT = dataclasses.replace(C4, unit_stop=True)


def step(m, n=1, **kw):
  args = dict(engaged=True, v=0.7, ax=-0.5, vset_mph=40.0, gap_level=3, target=True, d=4.0, rel=-0.7)
  args.update(kw)
  args.setdefault("vclu_mph", args["v"] / MPH)
  for _ in range(n):
    out = m.update(**args)
  return out


class TestKeys(unittest.TestCase):
  def test_off_by_default_and_switched_by_the_tune(self):
    for key in KEYS:
      self.assertIs(getattr(DEFAULT_PARAMS, key), False)
      self.assertIs(getattr(TUNED_PARAMS, key), False)
      for on in (True, False):
        with mock.patch.object(P.carlog, "error") as err:
          self.assertEqual(apply_live_tune(C4, json.dumps({key: on})), dataclasses.replace(C4, **{key: on}))
          self.assertEqual(planner_switches_from_tune(json.dumps({key: on})), PlannerSwitches())  # the planner takes the key without an error line
        err.assert_not_called()
      for bad in (1, "true", None):
        with mock.patch.object(P.carlog, "error") as err:
          self.assertEqual(apply_live_tune(C4, json.dumps({key: bad})), C4)
        self.assertEqual(err.call_count, 1)
        self.assertRaises(ValueError, TUNABLE[key], bad)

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
    for mode, tune in (("1", None), ("1", ALL_ON), ("3", None), ("3", ALL_ON)):
      with mock.patch.object(freeze, "make_car", lambda mode=mode, tune=tune: make_car(mode, tune)):
        out[mode, tune] = freeze.pack_output(freeze.run_window(freeze.window_steps(data, "stop")))["scc_dat"]
    self.assertTrue(np.array_equal(out["1", None], out["1", ALL_ON]))
    self.assertFalse(np.array_equal(out["3", None], out["3", ALL_ON]))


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
    dat = cruise_frames(lead=CanLeadData(0, 0.0, 0.0, False), status=0, unit_scc14=True)[0x389]
    self.assertEqual((field(dat, 16, 9), field(dat, 27, 1), field(dat, 51, 3)), (510, 1, 0))  # no object, as the unit
    fields = {*range(16), *range(16, 25), 27, 51, 52, 53}  # checksum, counter, relative speed, ObjValid, ObjStatus
    self.assertEqual([b for b in range(64) if field(dat, b, 1) and b not in fields], [25, 26, 31, 34, 35, 50])

  def test_distance_code(self):
    for d, code in ((3.59, 35), (3.64, 35), (3.65, 36), (4.24, 41), (4.26, 42), (0.02, 0), (57.3, 572), (150.0, 1499), (250.0, 2045)):
      dat = cruise_frames(lead=CanLeadData(2, d, 0.0, True), unit_scc12=True)[0x421]
      self.assertEqual(field(dat, 16, 11), code, d)
      self.assertEqual(dat[0], hyundai_checksum(dat[1:8]))
    self.assertEqual(field(cruise_frames(lead=CanLeadData(0, 0.0, 0.0, False), unit_scc12=True)[0x421], 16, 11), 2046)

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

  def test_a_faulted_mode_sends_todays_frames(self):
    ci = make_car("3", ALL_ON)
    self.assertEqual(ci.CC.stock_acc_unit_fields(), (True, True))
    ci.CC.stock_acc.latch_fault("test")
    self.assertEqual(ci.CC.stock_acc_unit_fields(), (False, False))
    self.assertEqual(make_car("3").CC.stock_acc_unit_fields(), (False, False))
    self.assertEqual(make_car("1", ALL_ON).CC.stock_acc_unit_fields(), (False, False))


if __name__ == "__main__":
  unittest.main()
