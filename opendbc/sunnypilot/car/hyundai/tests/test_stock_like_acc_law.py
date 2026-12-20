"""
Tests of the stock-like cruise law (opendbc/sunnypilot/car/hyundai/stock_acc/law.py): the branches of the port, the adapter
to the mode, and the parity with the reference model on recorded inputs.
"""
import math
import os
import random
import unittest
from dataclasses import replace
from unittest import mock
from types import SimpleNamespace

import numpy as np

from opendbc.sunnypilot.car.hyundai.stock_acc import law as L
from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import Cruise, Ego
from opendbc.sunnypilot.car.hyundai.stock_acc.law import FIT, MAIN_OFF_OUTPUT, AccOutput, StockAccel, StockLikeLaw, distance_law, \
                                                         gap_policy, speed_law
from opendbc.sunnypilot.car.hyundai.stock_acc.params import StockAccParams
from opendbc.sunnypilot.car.hyundai.stock_acc.target import NO_TARGET, Target, TargetSource

FIXTURE = os.path.join(os.path.dirname(__file__), "data", "stock_law_parity.npz")
MPH = 0.44704


def run(m, n, **kw):
  """n frames of StockAccel.update with the same inputs; returns the outputs"""
  args = dict(engaged=True, v=20.0, vclu_mph=20.0 / MPH, ax=0.0, vset_mph=20.0 / MPH, gap_level=2, target=False, d=0.0, rel=0.0)
  args.update(kw)
  return [m.update(**args) for _ in range(n)]


class TestNumpyEquivalents(unittest.TestCase):
  def test_interp_is_numpy_interp(self):
    rng = random.Random(4)
    tables = [(FIT["amax_v"], FIT["amax"]), (FIT["jl_neg_raw"], FIT["jl_neg"]), (FIT["ref_v"], FIT["ref3"]), (L.A_FLOOR_V, L.A_FLOOR),
              (FIT["a_al"], FIT["A_al"])]
    for xp, fp in tables:
      xp_f, fp_f = [float(x) for x in xp], [float(x) for x in fp]
      xs = [rng.uniform(xp_f[0] - 3, xp_f[-1] + 3) for _ in range(3000)] + xp_f + [xp_f[0] - 1e-12, xp_f[-1] + 1e-12]
      for x in xs:
        self.assertEqual(L._interp(x, xp_f, fp_f), float(np.interp(x, xp, fp)), (x, xp))
    self.assertTrue(math.isnan(L._interp(math.nan, [0.0, 1.0], [0.0, 1.0])))

  def test_hat_is_searchsorted(self):
    rng = random.Random(5)
    for kn in (FIT["g_x"], FIT["g_r"], FIT["g_v"]):
      kn_f = [float(x) for x in kn]
      for x in [rng.uniform(kn_f[0] - 2, kn_f[-1] + 2) for _ in range(2000)] + kn_f:
        xc = min(max(x, kn_f[0]), kn_f[-1])
        j = min(max(int(np.searchsorted(np.asarray(kn, float), xc)) - 1, 0), len(kn) - 2)
        self.assertEqual(L._hat(x, kn_f), (j, (xc - kn_f[j]) / (kn_f[j + 1] - kn_f[j])))

  def test_round_like_numpy_for_numpy_values(self):
    self.assertEqual(L._round2(0.165, True), float(round(np.float64(0.165), 2)))  # 0.16 (numpy) ...
    self.assertEqual(L._round2(0.165, False), round(0.165, 2))  # ... 0.17 (Python)
    self.assertNotEqual(L._round2(0.165, True), L._round2(0.165, False))
    rng = random.Random(6)
    for _ in range(20000):
      x = rng.randint(-40000, 40000) / 10000.0 + rng.choice((0.0, 0.005, -0.005))
      self.assertEqual(L._round2(x, True), float(round(np.float64(x), 2)))


class TestLawBranches(unittest.TestCase):
  def test_parameter_block(self):
    self.assertEqual((L.DT, L.SPEED_STEP_MPH, L.K_POS_STEP, L.K_POS_STEP_B, L.K_NEG_STEP, L.SPEED_NEG_MIN),
                     (0.02, 0.5, 0.07, (0.0625, 0.055), 0.08, -0.70))
    self.assertEqual((L.K_KIN, L.S_KIN, L.NEED0, L.A_FLOOR_V, L.A_FLOOR, L.A_FLOOR_PANDA), (1.3, 4.0, 0.3, (0.0, 12.0, 20.0, 40.0),
                                                                                              (-4.3, -4.3, -3.55, -3.55), -3.5))
    self.assertEqual((L.INPUT_DELAY, L.REL_CODE_ZERO, L.REL_SCALE, L.REL_OFFSET, L.DIST_OFFSET), (4, 164, 0.1025, -16.8, 0.05))
    self.assertEqual((L.V_STOPREQ, L.RESTART_A, L.TARGET_JUMP, L.AL_WINDOW, L.AXF_TAU), (0.85, 0.05, 3.0, 25, 0.3))
    self.assertEqual((L.INPUT_QUANTIZE, L.AL_LSQ), (False, True))  # version 4
    self.assertEqual(L.GAP_SCALE, {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0})
    self.assertEqual((len(FIT["G"]), len(FIT["G"][0]), len(FIT["G"][0][0])), (len(FIT["g_x"]), len(FIT["g_r"]), len(FIT["g_v"])))

  def test_speed_law_below_and_above_the_set_speed(self):
    v = 27.0
    # 0.5 mph steps: a started step counts below the set speed, only full steps above it
    self.assertAlmostEqual(speed_law(60.0, 65.0, v), 0.70)
    self.assertAlmostEqual(speed_law(64.625, 65.0, v), 0.07)
    self.assertAlmostEqual(speed_law(64.5, 65.0, v), 0.07)
    self.assertAlmostEqual(speed_law(64.375, 65.0, v), 0.14)
    self.assertEqual(speed_law(65.0, 65.0, v), 0.0)
    self.assertEqual(speed_law(65.375, 65.0, v), 0.0)
    self.assertAlmostEqual(speed_law(65.5, 65.0, v), -0.08)
    self.assertAlmostEqual(speed_law(66.0, 65.0, v), -0.16)
    self.assertEqual(speed_law(80.0, 65.0, v), -0.70)  # never below SPEED_NEG_MIN
    # profile B
    self.assertAlmostEqual(speed_law(48.0, 50.0, v, profile='B'), 4 * 0.0625)
    self.assertAlmostEqual(speed_law(68.0, 70.0, v, profile='B'), 4 * 0.055)

  def test_speed_law_cap(self):
    # far below the set speed: capped by amax(v)
    for v in (5.0, 13.4, 25.0, 39.0):
      self.assertEqual(speed_law(10.0, 80.0, v), float(np.interp(v, FIT["amax_v"], FIT["amax"])))
    self.assertAlmostEqual(speed_law(10.0, 80.0, 13.4), 1.72 + 0.7 * (1.9 - 1.72))

  def test_distance_law_at_table_points(self):
    # on the knots, with no lead acceleration, no ego acceleration and no closing speed: exactly the table value
    for ix, ir, iv in ((7, 7, 4), (5, 9, 2), (9, 8, 7), (11, 12, 8), (6, 7, 2)):
      v, rel, x = FIT["g_v"][iv], FIT["g_r"][ir], FIT["g_x"][ix]
      ref = 30.0
      a = distance_law(ref + x * max(v, 5.0), rel, v, ref, 0.0, 0.0)
      self.assertAlmostEqual(a, FIT["G"][ix][ir][iv], places=9, msg=(ix, ir, iv))
    # halfway between two speed knots: the mean
    v = (FIT["g_v"][4] + FIT["g_v"][5]) / 2
    a = distance_law(30.0 + 0.3 * v, 0.0, v, 30.0, 0.0, 0.0)
    self.assertAlmostEqual(a, (FIT["G"][7][7][4] + FIT["G"][7][7][5]) / 2, places=9)
    # the ego-acceleration term
    self.assertAlmostEqual(distance_law(35.4, 0.0, 18.0, 30.0, 0.0, 1.0) - distance_law(35.4, 0.0, 18.0, 30.0, 0.0, 0.0), FIT["c_axf"])

  def test_kinematic_floor(self):
    # closing at 10 m/s, 10 m away: need 100 / (2 * (10 - 4)); the floor -1.3 * (need - 0.3), far below the table
    self.assertEqual(distance_law(10.0, -10.0, 30.0, 40.0, 0.0, 0.0), -1.3 * (10.0 * 10.0 / (2.0 * 6.0) - 0.3))
    # margin floor 0.5 m
    self.assertEqual(distance_law(3.0, -2.0, 10.0, 10.0, 0.0, 0.0), -1.3 * (2.0 * 2.0 / (2.0 * 0.5) - 0.3))
    # no closing speed: no floor
    self.assertGreater(distance_law(10.0, 0.0, 30.0, 40.0, 0.0, 0.0), -4.0)
    # a need at or below NEED0 (0.3 m/s^2): no floor. Closing at 3 m/s at 19 m: need 0.3 exactly
    v, ref = 20.0, 40.0
    table = L._distance_law(19.0, -3.0, v, ref, 0.0, 0.0, L._FIT)[0]
    self.assertEqual(3.0 * 3.0 / (2.0 * 15.0), 0.3)
    self.assertEqual(distance_law(19.0, -3.0, v, ref, 0.0, 0.0), table)
    # version 2 (NEED0 = 0): the floor at any closing speed
    old = L.NEED0
    L.NEED0 = 0.0
    try:
      self.assertEqual(distance_law(19.0, -3.0, v, ref, 0.0, 0.0), min(table, -1.3 * 0.3))
    finally:
      L.NEED0 = old

  def test_tiny_closing_speed_at_long_range(self):
    # review 2026-12-18 (F1): a closing speed of 0.001-0.05 m/s at 90 m must ask what a closing speed of 0 asks, within
    # the table's slope in the relative speed (version 2 capped the request at -0.0000 for any closing speed)
    G, kr = FIT["G"], FIT["g_r"]
    slope = max(abs(G[ix][ir + 1][iv] - G[ix][ir][iv]) / (kr[ir + 1] - kr[ir])
                for ix in range(len(G)) for ir in range(len(kr) - 1) for iv in range(len(G[0][0])))
    v, d = 25.6, 90.0
    ref = gap_policy(v, 1)
    a0 = distance_law(d, 0.0, v, ref, 0.0, 0.0)
    self.assertGreater(a0, 0.5)
    for rel in (-0.001, -0.01, -0.05):
      self.assertLessEqual(abs(distance_law(d, rel, v, ref, 0.0, 0.0) - a0), slope * abs(rel) + 1e-12, rel)
    # the whole law on the raw track (input stage: |REL_SPEED| < 0.1 is the unit's code 164): the same request as 0
    outs = {}
    for rel in (0.0, -0.001, -0.01, -0.05):
      m = StockAccel()
      outs[rel] = run(m, 60, v=v, vclu_mph=v / MPH, vset_mph=65.0, gap_level=1, target=True, d=d, rel=rel)
    self.assertGreater(outs[0.0][-1]["aReqRaw"], 0.5)
    for rel in (-0.001, -0.01, -0.05):
      self.assertEqual([o["aReqRaw"] for o in outs[rel]], [o["aReqRaw"] for o in outs[0.0]], rel)
      self.assertEqual([o["aReqValue"] for o in outs[rel]], [o["aReqValue"] for o in outs[0.0]], rel)

  def test_input_stage(self):
    m = StockAccel()
    self.assertEqual(m.input_mode, 'raw')
    # version 4 (INPUT_QUANTIZE False): continuous, through the centers of the unit's steps. Relative speed: code 164 + c, c
    # = 10 rel / 1.5 within +-0.15 m/s (code 164 spans -0.1 .. +0.1), else 10 rel -+ 0.5 (code 164 + n centered on 0.1 n + 0.05);
    # distance: - 0.05 m - 0.05 m (the center of the 0.1 m step below)
    for rel, c in ((0.0, 0.0), (0.099, 0.66), (-0.099, -0.66), (0.15, 1.0), (-0.15, -1.0), (0.37, 3.2), (-0.37, -3.2), (-12.0, -119.5),
                   (1.0, 9.5)):
      m.reset()
      d_u, rel_u = m._input_stage(True, 50.0, rel)
      self.assertAlmostEqual(d_u, 49.9, places=12)
      self.assertAlmostEqual(rel_u, (164 + c) * 0.1025 + -16.8, places=12, msg=rel)
    # continuous across the step edges (the code is continuous at +-0.15 m/s; no jump at +-0.1 m/s)
    for edge in (0.15, -0.15, 0.1, -0.1, 0.2):
      m.reset()
      lo = m._input_stage(True, 50.0, edge - 1e-9)[1]
      m.reset()
      self.assertAlmostEqual(m._input_stage(True, 50.0, edge + 1e-9)[1], lo, places=6)
    m.reset()
    self.assertAlmostEqual(m._input_stage(True, 42.37, 0.0)[0], 42.27, places=12)
    # version 3 (INPUT_QUANTIZE True): relative speed cut toward zero to 0.1 m/s (code 164 + n), distance - 0.05 m cut down to 0.1 m
    with mock.patch.object(L, 'INPUT_QUANTIZE', True):
      for rel, n in ((0.0, 0), (0.099, 0), (-0.099, 0), (0.37, 3), (-0.37, -3), (-12.0, -120), (1.0, 10)):
        m.reset()
        self.assertEqual(m._input_stage(True, 50.0, rel), (int((50.0 - 0.05) * 10.0 + 1e-6) / 10.0, (164 + n) * 0.1025 + -16.8), rel)
      m.reset()
      self.assertEqual(m._input_stage(True, 42.37, 0.0)[0], 42.3)
      self.assertEqual(m._input_stage(True, 42.36, 0.0)[0], 42.3)
    # delayed INPUT_DELAY frames: frame k gets the value of frame k - 4 (from the first value of the object on)
    m.reset()
    got = [m._input_stage(True, 40.0 + 0.5 * k, -0.5)[0] for k in range(10)]
    self.assertEqual(got, [40.0 + 0.5 * max(k - 4, 0) - 0.05 - 0.05 for k in range(10)])
    # another object (a jump of more than TARGET_JUMP + |rel| * 3 frames): no older values of it
    self.assertAlmostEqual(m._input_stage(True, 20.0, -0.5)[0], 19.9, places=12)
    self.assertEqual(len(m.rbuf), 1)
    # a jump of 2.5 m (below TARGET_JUMP): the same object, the delay goes on
    m._input_stage(True, 22.5, -0.5)
    self.assertEqual(len(m.rbuf), 2)
    # no target: cleared, the values pass through
    self.assertEqual(m._input_stage(False, 1.234, 5.678), (1.234, 5.678))
    self.assertEqual(m.rbuf, [])
    # 'unit' mode: the values go straight into the law
    mu = StockAccel(input_mode='unit')
    mu.update(True, 20.0, 20.0 / MPH, 0.0, 70.0, 2, True, 33.33, -1.234)
    self.assertEqual((mu.rbuf, mu.prev_d), ([], 33.33))
    with self.assertRaises(ValueError):
      StockAccel(input_mode='bogus')
    # the allowance grows with |rel|: 3.0 m + 3 frames of it. A step of 3.5 m is another object at rel 0 (allowance 3.0 m),
    # the same object at a closing speed of 12 m/s (3.72 m) or an opening speed of 10 m/s (3.6 m)
    for rel, same in ((0.0, False), (-12.0, True), (10.0, True), (-8.0, False)):  # -8: 3.48 m
      m.reset()
      m._input_stage(True, 40.0, rel)
      m._input_stage(True, 40.0 + 3.5 * (1 if rel >= 0 else -1), rel)
      self.assertEqual(len(m.rbuf), 2 if same else 1, rel)

  def test_rounding_of_numpy_and_python_values(self):
    # the reference rounds a numpy scalar the numpy way and a Python float the Python way (see _round2); one case of each
    # where the two differ. Speed control, profile B above 55 mph, 3 steps below the set speed: 0.055 * 3 (a numpy value)
    m = StockAccel(speed_profile='B')
    o = run(m, 1, v=27.0, vclu_mph=58.75, vset_mph=60.0)[0]
    self.assertEqual(o["a_speed"], 0.055 * 3.0)
    self.assertEqual(o["aReqRaw"], float(round(np.float64(0.055) * np.float64(3.0), 2)))
    self.assertEqual(o["aReqRaw"], 0.16)
    self.assertNotEqual(round(0.055 * 3.0, 2), 0.16)
    # the acceleration cap amax(v) at 11.25 m/s (np.interp through float(): a Python float): 1.885 -> 1.89
    m = StockAccel()
    o = run(m, 1, v=11.25, vclu_mph=10.0, vset_mph=80.0)[0]
    cap = float(np.interp(11.25, FIT["amax_v"], FIT["amax"]))
    self.assertEqual(o["aReqRaw"], round(cap, 2))
    self.assertEqual(o["aReqRaw"], 1.89)
    self.assertNotEqual(float(round(np.float64(cap), 2)), 1.89)

  def test_lead_acceleration_least_squares(self):
    # one step of +0.5 m/s in the lead speed, 10 frames into the window. Version 4 (AL_LSQ): the least-squares slope over the 26
    # values; version 3: the end-point difference over 0.5 s
    def run_al():
      m = StockAccel(input_mode='unit')
      rels = [0.0] * 10 + [0.5] * 16
      return [m.update(True, 20.0, 20.0 / MPH, 0.0, 70.0, 2, True, 40.0, r)["al"] for r in rels][-1]
    vl = [20.0] * 10 + [20.5] * 16
    num = sum((j - 12.5) * vl[j] for j in range(26))
    den = sum((j - 12.5) ** 2 for j in range(26))
    self.assertAlmostEqual(run_al(), num / (den * L.DT), places=9)
    self.assertAlmostEqual(run_al(), 1.3675, places=4)  # m/s^2
    with mock.patch.object(L, 'AL_LSQ', False):
      self.assertAlmostEqual(run_al(), 0.5 / 0.5, places=9)  # 1.0 m/s^2

  def test_lead_acceleration_and_its_reset_on_a_target_jump(self):
    m = StockAccel(input_mode='unit')  # the lead filter on the values as given
    out = []
    d, rel = 40.0, 0.0
    for _ in range(40):  # the lead speeds up at 1.0 m/s^2 while the ego speed stays
      out.append(m.update(True, 20.0, 20.0 / MPH, 0.0, 70.0, 2, True, d, rel))
      d += rel * L.DT
      rel += 1.0 * L.DT
    self.assertEqual([o["al"] for o in out[:25]], [0.0] * 25)
    self.assertAlmostEqual(out[25]["al"], 1.0, places=9)
    self.assertAlmostEqual(out[39]["al"], 1.0, places=9)
    # the term: A_al(1.0)
    ref = out[39]["ref"]
    self.assertAlmostEqual(distance_law(ref, 0.0, 20.0, ref, 1.0, 0.0) - distance_law(ref, 0.0, 20.0, ref, 0.0, 0.0), FIT["A_al"][6])
    # a jump of 2.5 m against rel * dt (below TARGET_JUMP): the same target, the window goes on
    n = len(m.vl_hist)
    m.update(True, 20.0, 20.0 / MPH, 0.0, 70.0, 2, True, d + 2.5, rel)
    self.assertEqual(len(m.vl_hist), n)
    d += 2.5
    # a jump of more than 3 m against rel * dt: a new target, the window starts again
    o = m.update(True, 20.0, 20.0 / MPH, 0.0, 70.0, 2, True, d + 3.5, rel)
    self.assertEqual(o["al"], 0.0)
    self.assertEqual(len(m.vl_hist), 1)
    # no target: cleared
    m.update(True, 20.0, 20.0 / MPH, 0.0, 70.0, 2, False, 0.0, 0.0)
    self.assertEqual((m.vl_hist, m.prev_d), ([], None))

  def test_floors_by_speed(self):
    for v, panda, floor in ((10.0, True, -3.5), (10.0, False, -4.3), (25.0, False, -3.55), (16.0, False, -3.925)):
      m = StockAccel(panda_floor=panda)
      o = run(m, 1, v=v, vclu_mph=v / MPH, vset_mph=v / MPH, target=True, d=8.0, rel=-12.0)[0]
      self.assertEqual(o["aReqRaw"], round(floor, 2), msg=(v, panda))
    # the cap: amax(v)
    m = StockAccel()
    o = run(m, 1, v=30.0, vclu_mph=10.0, vset_mph=80.0)[0]
    self.assertEqual(o["aReqRaw"], round(float(np.interp(30.0, FIT["amax_v"], FIT["amax"])), 2))

  def test_ramp_at_the_jerk_limits_and_start_at_zero(self):
    m = StockAccel()
    run(m, 3, engaged=False)
    self.assertEqual(m.areq, 0.0)
    # far below the set speed, no target: raw = amax(v), aReqValue climbs at JerkUpperLimit from 0 at engagement
    out = run(m, 60, v=20.0, vclu_mph=40.0, vset_mph=70.0)
    raw = float(np.interp(20.0, FIT["amax_v"], FIT["amax"]))
    ju = round(float(np.interp(20.0, FIT["jk_v"], FIT["ju_pos_n"])), 1)
    self.assertEqual(out[0]["JerkUpperLimit"], ju)
    areq = 0.0
    for o in out:
      areq = min(raw, areq + ju * L.DT)
      self.assertEqual(o["aReqRaw"], round(raw, 2))
      self.assertAlmostEqual(o["aReqValue"], areq, delta=0.005 + 1e-9)
    # above the set speed: raw -0.16, the ramp goes down at JerkLowerLimit (scheduled on raw)
    out = run(m, 200, v=20.0, vclu_mph=71.0, vset_mph=70.0)
    jl = round(float(np.interp(-0.16, FIT["jl_neg_raw"], FIT["jl_neg"])), 1)
    self.assertEqual(out[0]["JerkLowerLimit"], jl)
    self.assertAlmostEqual(out[0]["aReqValue"], areq - jl * L.DT, delta=0.005 + 1e-9)
    self.assertEqual(out[-1]["aReqValue"], -0.16)
    # disengaged: the unit's off values; engaged again: from 0
    o = run(m, 1, engaged=False)[0]
    self.assertEqual((o["aReqRaw"], o["aReqValue"], o["JerkUpperLimit"], o["JerkLowerLimit"], o["stopreq"]), (0.0, 0.0, FIT["ju_off"], 1.0, 0))
    o = run(m, 1, vclu_mph=71.0, vset_mph=70.0)[0]
    self.assertEqual(o["aReqValue"], round(-jl * L.DT, 2))

  def test_gas_override(self):
    m = StockAccel()
    run(m, 30, vclu_mph=40.0, vset_mph=70.0)
    self.assertGreater(m.areq, 0.3)
    o = run(m, 1, vclu_mph=40.0, vset_mph=70.0, gas=True)[0]
    self.assertEqual(o["aReqValue"], 0.0)
    self.assertGreater(o["aReqRaw"], 1.0)  # the raw request stays (the frame zeroes it under the override)
    o = run(m, 1, vclu_mph=40.0, vset_mph=70.0)[0]
    self.assertEqual(o["aReqValue"], round(o["JerkUpperLimit"] * L.DT, 2))  # from 0

  def test_stop_request_and_release(self):
    m = StockAccel()
    o = run(m, 1, v=0.5, vclu_mph=0.0, vset_mph=30.0, target=True, d=5.0, rel=-0.3)[0]
    self.assertEqual((o["stopreq"], o["aReqRaw"], o["aReqValue"]), (1, 0.0, 0.0))
    # held at standstill with the lead stopped
    out = run(m, 50, v=0.0, vclu_mph=0.0, vset_mph=30.0, target=True, d=4.0, rel=0.0)
    self.assertTrue(all(o["stopreq"] == 1 and o["aReqValue"] == 0.0 and o["aReqRaw"] == 0.0 for o in out))
    # the lead pulls away: the law asks for more than RESTART_A, the hold ends, the ramp starts from 0
    for _ in range(400):
      o = run(m, 1, v=0.0, vclu_mph=0.0, vset_mph=30.0, target=True, d=12.0, rel=2.0)[0]
      if not o["stopreq"]:
        break
    self.assertEqual(o["stopreq"], 0)
    self.assertGreater(o["aReqRaw"], L.RESTART_A)
    self.assertEqual(o["aReqValue"], round(min(o["aReqRaw"], o["JerkUpperLimit"] * L.DT), 2))
    # no stop request without a target, above V_STOPREQ, or beyond 8 m
    for kw in (dict(target=False), dict(v=0.9, vclu_mph=2.0), dict(d=8.5)):
      args = dict(v=0.5, vclu_mph=0.0, vset_mph=0.0, target=True, d=5.0, rel=-0.3) | kw
      self.assertEqual(run(StockAccel(), 1, **args)[0]["stopreq"], 0, kw)
    # gas releases the hold
    m = StockAccel()
    run(m, 5, v=0.0, vclu_mph=0.0, vset_mph=30.0, target=True, d=4.0, rel=-0.1)
    self.assertTrue(m.stopreq)
    self.assertEqual(run(m, 1, v=0.0, vclu_mph=0.0, vset_mph=30.0, target=True, d=4.0, rel=-0.1, gas=True)[0]["stopreq"], 0)

  def test_gap_levels_and_the_level3_rule_over_a_reset(self):
    v = 20.0
    refs = [gap_policy(v, k) for k in (1, 2, 4)]
    self.assertEqual(refs, sorted(refs))
    self.assertEqual(gap_policy(v, 3, 'rise'), float(np.interp(v, FIT["ref_v"], FIT["ref3"])))
    self.assertEqual(gap_policy(v, 3, 'flat'), float(np.interp(v, FIT["ref_v"], FIT["ref3flat"])))
    m = StockAccel()
    o = run(m, 1, gap_level=3, target=True, d=40.0)[0]
    self.assertEqual(o["ref"], gap_policy(v, 3, 'flat'))  # the level the drive started with
    o = run(m, 1, gap_level=2, target=True, d=40.0)[0]  # the driver changes the level
    self.assertEqual(o["ref"], gap_policy(v, 2))
    o = run(m, 1, gap_level=3, target=True, d=40.0)[0]
    self.assertEqual(o["ref"], gap_policy(v, 3, 'rise'))
    m.reset()  # main switch off and on: the drive's memory stays
    self.assertTrue(m.gap_changed)
    self.assertEqual(run(m, 1, gap_level=3, target=True, d=40.0)[0]["ref"], gap_policy(v, 3, 'rise'))
    # level 0 (unknown) does not count as a change
    m = StockAccel()
    run(m, 1, gap_level=0)
    run(m, 1, gap_level=3, target=True, d=40.0)
    self.assertFalse(m.gap_changed)
    # forced profiles
    for p3 in ('rise', 'flat'):
      self.assertEqual(run(StockAccel(gap3_profile=p3), 1, gap_level=3, target=True, d=40.0)[0]["ref"], gap_policy(v, 3, p3))
    # no target
    self.assertEqual(run(StockAccel(), 1)[0]["ref"], 204.6)

  def test_status_and_comfort_band(self):
    m = StockAccel()
    o = run(m, 1)[0]
    self.assertEqual((o["status"], o["ComfortBandLower"]), (0, 0.0))
    o = run(m, 1, target=True, d=200.0, rel=5.0, vclu_mph=40.0, vset_mph=40.0)[0]  # far: the speed control is lower
    self.assertEqual(o["status"], 1)
    o = run(m, 1, target=True, d=15.0, rel=-1.0)[0]  # near: followed
    self.assertEqual(o["status"], 2)
    self.assertAlmostEqual(o["ComfortBandLower"], round(float(np.interp(20.0, FIT["jk_v"], FIT["cbl_f"])) / 0.02) * 0.02)
    o = run(m, 1, engaged=False, target=True, d=15.0, rel=-1.0)[0]  # status also while not engaged (the unit sends it)
    self.assertEqual(o["status"], 2)


def ego(v=20.0, vclu=None, ax=0.0, gas=False, brake=False):
  return Ego(v_ego=v, v_wheels_rear=v, v_cluster_mph=v / MPH if vclu is None else vclu, a_long_esp=ax, gas_pressed=gas, driver_braking=brake)


def cruise(enabled=True, main_on=True, gap=2, vset_mph=60.0):
  return Cruise(enabled=enabled, long_active=enabled, main_on=main_on, gap=gap, set_speed_mph=vset_mph)


class TestHardBrakeV5(unittest.TestCase):
  """Law version 5 (StockAccParams.hard_brake_v5, user decision 12-18): when the car brakes hard, the distance control adds
  HARD_GAIN * (ego acceleration - HARD_AXF0), weighted by the control's own request (0 above HARD_GATE_LO, 1 below HARD_GATE_HI). It must
  act in hard braking, do nothing in following, approach and speed control, and be off exactly when the parameter is off."""

  @staticmethod
  def both(d, rel, v, gap, al, axf):
    ref = gap_policy(v, gap)
    return distance_law(d, rel, v, ref, al, axf), distance_law(d, rel, v, ref, al, axf, hard=True)

  def test_constants(self):
    self.assertEqual((L.HARD_AXF0, L.HARD_GAIN, L.HARD_GATE_LO, L.HARD_GATE_HI), (-1.5, 0.5, -0.5, -1.5))
    self.assertFalse(StockAccParams().hard_brake_v5)  # the field's own default is off (the rule for every feature)
    from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNABLE, TUNED_PARAMS
    self.assertTrue(DEFAULT_PARAMS.hard_brake_v5)  # the copy runs law version 5
    self.assertTrue(TUNED_PARAMS.hard_brake_v5)  # and the tuned set inherits it
    self.assertIn("hard_brake_v5", TUNABLE)

  def test_acts_in_hard_braking(self):
    # a lead 3 m/s slower and braking at 2.5 m/s^2, 14 m ahead at 18 m/s, the car already decelerating
    for gap in (1, 2, 3):
      for axf in (-1.6, -2.0, -3.0, -4.5):
        off, on = self.both(14.0, -3.0, 18.0, gap, -2.5, axf)
        self.assertLess(off, -1.5)  # the control already brakes hard: full weight
        self.assertAlmostEqual(on - off, L.HARD_GAIN * (axf - L.HARD_AXF0), places=9, msg=(gap, axf))
    off, on = self.both(14.0, -3.0, 18.0, 1, -2.5, -3.0)
    self.assertAlmostEqual(on, off - 0.75, places=9)  # the size: -0.75 m/s^2 at an ego deceleration of 3 m/s^2
    # the weight follows the control's own request: half way between -0.5 and -1.5
    off, on = self.both(30.0, -1.0, 20.0, 3, -0.2, -2.0)
    w = (L.HARD_GATE_LO - off) / (L.HARD_GATE_LO - L.HARD_GATE_HI)
    self.assertTrue(0.0 < w < 1.0, w)
    self.assertAlmostEqual(on - off, -w * L.HARD_GAIN * (L.HARD_AXF0 - -2.0), places=9)

  def test_does_nothing_outside_hard_braking(self):
    # following at the reference distance, level 2, no closing, no acceleration
    off, on = self.both(gap_policy(25.0, 2), 0.0, 25.0, 2, 0.0, 0.0)
    self.assertEqual(on, off)
    # approach: closing fast on a far lead, the car brakes but not hard (ego deceleration above -1.5)
    for axf in (0.0, -0.5, -1.0, -1.5):
      off, on = self.both(30.0, -5.0, 20.0, 3, 0.0, axf)
      self.assertLess(off, -1.0)  # (a firm request, but the car's own deceleration is not hard)
      self.assertEqual(on, off, axf)
    # the car decelerates hard (the driver, a hill) while the control asks for no braking: the lead pulls away
    off, on = self.both(60.0, 2.0, 20.0, 3, 0.0, -3.0)
    self.assertGreater(off, -0.5)
    self.assertEqual(on, off)
    # the gate: a request above -0.5 is untouched whatever the car does
    for axf in (-1.6, -3.0, -6.0):
      off, on = self.both(45.0, 0.0, 20.0, 3, 0.0, axf)
      self.assertGreater(off, L.HARD_GATE_LO)
      self.assertEqual(on, off)
    # speed control (no target): the whole law is the same frame by frame, also with the car decelerating hard
    a, b = StockAccel(hard_brake=False), StockAccel(hard_brake=True)
    for k in range(100):
      kw = dict(engaged=True, v=20.0, vclu_mph=45.0, ax=-3.0 if k > 20 else 0.0, vset_mph=40.0, gap_level=2, target=False, d=0.0, rel=0.0)
      self.assertEqual(a.update(**kw), b.update(**kw), k)

  def test_off_is_version_4_exactly(self):
    from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS
    off_params = replace(DEFAULT_PARAMS, hard_brake_v5=False)
    ref = StockAccel(hold_without_target=True)  # the reference model: the default arguments (hard_brake False)
    law = StockLikeLaw(off_params)
    self.assertFalse(law.model.hard_brake)
    self.assertTrue(StockLikeLaw(DEFAULT_PARAMS).model.hard_brake)
    self.assertFalse(StockLikeLaw(StockAccParams()).model.hard_brake)
    on = StockLikeLaw(DEFAULT_PARAMS)
    differ = 0
    for i, (d, rel, axf) in enumerate(self.scripted()):
      e = ego(v=18.0, ax=axf)
      tgt = Target(True, TargetSource.RADAR, 3, d, rel)
      o_ref = ref.update(engaged=True, v=18.0, vclu_mph=18.0 / MPH, ax=axf, vset_mph=60.0, gap_level=1, target=True, d=d, rel=rel)
      o_off = law.update(i * 0.02, tgt, e, cruise(gap=1))
      o_on = on.update(i * 0.02, tgt, e, cruise(gap=1))
      self.assertEqual((o_off.a_req_raw, o_off.a_req_value, o_off.jerk_lower), (o_ref["aReqRaw"], o_ref["aReqValue"], o_ref["JerkLowerLimit"]), i)
      differ += o_on.a_req_value != o_off.a_req_value
      self.assertLessEqual(o_on.a_req_value, o_off.a_req_value + 1e-12, i)  # it only ever deepens the request
    self.assertGreater(differ, 50)  # the scripted hard braking does show the term

  @staticmethod
  def scripted():
    """open-loop inputs of a hard-braking episode: (distance, relative speed, ego acceleration) per 50 Hz frame; the car decelerates in step
    with the closing"""
    out = []
    d = 20.0
    for k in range(400):
      t = k * 0.02
      rel = -3.0 * min(t / 1.0, 1.0) if t < 4.0 else -3.0 * max(1.0 - (t - 4.0) / 1.5, 0.0)
      axf = -3.0 * min(max((t - 0.5) / 1.0, 0.0), 1.0) if t < 5.0 else -3.0 * max(1.0 - (t - 5.0) / 1.0, 0.0)
      d += rel * 0.02
      out.append((d, rel, axf))
    return out

  def test_closed_loop_hard_braking_is_firmer_and_keeps_more_distance(self):
    # a lead at 25 m/s brakes at `dec` m/s^2 down to 8 m/s; the car follows at the level's distance + 2 m (a first-order plant, tau 0.35 s)
    def run(params, gap, dec):
      law = StockLikeLaw(params)
      v, a, x, gap0 = 25.0, 0.0, 0.0, gap_policy(25.0, gap) + 2.0

      def lead_v(t):
        return 25.0 if t < 1.0 else max(25.0 - dec * (t - 1.0), 8.0)
      xl, t = gap0 + 1.0, 0.0
      lo, gmin = 0.0, 1e9
      for _ in range(750):
        d = xl - x - 1.0
        out = law.update(t, Target(True, TargetSource.RADAR, 3, d, lead_v(t) - v), ego(v=v, ax=a), cruise(gap=gap, vset_mph=90.0))
        a += (out.a_req_value - a) * 0.02 / 0.35
        v = max(v + a * 0.02, 0.0)
        x += v * 0.02
        xl += lead_v(t) * 0.02
        t += 0.02
        lo = min(lo, out.a_req_value)
        gmin = min(gmin, d)
      return lo, gmin
    from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS
    v4 = replace(DEFAULT_PARAMS, hard_brake_v5=False)
    lo4, g4 = run(v4, 2, 2.5)
    lo5, g5 = run(DEFAULT_PARAMS, 2, 2.5)
    self.assertLess(lo5, lo4 - 0.2)  # a firmer peak (-3.29 against -2.79)
    self.assertGreater(g5, g4 + 1.0)  # and a larger smallest distance (15.1 m against 10.0 m)
    # level 1, a lead braking at 2 m/s^2: version 4 brakes late and hits the limit; version 5 starts earlier, peaks lower, and stays farther
    lo4, g4 = run(v4, 1, 2.0)
    lo5, g5 = run(DEFAULT_PARAMS, 1, 2.0)
    self.assertEqual(lo4, -3.5)
    self.assertGreater(lo5, -3.0)
    self.assertGreater(g5, g4 + 1.0)

  def test_constants_of_the_guard(self):
    self.assertEqual((L.AX_INVALID, L.HARD_AX_HOLD_S), (-10.0, 1.0))
    self.assertTrue(Ego().a_long_esp_valid)  # a caller that does not know the flag gets "valid"
    self.assertEqual(L.AX_INVALID, -10.0)
    self.assertLess(-10.23, L.AX_INVALID)  # the decode of ESP12 LONG_ACCEL raw 0

  def test_the_validity_flag_of_ego(self):
    out = SimpleNamespace(vEgo=20.0, aEgo=0.0, steeringAngleDeg=0.0, gasPressed=False, brakePressed=False, standstill=False,
                          leftBlinker=False, rightBlinker=False)
    cs = SimpleNamespace(out=out, stock_acc_chassis=(72.0, 72.0, 45.0, -3.0, 0.0), is_metric=False)
    self.assertTrue(Ego.from_car_state(cs).a_long_esp_valid)  # no flag on the car state: valid
    cs.stock_acc_ax_valid = False
    e = Ego.from_car_state(cs)
    self.assertFalse(e.a_long_esp_valid)
    self.assertEqual(e.a_long_esp, -3.0)  # the value itself is passed as before
    cs.stock_acc_ax_valid = True
    self.assertTrue(Ego.from_car_state(cs).a_long_esp_valid)

  def test_gain_bound(self):
    """d(request) / d(ego acceleration) of the distance control with the term on stays below 0.8 for a filtered ego acceleration of
    -1.5 to -4.5 (the table's 0.095, the term's 0.5, and the weight's own slope; the largest value is 0.737 at -4.5)"""
    worst = 0.0
    e = 1e-4
    for v in (3.0, 8.0, 15.0, 20.0, 25.0, 30.0, 35.0):
      for gap in (1, 2, 3, 4):
        ref = gap_policy(v, gap)
        for k in range(-9, 6, 2):
          d = max(ref * (1.0 + k / 10.0), 2.0)
          for rel in (-12.0, -8.0, -5.0, -3.0, -1.0, 0.0, 2.0):
            for al in (-4.0, -2.0, 0.0, 1.0):
              for axf in (-1.5, -2.0, -2.5, -3.0, -3.5, -4.0, -4.5):
                g = (distance_law(d, rel, v, ref, al, axf + e, hard=True) - distance_law(d, rel, v, ref, al, axf - e, hard=True)) / (2 * e)
                worst = max(worst, abs(g))
    self.assertLess(worst, 0.8)

  @staticmethod
  def steady(law, gap=2, n=500, **kw):
    """following at the level's distance, no closing, no acceleration; returns the last output"""
    v = 25.0
    tgt = Target(True, TargetSource.RADAR, 3, gap_policy(v, gap) + 1.0, 0.0)
    for i in range(n):
      o = law.update(i * 0.02, tgt, ego(v=v), cruise(gap=gap, vset_mph=90.0))
    return o

  def stuck(self, params, bad, n=250, **ego_kw):
    """steady following, then n frames (5 s) of a stuck ESP acceleration; the requests of every frame"""
    law = StockLikeLaw(params)
    self.steady(law)
    v = 25.0
    tgt = Target(True, TargetSource.RADAR, 3, gap_policy(v, 2) + 1.0, 0.0)
    out = []
    for i in range(n):
      e = Ego(v_ego=v, v_wheels_rear=v, v_cluster_mph=v / MPH, a_long_esp=bad, **ego_kw)
      o = law.update(i * 0.02, tgt, e, cruise(gap=2, vset_mph=90.0))
      out.append((o.a_req_raw, o.a_req_value, o.jerk_lower))
    return out

  def test_a_stuck_invalid_esp_acceleration_gives_version_4(self):
    from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNED_PARAMS
    for params in (DEFAULT_PARAMS, TUNED_PARAMS):
      v4 = replace(params, hard_brake_v5=False)
      # the raw-0 decode, stuck for 5 s while following
      for bad in (-10.23, -10.0):
        self.assertEqual(self.stuck(params, bad), self.stuck(v4, bad), bad)
      # the status bit says invalid while the value looks real
      self.assertEqual(self.stuck(params, -3.0, a_long_esp_valid=False), self.stuck(v4, -3.0, a_long_esp_valid=False))
    # what the guard prevents (the review's numbers): the term alone turns a stuck -10.23 in following into -2.86 against version 4's -0.94
    ref = gap_policy(25.0, 2)
    off = distance_law(ref + 1.0, 0.0, 25.0, ref, 0.0, -10.23)
    on = distance_law(ref + 1.0, 0.0, 25.0, ref, 0.0, -10.23, hard=True)
    self.assertAlmostEqual(off, -0.94, delta=0.02)
    self.assertLess(on, off - 1.5)

  def test_the_term_is_back_one_second_after_the_value_is_valid(self):
    # closing on a lead 14 m ahead at 18 m/s (the control brakes hard, weight 1), the car decelerating at 4 m/s^2: the term acts
    kw = dict(engaged=True, v=18.0, vclu_mph=18.0 / MPH, vset_mph=60.0, gap_level=1, target=True, d=14.0, rel=-3.0)
    on, off = StockAccel(hard_brake=True), StockAccel(hard_brake=False)
    first_on = None
    for i in range(200):
      valid = i >= 20  # the value is marked invalid for 0.4 s (as at the start of a drive), then valid
      a, b = on.update(ax=-4.0, ax_valid=valid, **kw), off.update(ax=-4.0, **kw)
      if a["aReqRaw"] != b["aReqRaw"] and first_on is None:
        first_on = i
      if i < 69:
        self.assertEqual(a["aReqRaw"], b["aReqRaw"], i)  # off for the invalid frames and for 1 s after them
    self.assertIsNotNone(first_on)
    self.assertLessEqual(first_on, 71)  # and back at once after that
    # the same with no flag and the raw-0 decode as the value
    on, off = StockAccel(hard_brake=True), StockAccel(hard_brake=False)
    for i in range(120):
      ax = -10.23 if i < 20 else -4.0
      a, b = on.update(ax=ax, **kw), off.update(ax=ax, **kw)
      if i < 69:
        self.assertEqual(a["aReqRaw"], b["aReqRaw"], i)
    self.assertLess(a["aReqRaw"], b["aReqRaw"])

  def test_a_target_lost_in_hard_braking_is_released_as_fast_as_version_4(self):
    """a lead brakes hard and the target is lost (cut-out, or the radar drops it): the request returns above -0.5 within the version 4
    time + 1.0 s. The law alone in a closed loop with a plant (0.1 s delay, then a lag of 0.3 s) after 3 s of following; the lead brakes
    from t = 1 s down to a stop. The review measured +0.92 s at worst on this grid."""
    def run(hard, v_hi, gap, dec, t_loss):
      m = StockAccel(hard_brake=hard)
      buf = [0.0] * 5
      v, a, x = v_hi, 0.0, 0.0
      xl = gap_policy(v_hi, gap) + 3.0
      t = -3.0
      t_back = None
      while t < t_loss + 14.0:
        vl = v_hi if t < 1.0 else max(v_hi - dec * (t - 1.0), 0.0)
        xl += vl * 0.02
        present = t < t_loss
        o = m.update(True, v, v / MPH, a, 75.0, gap, present, xl - x - 1.0, vl - v)
        buf.append(o["aReqValue"])
        acmd = buf.pop(0)
        if o["stopreq"]:
          acmd = -2.5 if v > 0 else 0.0
        a += (acmd - a) * 0.02 / 0.3
        v = max(0.0, v + a * 0.02)
        if v == 0.0 and a < 0:
          a = 0.0
        x += v * 0.02
        t += 0.02
        if t > t_loss and t_back is None and o["aReqValue"] > -0.5:
          t_back = t - t_loss
      return t_back
    worst, n = -1e9, 0
    for v_hi in (20.0, 28.0):
      for gap in (1, 3):
        for dec in (2.0, 3.0):
          for t_loss in (2.0, 3.0, 4.0, 5.0, 6.0, 8.0):
            t4, t5 = run(False, v_hi, gap, dec, t_loss), run(True, v_hi, gap, dec, t_loss)
            if t4 is None:
              continue  # version 4 itself does not brake below -0.5 at the loss
            self.assertIsNotNone(t5, (v_hi, gap, dec, t_loss))
            n += 1
            worst = max(worst, t5 - t4)
            self.assertLessEqual(t5, t4 + 1.0, (v_hi, gap, dec, t_loss, t4, t5))
    self.assertGreater(n, 20)
    self.assertGreater(worst, 0.3)  # the term does hold the request a little longer (so the bound above is a real one)


class TestStockLikeLaw(unittest.TestCase):
  def test_inputs_reach_the_model(self):
    law = StockLikeLaw()
    calls = []
    orig = law.model.update

    def spy(**kw):
      calls.append(kw)
      return orig(**kw)
    law.model.update = spy
    tgt = Target(True, TargetSource.RADAR, 3, 25.0, -1.5)
    out = law.update(1.0, tgt, Ego(v_ego=19.0, v_wheels_rear=20.0, v_cluster_mph=45.5, a_long_esp=0.3, gas_pressed=True, driver_braking=True),
                     cruise(gap=3, vset_mph=55.0))
    self.assertEqual(calls[-1], dict(engaged=True, v=20.0, vclu_mph=45.5, ax=0.3, vset_mph=55.0, gap_level=3, target=True, d=25.0, rel=-1.5,
                                     gas=True, brake=True, raw_max=math.inf, ax_valid=True, net_stop=False, net_max=math.inf, urgency=0.0))
    o = law.last
    self.assertEqual(out, AccOutput(o["aReqRaw"], o["aReqValue"], o["JerkUpperLimit"], o["JerkLowerLimit"], o["ComfortBandUpper"],
                                    o["ComfortBandLower"], bool(o["stopreq"]), o["status"], o["ref"]))
    law.update(1.02, NO_TARGET, ego(), cruise())
    self.assertEqual((calls[-1]["target"], calls[-1]["engaged"]), (False, True))
    law.update(1.04, NO_TARGET, ego(), cruise(enabled=False))
    self.assertFalse(calls[-1]["engaged"])
    law.update(1.06, tgt, Ego(a_long_esp=-3.0, a_long_esp_valid=False), cruise())
    self.assertFalse(calls[-1]["ax_valid"])  # the validity of the ESP acceleration reaches the model

  def test_main_off(self):
    law = StockLikeLaw()
    for _ in range(10):
      law.update(0.0, NO_TARGET, ego(ax=0.5), cruise(vset_mph=80.0))
    self.assertTrue(law.model.engaged_prev)
    self.assertNotEqual(law.model.axf, 0.0)
    self.assertEqual(law.update(0.0, NO_TARGET, ego(ax=1.0), cruise(main_on=False)), MAIN_OFF_OUTPUT)
    self.assertFalse(law.model.engaged_prev)  # reset once
    self.assertEqual(law.model.axf, 0.0)
    self.assertIsNone(law.last)
    law.update(0.0, NO_TARGET, ego(ax=1.0), cruise(main_on=False))
    self.assertEqual(law.model.axf, 0.0)  # not updated while off
    self.assertEqual((MAIN_OFF_OUTPUT.a_req_raw, MAIN_OFF_OUTPUT.a_req_value, MAIN_OFF_OUTPUT.status, MAIN_OFF_OUTPUT.ref_distance),
                     (0.0, 0.0, 0, 204.6))

  def test_gap_out_of_range(self):
    # a level outside 1-4 is no fault: the last valid level, or level 3 before any; it is not a change of the level
    tgt = Target(True, TargetSource.RADAR, 3, 40.0, 0.0)
    law = StockLikeLaw()
    for gap in (0, 5, -1):
      out = law.update(0.0, tgt, ego(), cruise(gap=gap))
      self.assertEqual(out.ref_distance, gap_policy(20.0, 3, 'flat'), gap)
      self.assertEqual((law.model.prev_gap, law.model.gap_changed, law.last_gap), (0, False, 0))
    law.update(0.0, tgt, ego(), cruise(gap=1))
    self.assertFalse(law.model.gap_changed)  # 3 (stand-in) -> 1 is not a change
    for gap in (0, 7):
      self.assertEqual(law.update(0.0, tgt, ego(), cruise(gap=gap)).ref_distance, gap_policy(20.0, 1), gap)
    self.assertEqual((law.model.prev_gap, law.model.gap_changed, law.last_gap), (1, False, 1))
    law.update(0.0, tgt, ego(), cruise(gap=2))
    self.assertTrue(law.model.gap_changed)
    # also while not engaged (the frame still carries the status and the reference distance)
    law = StockLikeLaw()
    self.assertEqual(law.update(0.0, tgt, ego(), cruise(enabled=False, gap=0)).ref_distance, gap_policy(20.0, 3, 'flat'))
    # main switch off: the off frame, whatever the level
    self.assertEqual(law.update(0.0, tgt, ego(), cruise(main_on=False, gap=0)), MAIN_OFF_OUTPUT)

  def test_unset_set_speed(self):
    # openpilot's unset set speed (255 km/h, VSetDis 158 mph): the cluster speed is the set speed until a valid one arrives
    law = StockLikeLaw()
    calls = []
    orig = law.model.update

    def spy(**kw):
      calls.append(kw)
      return orig(**kw)
    law.model.update = spy
    c = replace(cruise(vset_mph=158.0), set_speed_valid=False)
    out = law.update(0.0, NO_TARGET, ego(v=20.0, vclu=44.5), c)
    self.assertEqual(calls[-1]["vset_mph"], 44.5)
    self.assertEqual(out.a_req_raw, 0.0)  # the cluster speed equals the set speed: no step
    law.update(0.02, NO_TARGET, ego(v=20.0, vclu=44.5), cruise(vset_mph=50.0))
    self.assertEqual(calls[-1]["vset_mph"], 50.0)
    # from the car control: setSpeed 255 km/h is unset, V_CRUISE_MAX 145 km/h is valid
    for kph, valid in ((255.0, False), (250.0, False), (145.0, True), (0.0, True)):
      CC = SimpleNamespace(enabled=True, longActive=True, cruiseControl=SimpleNamespace(override=False),
                           hudControl=SimpleNamespace(setSpeed=kph / 3.6, leadDistanceBars=2))
      CS = SimpleNamespace(main_cruise_enabled=True, is_metric=False)
      self.assertEqual(Cruise.from_car_control(CC, CS).set_speed_valid, valid, kph)
    CC.hudControl.setSpeed = 255.0 / 3.6
    self.assertEqual(Cruise.from_car_control(CC, CS).set_speed_mph, 158.0)  # what the frame sends

  def test_hold_without_target(self):
    # the stop hold at a standstill behind a stopped lead; then the target is lost (frame lost, radar stale, dropped)
    lead = Target(True, TargetSource.RADAR, 3, 4.0, 0.0)
    for hold in (True, False):
      law = StockLikeLaw(StockAccParams(hold_without_target=hold))
      self.assertEqual(law.model.hold_without_target, hold)
      e = ego(v=0.0, vclu=0.0)
      for _ in range(20):
        out = law.update(0.0, lead, e, cruise(vset_mph=40.0))
      self.assertTrue(out.stop_req)
      outs = [law.update(0.0, NO_TARGET, e, cruise(vset_mph=40.0)) for _ in range(100)]
      if hold:
        # the hold stays: StopReq, both requests 0
        self.assertTrue(all(o.stop_req and o.a_req_raw == 0.0 and o.a_req_value == 0.0 for o in outs))
      else:
        # the reference: the speed control asks to move, the hold ends and the ramp climbs toward the set speed
        self.assertFalse(outs[0].stop_req)
        self.assertGreater(outs[-1].a_req_value, 0.5)
    # the target returns and stays stopped: the hold stays; it pulls away: the law asks to move, the hold ends
    law = StockLikeLaw()
    for _ in range(20):
      law.update(0.0, lead, e, cruise(vset_mph=40.0))
    for _ in range(10):
      law.update(0.0, NO_TARGET, e, cruise(vset_mph=40.0))
    self.assertTrue(law.update(0.0, lead, e, cruise(vset_mph=40.0)).stop_req)
    away = Target(True, TargetSource.RADAR, 3, 12.0, 2.0)
    outs = [law.update(0.0, away, e, cruise(vset_mph=40.0)) for _ in range(200)]
    k = next(i for i, o in enumerate(outs) if not o.stop_req)
    self.assertGreater(outs[k].a_req_raw, L.RESTART_A)
    # gas releases the hold without a target
    law = StockLikeLaw()
    for _ in range(20):
      law.update(0.0, lead, e, cruise(vset_mph=40.0))
    law.update(0.0, NO_TARGET, e, cruise(vset_mph=40.0))
    self.assertTrue(law.model.stopreq)
    self.assertFalse(law.update(0.0, NO_TARGET, ego(v=0.0, vclu=0.0, gas=True), cruise(vset_mph=40.0)).stop_req)
    self.assertFalse(law.update(0.0, NO_TARGET, e, cruise(vset_mph=40.0)).stop_req)  # not again without a target
    # longitudinal control inactive (the shaping step resets the law): the hold ends
    law = StockLikeLaw()
    for _ in range(20):
      law.update(0.0, lead, e, cruise(vset_mph=40.0))
    law.update(0.0, NO_TARGET, e, cruise(vset_mph=40.0))
    law.reset()
    self.assertFalse(law.model.stopreq)

  def test_reset_is_the_ramp_only(self):
    law = StockLikeLaw()
    for g in (3, 2, 3):
      for _ in range(30):
        law.update(0.0, NO_TARGET, ego(vclu=40.0, ax=0.5), cruise(gap=g, vset_mph=70.0))
    m = law.model
    self.assertGreater(m.areq, 0.3)
    axf, gap_changed = m.axf, m.gap_changed
    m.stopreq = True
    law.reset()
    self.assertEqual((m.areq, m.stopreq), (0.0, False))
    self.assertEqual((m.axf, m.gap_changed, m.engaged_prev), (axf, gap_changed, True))

  def test_params(self):
    law = StockLikeLaw(StockAccParams(speed_profile='B', gap3_profile='rise'))
    self.assertEqual((law.model.speed_profile, law.model.gap3_profile), ('B', 'rise'))
    law = StockLikeLaw()
    self.assertEqual((law.model.speed_profile, law.model.gap3_profile, law.model.input_mode, law.model.hold_without_target),
                     ('A', 'auto', 'raw', True))
    for bad in (dict(speed_profile='C'), dict(gap3_profile='up')):
      with self.assertRaises(ValueError):
        StockLikeLaw(StockAccParams(**bad))


class TestLawParity(unittest.TestCase):
  """The in-tree law (through StockLikeLaw, as the mode calls it, with hold_without_target off) against the reference model
  (version 4, input_mode 'raw') on recorded inputs: seven 60 s windows of stock-cruise drives (stop and go with a gas override
  and gap changes, main switch off and on, level 3 before and after a change, level 1 on the highway). The target inputs are
  the raw radar track of the car unit's target (d_in, r_in). Fixture and generator: untracked/stockacc_build/make_law_fixture.py
  (the reference's outputs, run fresh per window). Every output field must match on every frame within 1e-6."""

  def test_every_field_on_every_frame(self):
    z = np.load(FIXTURE)
    v = ((z["wrl"].astype(np.int64) * 0.03125 + 0.0) / 3.6 + (z["wrr"].astype(np.int64) * 0.03125 + 0.0) / 3.6) / 2
    vanz8 = z["vanz8"].astype(np.int64)
    vanz = ((vanz8 >> 2) * 0.5 + 0.0) + ((vanz8 & 3) * 0.125 + 0.0)
    esp = z["esp"].astype(np.int64) * 0.01 + -10.23
    d_in, r_in = z["d_in"], z["r_in"]
    win = z["win"]
    n = len(win)
    checked = 0
    stops = 0
    law = None
    for i in range(n):
      if i == 0 or win[i] != win[i - 1]:
        law = StockLikeLaw(StockAccParams(hold_without_target=False))
      present = bool(z["noobj"][i] == 0)
      tgt = Target(present, TargetSource.RADAR if present else TargetSource.NONE, 0 if present else -1, float(d_in[i]), float(r_in[i]))
      e = Ego(v_wheels_rear=float(v[i]), v_cluster_mph=float(vanz[i]), a_long_esp=float(esp[i]), gas_pressed=bool(z["aclact"][i] > 0),
              driver_braking=bool(z["drvbrk"][i] > 0))
      c = Cruise(enabled=bool(z["accmode"][i] > 0), main_on=bool(z["main"][i] > 0), gap=int(z["gap"][i]), set_speed_mph=float(z["vset"][i]))
      out = law.update(i * 0.02, tgt, e, c)
      if not z["run"][i]:
        self.assertEqual(out, MAIN_OFF_OUTPUT, i)
        continue
      exp = (z["raw100"][i] / 100, z["areq100"][i] / 100, z["ju10"][i] / 10, z["jl10"][i] / 10, z["cbu50"][i] / 50, z["cbl50"][i] / 50,
             int(z["stopreq"][i]), int(z["status"][i]), float(z["ref"][i]))
      got = (out.a_req_raw, out.a_req_value, out.jerk_upper, out.jerk_lower, out.comfort_upper, out.comfort_lower, int(out.stop_req),
             out.status, out.ref_distance)
      for name, a, b in zip(("aReqRaw", "aReqValue", "JerkUpper", "JerkLower", "ComfortUpper", "ComfortLower", "StopReq", "status", "ref"),
                            got, exp, strict=True):
        self.assertLessEqual(abs(a - b), 1e-6, f"frame {i} {name}: {a} != {b}")
      checked += 1
      stops += out.stop_req
    self.assertEqual(n, 21000)
    self.assertGreater(checked, 17000)
    self.assertGreater(stops, 500)
    self.assertGreater(z["rt_ok"][z["noobj"] == 0].mean(), 0.95)  # mostly the raw track, not the stand-in


if __name__ == "__main__":
  unittest.main()
