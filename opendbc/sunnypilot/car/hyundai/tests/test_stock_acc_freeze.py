"""
Freeze test of the stock-like cruise copy (controller 2, HyundaiStockLikeAcc = 1).

The copy of the car's own cruise is frozen: it must send the same bytes after every later change. This test replays real CAN of
a few short windows through the Hyundai car interface the way card drives it (update -> apply -> update_after_send), once per
card step, and compares every sent cruise frame (SCC11 0x420, SCC12 0x421, SCC14 0x389, byte for byte), the target the selector
returned on every radar cycle and the mode's own state per step against a stored file (data/stock_acc_freeze_expected.npz).
The stored inputs are data/stock_acc_freeze_inputs.npz. Do not regenerate the expected file to make this test pass: a difference
means the copy changed. Both files were made once from the code of opendbc 198c08d0c (the copy as it was installed on the car)
by untracked/stockacc_build/c3/make_freeze_fixture.py in the superproject checkout, which also lists the sources of the windows.

THE COPY IS NOW LAW VERSION 5 (user decision 12-18, "make the copy closer to the car's own cruise"; StockAccParams.hard_brake_v5, on in
DEFAULT_PARAMS). Version 4 brakes as early as the car's cruise unit in hard braking, but its peak is weaker: for a lead braking at
3 m/s^2 or more the car's request reaches -3.0 in 16 of 16 cases, version 4 in 7 of 16 (median peak -3.34 against -2.85). Version 5 adds
to the distance control 0.5 m/s^2 per m/s^2 of the car's own filtered deceleration below -1.5, weighted by how hard the control already
brakes (0 above -0.5, 1 below -1.5). Only the expected data of three windows was regenerated for it (with the maker above, from the
tree of this change; the stored inputs are byte for byte the old ones, the digests below are unchanged): approach, lowspeed and stop,
in the stored arrays scc_dat and states (a_req_raw, a_req_value, jerk_lower, reported_accel). All three are moments where the car's
filtered acceleration is below -1.5 m/s^2 with the control asking for -0.5 or less (the term acts in 184, 34 and 56 of the law updates;
the lowspeed window also carries the difference for 14 more updates through the jerk limit), and the other six windows are byte for byte
the old ones. Differences, old to new aReqValue: approach -2.14 to -2.37 (up to 0.37 deeper), stop -2.05 to -2.22 (0.17), lowspeed -0.57
to -0.64 (0.07 at the most; the pair -1.03 to -1.08 is 0.05). Rollback: hard_brake_v5=False in DEFAULT_PARAMS gives version 4 exactly
and these windows return to the version-4 data (the data of version 4 is kept in untracked/stockacc_build/hardbrake_v5/freeze_backup).
Proof and numbers: untracked/stockacc_build/hardbrake_v5/README.md.

Windows (all with the mode on, a fresh car interface per window):
  approach    route 000001ea (drive with openpilot longitudinal and the mode on), 9 s: a car ahead appears, the car brakes from 19 to
              13 m/s for it (relative speed down to -8.6 m/s)
  follow      same route, 9 s, gap level 2 and a changing set speed: following a car at 40 m
  gapchange   same route, 9 s: the gap level changes from 1 to 3 while following (the level-3 reference distance changes profile)
  notarget    same route, 9 s: no car ahead, speed control at 17 m/s
  lowspeed    same route, 9 s: a close lead (6-22 m) at 2-7 m/s, braking and moving off again
  lostradar   same real CAN as follow with radar frames removed: frame 0x21A lost for six cycles, then the whole radar silent for
              1.5 s (the radar goes stale, the input fault rises and clears)
  stop        a stock-cruise drive (route 000001c0, openpilot did not drive there): the cruise state comes from the unit's own
              frames; the car stops behind a lead and holds (StopReq)
  restart     the same stock-cruise drive (000001c0), 8 s: the hold ends and the car moves off behind the lead
  gaspress    route 000001ea, 8 s: following with a gas press (override) and the return to the cruise
12-20: the SCC12 following-distance field (bits 37-40) is now the car's own bar + 5 instead of min(bar, 3). The stored file stays as it is;
load_expected() maps its SCC12 frames to the new encoding (that field and the checksum only), so every other bit is still compared as stored.
The CAN stored is only the part the interface reads: the addresses its parsers and the mode use (checked at the making: the same
output as with all CAN).
"""
import dataclasses
import hashlib
import os
import unittest

import numpy as np

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.can_definitions import CanData
from opendbc.car.car_helpers import interfaces
from opendbc.car.hyundai.hyundaican import hyundai_checksum
from opendbc.car.hyundai.values import CAR
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS
from opendbc.sunnypilot.car.hyundai.values import RadarType
from opendbc.sunnypilot.car.interfaces import setup_interfaces

PALISADE = CAR.HYUNDAI_PALISADE_2023
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
INPUTS = os.path.join(DATA, "stock_acc_freeze_inputs.npz")
EXPECTED = os.path.join(DATA, "stock_acc_freeze_expected.npz")
WINDOWS = ("approach", "follow", "gapchange", "notarget", "lowspeed", "lostradar", "stop", "restart", "gaspress")
SCC_ADDRS = (0x420, 0x421, 0x389)
LongCtrlState = structs.CarControl.Actuators.LongControlState
LONG_CTRL_STATES = ("off", "pid", "stopping", "starting")  # the index stored in the carControl table

# columns of the stored carControl table
CC_COLS = ("enabled", "latActive", "longActive", "override", "accel", "longControlState", "setSpeed", "leadDistanceBars",
           "driverMonitoringEscalation")
# the mode's own state per step (acc.output, acc.target and the flags), stored as float64
STATE_COLS = ("a_req_raw", "a_req_value", "jerk_upper", "jerk_lower", "comfort_upper", "comfort_lower", "stop_req", "status",
              "ref_distance", "t_present", "t_d_rel", "t_v_rel", "t_track_id", "radar_stale", "input_fault", "faulted", "acc_faulted",
              "reported_accel")


def make_car():
  """The Palisade 2023 (CAN-FD blended) with openpilot longitudinal control, full radar and the stock-like copy (param 1)."""
  fp = gen_empty_fingerprint()
  fp[0].update(dict.fromkeys(range(0x210, 0x220), 32))  # the radar's track frames on bus 0
  fp[2][0x50] = 16  # LKAS from the camera: LKA steering
  CarInterface = interfaces[PALISADE]
  CP = CarInterface.get_params(PALISADE, fp, [], True, False, False)
  CP_SP = CarInterface.get_params_sp(CP, PALISADE, fp, [], True, False, False)
  setup_interfaces(CarInterface, CP, CP_SP, [{"RadarTracks": str(RadarType.FULL_RADAR)}, {"HyundaiStockLikeAcc": "1"}], None, None)
  return CarInterface(CP, CP_SP)


def window_steps(data, name):
  """[(step time ns, [(can time ns, [CanData]) ...], carControl row)] of one stored window"""
  step_t = data[f"{name}_step_t"]
  cc = data[f"{name}_cc"]
  step = data[f"{name}_can_step"]
  t = data[f"{name}_can_t"]
  addr = data[f"{name}_can_addr"]
  bus = data[f"{name}_can_bus"]
  ln = data[f"{name}_can_len"]
  dat = data[f"{name}_can_dat"].tobytes()
  off = np.concatenate([[0], np.cumsum(ln.astype(np.int64))])
  steps = [[] for _ in range(len(step_t))]
  last = None
  for i in range(len(step)):
    frame = CanData(int(addr[i]), dat[off[i]:off[i + 1]], int(bus[i]))
    key = (int(step[i]), int(t[i]))
    if key == last:
      steps[key[0]][-1][1].append(frame)  # the frames of one packet share its time
    else:
      steps[key[0]].append((int(t[i]), [frame]))
      last = key
  return [(int(step_t[k]), steps[k], cc[k]) for k in range(len(step_t))]


def run_window(steps):
  """Card order per step: update -> apply -> update_after_send. Returns the sent cruise frames, the selector's targets and the
  mode's state per step."""
  ci = make_car()
  acc = ci.CC.stock_acc
  assert acc is not None
  targets = []
  step_no = [0]
  orig = acc.selector.update

  def hook(t, radar, cam, ego, cruise):
    tgt = orig(t, radar, cam, ego, cruise)
    targets.append((step_no[0], t, float(tgt.present), float(tgt.source), float(tgt.track_id), tgt.d_rel, tgt.v_rel))
    return tgt
  acc.selector.update = hook

  scc = []  # (step, address, bus, bytes)
  states = []
  acc_faulted = []
  for k, (t_ns, packets, row) in enumerate(steps):
    step_no[0] = k
    cs, _ = ci.update(packets)
    acc_faulted.append(bool(cs.accFaulted))
    CC = structs.CarControl()
    CC.enabled, CC.latActive, CC.longActive, CC.cruiseControl.override = (bool(row[0]), bool(row[1]), bool(row[2]), bool(row[3]))
    CC.actuators.accel = float(row[4])
    CC.actuators.longControlState = getattr(LongCtrlState, LONG_CTRL_STATES[int(row[5])])
    CC.hudControl.setSpeed = float(row[6])
    CC.hudControl.leadDistanceBars = int(row[7])
    CC.driverMonitoringEscalation = bool(row[8])
    actuators, sends = ci.apply(CC.as_reader(), structs.CarControlSP(), t_ns)
    for addr, dat, bus in sends:
      if addr in SCC_ADDRS:
        scc.append((k, int(addr), int(bus), bytes(dat)))
    ci.update_after_send()
    out, tgt = acc.output, acc.target
    states.append((out.a_req_raw, out.a_req_value, out.jerk_upper, out.jerk_lower, out.comfort_upper, out.comfort_lower,
                   float(out.stop_req), float(out.status), out.ref_distance, float(tgt.present), tgt.d_rel, tgt.v_rel,
                   float(tgt.track_id), float(acc.radar_stale), float(acc.input_fault), float(acc.faulted), float(acc.acc_faulted),
                   float(actuators.accel)))
  return dict(scc=scc, targets=np.array(targets, float).reshape(-1, 7), states=np.array(states, float).reshape(-1, len(STATE_COLS)),
              acc_faulted=np.array(acc_faulted, np.uint8))


def pack_output(res):
  """arrays of one window's output, as stored"""
  scc = res["scc"]
  return dict(scc_step=np.array([s[0] for s in scc], np.uint32), scc_addr=np.array([s[1] for s in scc], np.uint16),
              scc_bus=np.array([s[2] for s in scc], np.uint8), scc_len=np.array([len(s[3]) for s in scc], np.uint8),
              scc_dat=np.frombuffer(b"".join(s[3] for s in scc), np.uint8), targets=res["targets"], states=res["states"],
              acc_faulted=res["acc_faulted"])


def load_expected():
  """The stored expected data with the SCC12 following-distance field in today's encoding (12-20). The file was made when the blended SCC12 sent
  min(bar, 3) in bits 37-40; the car controller now sends the car's own bar + 5 there (hyundaican.blended_scc12_tau_gap). The file is not
  regenerated: every stored SCC12 frame gets its field + 5 (the windows have bars 1-3 only; a stored 0 stays 0) and the checksum of bytes 1-7 again,
  and every other bit and every other array stay as stored, so a difference anywhere else still fails."""
  raw = np.load(EXPECTED)
  out = {k: raw[k] for k in raw.files}
  for name in WINDOWS:
    dat = out[f"{name}_scc_dat"].copy()
    addrs, lens = out[f"{name}_scc_addr"], out[f"{name}_scc_len"]
    starts = np.concatenate([[0], np.cumsum(lens, dtype=np.int64)])
    for i in np.flatnonzero(addrs == 0x421):
      frame = bytearray(dat[starts[i]:starts[i + 1]].tobytes())
      x = int.from_bytes(frame, "little")
      old = (x >> 37) & 0xF
      assert old <= 3, (name, i, old)
      if old:
        x = (x & ~(0xF << 37)) | ((old + 5) << 37)
        frame = bytearray(x.to_bytes(len(frame), "little"))
        frame[0] = hyundai_checksum(bytes(frame[1:8]))
      dat[starts[i]:starts[i + 1]] = np.frombuffer(bytes(frame), np.uint8)
    out[f"{name}_scc_dat"] = dat
  return out


# the parameters of the copy, as pinned at the freeze (every field that existed then). Fields added later are not listed here: their
# off value is the copy's behavior, which the replay above proves byte for byte.
PINNED_PARAMS = dict(
  radar_stale_s=0.3, radar_fault_s=1.0, input_recover_s=2.0, camera_stale_s=0.3, cluster_from_selector=True, speed_profile="A",
  gap3_profile="auto", hold_without_target=True, accel_min=-3.5, accel_max=2.0, jerk_max=12.7, comfort_max=1.26)


class TestFreezeStockCopy(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.inputs = np.load(INPUTS)
    cls.expected = load_expected()

  def test_default_params_are_the_pinned_literal(self):
    fields = {f.name: getattr(DEFAULT_PARAMS, f.name) for f in dataclasses.fields(DEFAULT_PARAMS)}
    for k, v in PINNED_PARAMS.items():
      self.assertIn(k, fields)
      self.assertEqual(fields[k], v, k)
      self.assertEqual(type(fields[k]), type(v), k)

  def test_the_copy_is_law_version_5(self):
    # the one change since the freeze (user decision 12-18): see the module docstring
    from opendbc.sunnypilot.car.hyundai.stock_acc import law
    self.assertTrue(DEFAULT_PARAMS.hard_brake_v5)
    self.assertEqual((law.HARD_AXF0, law.HARD_GAIN, law.HARD_GATE_LO, law.HARD_GATE_HI), (-1.5, 0.5, -0.5, -1.5))

  def test_law_tables_and_selector_parameters_are_the_pinned_ones(self):
    from opendbc.sunnypilot.car.hyundai.stock_acc import law
    from opendbc.sunnypilot.car.hyundai.stock_acc.law_fit import FIT
    from opendbc.sunnypilot.car.hyundai.stock_acc.target import STOCK_TARGET_PARAMS
    digest = hashlib.sha256(repr(sorted(FIT.items())).encode()).hexdigest()[:16]
    self.assertEqual(digest, self.expected["fit_digest"].item())
    digest = hashlib.sha256(repr(sorted(STOCK_TARGET_PARAMS.items())).encode()).hexdigest()[:16]
    self.assertEqual(digest, self.expected["target_params_digest"].item())
    # INPUT_QUANTIZE and AL_LSQ were the law's switches back to version 3 (removed on 12-21: version 4 is the only one). Their names and
    # their version-4 values stay in the digest, so that the recorded file does not change
    fixed = {"INPUT_QUANTIZE": False, "AL_LSQ": True}
    names = ("DT", "K_POS_STEP", "K_POS_STEP_B", "K_NEG_STEP", "SPEED_NEG_MIN", "GAP_SCALE", "K_KIN", "S_KIN", "NEED0", "A_FLOOR_V", "A_FLOOR",
             "A_FLOOR_PANDA", "V_STOPREQ", "RESTART_A", "INPUT_DELAY", "INPUT_QUANTIZE", "TARGET_JUMP", "AL_WINDOW", "AL_LSQ", "AXF_TAU",
             "NO_TARGET_REF")
    consts = repr({k: fixed[k] if k in fixed else getattr(law, k) for k in names})
    self.assertEqual(hashlib.sha256(consts.encode()).hexdigest()[:16], self.expected["law_consts_digest"].item())

  def check_window(self, name):
    steps = window_steps(self.inputs, name)
    out = pack_output(run_window(steps))
    for key, arr in out.items():
      exp = self.expected[f"{name}_{key}"]
      self.assertEqual(arr.shape, exp.shape, f"{name}.{key}")
      if key == "states":
        for j, col in enumerate(STATE_COLS):
          bad = np.flatnonzero(~((arr[:, j] == exp[:, j]) | (np.isnan(arr[:, j]) & np.isnan(exp[:, j]))))
          self.assertEqual(len(bad), 0, f"{name}.states.{col}: first difference at step {bad[:1]}")
      else:
        bad = np.flatnonzero(arr.reshape(len(arr), -1)[:, 0] != exp.reshape(len(exp), -1)[:, 0]) if arr.size else []
        self.assertTrue(np.array_equal(arr, exp, equal_nan=True), f"{name}.{key} differs (first of column 0 at {list(bad[:1])})")

  def test_windows_are_not_trivial(self):
    # the stored windows really exercise the mode: cruise frames sent, targets found, engaged
    for name in WINDOWS:
      exp = {k: self.expected[f"{name}_{k}"] for k in ("scc_step", "targets", "states")}
      self.assertGreater(len(exp["scc_step"]), 100, name)
      self.assertGreater(len(exp["targets"]), 20, name)
    self.assertGreater(np.max(self.expected["follow_states"][:, STATE_COLS.index("t_present")]), 0)
    self.assertGreater(np.max(self.expected["stop_states"][:, STATE_COLS.index("stop_req")]), 0)
    self.assertGreater(np.max(self.expected["lostradar_states"][:, STATE_COLS.index("radar_stale")]), 0)
    self.assertGreater(np.max(self.expected["lostradar_states"][:, STATE_COLS.index("input_fault")]), 0)
    self.assertEqual(np.max(self.expected["notarget_states"][:, STATE_COLS.index("t_present")]), 0)
    # restart: the hold (StopReq) is set and then released while the car speeds up; gaspress: the requests are 0 under the override
    stop = self.expected["restart_states"][:, STATE_COLS.index("stop_req")]
    self.assertTrue(stop.max() > 0 and stop[-1] == 0, "restart window: hold, then released")
    self.assertGreater(self.expected["restart_states"][-1, STATE_COLS.index("a_req_value")], 0.5)
    gas = self.expected["gaspress_states"]
    self.assertGreater(np.sum(gas[:, STATE_COLS.index("a_req_value")] == 0.0), 20)
    self.assertGreater(np.max(gas[:, STATE_COLS.index("a_req_value")]), 0.0)

  def test_hold_entry_conditions(self):
    # StopReq is set only below V_STOPREQ (0.85 m/s) and nearer than 8 m behind a target while the law asks to brake; pinned at both
    # sides of each limit (a mutation of the 8 m to 9 m, or of the speed, must fail here)
    from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import Cruise, Ego
    from opendbc.sunnypilot.car.hyundai.stock_acc.law import StockLikeLaw
    from opendbc.sunnypilot.car.hyundai.stock_acc.target import Target, TargetSource

    def hold(v, d):
      law = StockLikeLaw(DEFAULT_PARAMS)
      ego = Ego(v_wheels_rear=v, v_cluster_mph=v * 2.23694, a_long_esp=0.0)
      cruise = Cruise(main_on=True, enabled=True, gap=3, set_speed_mph=0.0, set_speed_valid=True)  # set speed below the speed: raw < 0
      out = None
      for k in range(30):
        out = law.update(1.0 + 0.02 * k, Target(True, TargetSource.RADAR, 0, d, 0.0), ego, cruise)
      return out.stop_req
    # (the law's input stage lowers the distance by 0.1 m: the limit sits at 8.1 m of the radar's distance)
    self.assertTrue(hold(0.5, 7.9))
    self.assertTrue(hold(0.5, 7.0))
    self.assertFalse(hold(0.5, 8.3))
    self.assertFalse(hold(0.5, 9.0))
    self.assertTrue(hold(0.8, 5.0))
    self.assertFalse(hold(0.9, 5.0))


def _add_window_tests():
  for _name in WINDOWS:
    setattr(TestFreezeStockCopy, f"test_window_{_name}", lambda self, n=_name: self.check_window(n))


_add_window_tests()

if __name__ == "__main__":
  unittest.main()
