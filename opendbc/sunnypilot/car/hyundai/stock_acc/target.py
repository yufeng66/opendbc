"""
Target selection of the stock-like cruise: which radar track the car follows.

StockTargetSelector is the target choice of the Palisade's own adaptive cruise (the "ADRV" unit), identified from logs:
a port of the reference model untracked/c3x_logs_2026-12-17/stockacc_target/stock_target.py, version 2.1 of 2026-12-18
(class StockTarget, report.txt in that folder) with the same arithmetic in the same order. On held-out stock-cruise routes
the reference has the same target as the car's unit in 98.2-98.6 % of the engaged radar cycles. The mode calls it once per
complete radar cycle (about 20 Hz), engaged or not, as the unit runs; the target is held between cycles.

The unit reports the target track's own LONG_DIST / REL_SPEED (0.10 s later, no sign of filtering), so the target carries
the raw values of the track at the cycle.

Known gaps: targets that exist only in the car camera's list are not modeled (21 events in 17 h of stock cruise); takes
beyond about 60 m are late or early against the unit.

Lost radar frames (not in the reference: the car's unit does not see our CAN losses). The parser carries the track of a
lost frame for up to two cycles with the same id (inputs.py, RADAR_CARRY_CYCLES), so the selector sees no gap; a longer
loss ends the track, and its new id when the frame returns is taken up by the reference's own carry-over (rule 6). The
selector itself is the reference: without a carried track the port equals the reference on every cycle.
"""
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum

from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import CAMERA_STATUS_IN_LANE, CamFrame, CamObject, Cruise, Ego, RadarFrame


class TargetSource(IntEnum):
  NONE = 0
  RADAR = 1
  CAMERA = 2


@dataclass(frozen=True, slots=True)
class Target:
  present: bool = False  # the car follows this target and the cluster shows a lead
  source: TargetSource = TargetSource.NONE
  track_id: int = -1  # radar: RadarTrack.track_id (stable while the radar keeps the object), -1 = none
  d_rel: float = 0.0  # m, the track's LONG_DIST
  v_rel: float = 0.0  # m/s, the track's REL_SPEED


NO_TARGET = Target()


class TargetSelector(ABC):
  @abstractmethod
  def update(self, t: float, radar: RadarFrame, cam_objects: CamFrame, ego: Ego, cruise: Cruise) -> Target:
    """Once per complete radar cycle. t: CAN time of the cycle in s. Returns the target to follow, or NO_TARGET."""

  def reset(self) -> None:
    """Clear internal state (optional)."""


# The parameter block of the reference (stock_target.py P, version 2.1), with its comments.
# Parameter sources: coordinate-descent fit on each half of the 52 stock-cruise routes. Each comment gives the two halves'
# values; where they differ, the value here lies between them. The version-2 parameters (D_ARC to RS_BORN) were chosen on
# each half with the study's candidate model (cand.py).
STOCK_TARGET_PARAMS = dict(
  YAW_TAU=0.3,      # s, low-pass of the yaw rate for the path curvature. Halves: 0.3 / 0.3 (0.15, 0.5, 0.8 worse)
  W_IN=1.6,         # m, |off| to enter the path. Halves: 1.6 / 1.6 (the radar lane flag does most of the gating of takes)
  W_OUT=1.8,        # m, |off| to leave the path, at 0 m. Halves: 1.8 / 1.8
  W_D_OUT=0.006,    # m per m, growth of the leave window with distance (2.4 m at 100 m). Halves: 0.003 / 0.006
  T_IN=0.25,        # s inside before an object is in the path. Halves: 0.3 / 0.2
  T_OUT=0.15,       # s outside before an object leaves the path. Halves: 0.2 / 0.1
  D_TAKE=120.0,     # m, no take beyond. Halves: 130 / 120 (the earlier crossing study: cap near 120 m)
  D_KEEP=130.0,     # m, the target is dropped beyond. Halves: 150 / 120 (0.1 % of ADRV target time is beyond 120 m, max 150 m)
  V_STAND=15.0,     # m/s, no take of a never-moving object above this ego speed. Halves: 14 / 16 (earlier study: max 16 m/s)
  Q_STAND=80,       # track quality needed for a never-moving object. Halves: 80 / 80
  Q_TAKE=40,        # track quality needed for a take of a moving object, unless the car camera confirms it. Halves: 40 / 40
  CAM_DD=3.0, CAM_DDR=0.15, CAM_DY=1.5, CAM_DV=2.5,   # camera confirmation tolerances (m, share of d, m, m/s); set by hand, not fitted
  # (v2) 12-18
  D_ARC=50.0,       # m, the path arc bends up to this distance only. Halves' choices: 55 / 50 (30-80 m tried; no limit, a straight tangent
                    # beyond the limit, and a limit of v_ego * 2-3 s all worse)
  CIL_DMAX=40.0,    # m, camera in-lane path only nearer than this. Halves' choices: 40 / 30 (50, 80, 130 worse on both)
  CIL_BEND=1.0,     # m, ... and only where the arc bends at least this much at the object. Halves' choices: 1.0 / 0.0 (0.5, 1.5 tried)
  CIL_DY=1.5,       # m, lateral tolerance radar object - camera in-lane object (= CAM_DY; not fitted)
  RS_T=1.0,         # s, carry-over window after the target's track ended. Halves: no effect / 1.0 better than 0.5
  RS_DD=3.0, RS_DY=1.0, RS_DV=1.5,   # m, m, m/s: carry-over tolerances; set by hand
  RS_BORN=1.0,      # s, how long before the loss the carry-over track may have started. 0.5-100 s give the same scores on the stock
                    # routes; 1.0 covers the second track of the 12-17 queue event (it started 0.4 s before the loss)
  # (v2.1) 12-18, after the third code review
  RS_VMOV=3.0,      # m/s, a carry-over track slower than this (absolute speed) is "not moving": above V_STAND it may take the target
                    # only if it is in the path by itself and inside the enter window W_IN (it does not inherit "in the path")
)

MOTION_STATIONARY = 1
MOTION_MOVING = 2
LANE_FLAG_EGO = 2  # NEW_SIGNAL_4: in the ego lane
CAM_INLANE = CAMERA_STATUS_IN_LANE  # car-camera slot status of the object in the ego lane (0x2d; the reference takes it in any slot)


class _Obj:
  __slots__ = ('ever_moving', 't_in', 't_out', 'in_path', 't_cil', 'born')

  def __init__(self, born):
    self.ever_moving = False
    self.t_in = 0.0
    self.t_out = 0.0
    self.in_path = False
    self.t_cil = 0.0  # s matched with the car camera's in-lane object (v2)
    self.born = born  # s, time of the object's first cycle (v2)


class StockTargetSelector(TargetSelector):
  """The rule in words (from the reference):
    1. Path: a circle arc from the yaw rate (low-pass YAW_TAU) and the ego speed; bend = curvature * min(d, D_ARC)^2 / 2;
       off = y - bend. (v2) The arc stops bending at D_ARC: beyond it the path keeps the lateral offset it has at D_ARC.
    2. An object enters the path after T_IN s with |off| < W_IN; it leaves after T_OUT s with |off| > W_OUT + W_D_OUT * d.
       (v2) An object that has matched the car camera's in-lane object (status 0x2d) for T_IN s is also in the path while
       it is nearer than CIL_DMAX and the arc bends at least CIL_BEND at it (a curve). Match: distance within
       max(CAM_DD, CAM_DDR * d), lateral within CIL_DY, speed within CAM_DV.
    3. A new target must also carry the radar's lane flag (NEW_SIGNAL_4 == 2), be nearer than D_TAKE, and either have track
       quality >= Q_TAKE or be confirmed by the car camera (an object within max(3 m, 15 %) in distance, 1.5 m laterally,
       2.5 m/s in speed).
    4. An object never classed moving (motion 2) is taken only below V_STAND, only while classed stationary (motion 1), with
       quality >= Q_STAND and with the car camera's confirmation.
    5. The target is the nearest object that passes these tests; the current target needs only to stay in the path and
       nearer than D_KEEP.
    6. (v2) When the target's track ends, the target moves within RS_T s to a track at its predicted place (distance within
       RS_DD of d + v_rel * elapsed time, lateral within RS_DY, speed within RS_DV) that started at most RS_BORN s before the
       loss. That track inherits "was moving" and "in the path" and needs no take test. Output during the window without
       such a track: no target. (The radar sometimes replaces a track by a second track on the same car; the second one is
       often classed stationary, and without this rule a slow queue car is dropped until the ego is below V_STAND.)
       (v2.1) Among several such tracks the one with the smallest distance error wins (ties: smallest lateral error, then
       input order). A track with absolute speed below RS_VMOV qualifies above V_STAND only if it is already in the path by
       itself (rule 2) and now inside the enter window (|off| < W_IN); it inherits "was moving" but not "in the path". This
       stops a hand-over to a parked car beside the path; a stopped car in the lane (the 12-17 queue: off 0.46 m at the
       hand-over) is still taken over.
  Inputs: the valid radar tracks (STATE 3 or 4) in slot order, the car camera's present objects with their slot status,
  the ego speed and the yaw rate in deg/s (ESP12, left positive)."""

  def __init__(self, params: dict | None = None):
    self.p = dict(STOCK_TARGET_PARAMS)
    if params:
      self.p.update({k: v for k, v in params.items() if k in STOCK_TARGET_PARAMS})
    self.reset()

  def reset(self) -> None:
    self.objs: dict[int, _Obj] = {}  # track id -> _Obj
    self.yaw_f = 0.0  # low-passed yaw rate, rad/s
    self.target: int | None = None  # track id of the current target (kept during the carry-over window after its track ended)
    self.t_last: float | None = None
    self.last_seen: tuple[float, float, float, float] | None = None  # (t, d, y, v_rel) of the target at its last cycle
    # (t, d, y, v_rel, ever_moving) of the target at its last cycle, while the carry-over window is open
    self.lost: tuple[float, float, float, float, bool] | None = None

  def _cam_match(self, d: float, y: float, v_rel: float, cams: list[CamObject], dy: float) -> bool:
    """True if one of the camera objects lies within the tolerances of the radar object"""
    p = self.p
    dd = max(p['CAM_DD'], p['CAM_DDR'] * d)
    for o in cams:
      if abs(o.d_rel - d) < dd and abs(o.y_rel - y) < dy and abs(o.v_rel - v_rel) < p['CAM_DV']:
        return True
    return False

  def update(self, t: float, radar: RadarFrame, cam_objects: CamFrame, ego: Ego, cruise: Cruise) -> Target:
    p = self.p
    dt = 0.05 if self.t_last is None else min(max(t - self.t_last, 0.0), 0.5)
    self.t_last = t
    a = dt / (p['YAW_TAU'] + dt) if p['YAW_TAU'] > 0 else 1.0
    self.yaw_f += a * (math.radians(ego.yaw_rate_deg) - self.yaw_f)
    v_ego = ego.v_ego
    curv = self.yaw_f / max(v_ego, 1.0)
    tracks = [trk for trk in radar.tracks if trk.valid]
    alive = {trk.track_id for trk in tracks}
    cams = list(cam_objects.objects)
    cams_inlane = [o for o in cams if o.status == CAM_INLANE]

    # (v2) carry-over of the target to another track at its predicted place, after its own track ended
    if self.lost is not None and t - self.lost[0] > p['RS_T']:
      self.lost = None
    if self.target is not None and self.target not in alive and p['RS_T'] > 0:
      o = self.objs.get(self.target)
      if o is not None and self.last_seen is not None:  # true only in the first cycle without the track
        self.lost = (self.last_seen[0], self.last_seen[1], self.last_seen[2], self.last_seen[3], o.ever_moving)
    carry = None
    carry_path = True
    if self.lost is not None:
      tl, dl, yl, vl, _ = self.lost
      best_err = None
      for trk in tracks:
        i = trk.track_id
        o = self.objs.get(i)
        if o is not None and o.born < tl - p['RS_BORN'] - 1e-6:
          continue
        err_d = abs(trk.d_rel - (dl + vl * (t - tl)))
        err_y = abs(trk.y_rel - yl)
        if not (err_d < p['RS_DD'] and err_y < p['RS_DY'] and abs(trk.v_rel - vl) < p['RS_DV']):
          continue
        # (v2.1) a track that is not moving (absolute speed below RS_VMOV) takes the target above V_STAND only if it is in the
        # path by itself (rule 2, from earlier cycles) and now inside the enter window; it then does not inherit "in the path"
        inherit = True
        if abs(v_ego + trk.v_rel) < p['RS_VMOV'] and v_ego > p['V_STAND']:
          dc = min(trk.d_rel, p['D_ARC'])
          if abs(trk.y_rel - curv * dc * dc / 2) >= p['W_IN'] or o is None or not o.in_path:
            continue
          inherit = False
        # (v2.1) the best match: smallest distance error, then smallest lateral error, then the first in input order
        if best_err is None or (err_d, err_y) < best_err:
          best_err = (err_d, err_y)
          carry = i
          carry_path = inherit

    best = None
    for trk in tracks:
      i = trk.track_id
      d, y = trk.d_rel, trk.y_rel
      o = self.objs.get(i)
      if o is None:
        o = self.objs[i] = _Obj(t)
      if i == carry:
        o.ever_moving = o.ever_moving or self.lost[4]
        if carry_path:
          o.in_path = True
          o.t_out = 0.0
        self.target = i
        self.lost = None
      if trk.motion_state == MOTION_MOVING:
        o.ever_moving = True
      # lane window with hysteresis
      dc = min(d, p['D_ARC'])
      bend = curv * dc * dc / 2
      off = abs(y - bend)
      o.t_in = o.t_in + dt if off < p['W_IN'] else 0.0
      o.t_out = o.t_out + dt if off > p['W_OUT'] + p['W_D_OUT'] * d else 0.0
      if not o.in_path and o.t_in >= p['T_IN'] - 1e-6:
        o.in_path = True
      elif o.in_path and o.t_out >= p['T_OUT'] - 1e-6:
        o.in_path = False
      # (v2) near, in a curve: the car camera's in-lane object also puts the object in the path
      o.t_cil = o.t_cil + dt if self._cam_match(d, y, trk.v_rel, cams_inlane, p['CIL_DY']) else 0.0
      cil_path = d < p['CIL_DMAX'] and abs(bend) >= p['CIL_BEND'] and o.t_cil >= p['T_IN'] - 1e-6
      if not (o.in_path or cil_path):
        continue
      if i == self.target:
        # the current target stays while it is in the path, in range and (if it never moved) the ego is slow
        if d > p['D_KEEP'] or (not o.ever_moving and v_ego > p['V_STAND']):
          continue
      else:
        # take conditions
        if d > p['D_TAKE'] or trk.lane_flag != LANE_FLAG_EGO:
          continue
        if o.ever_moving:
          if trk.track_quality < p['Q_TAKE'] and not self._cam_match(d, y, trk.v_rel, cams, p['CAM_DY']):
            continue
        else:
          if v_ego > p['V_STAND'] or trk.motion_state != MOTION_STATIONARY or trk.track_quality < p['Q_STAND']:
            continue
          if not self._cam_match(d, y, trk.v_rel, cams, p['CAM_DY']):
            continue
      if best is None or d < best.d_rel:
        best = trk

    for i in list(self.objs):
      if i not in alive:
        del self.objs[i]
    if best is None:
      if self.lost is None:
        self.target = None  # dropped by the rule, or the carry-over window closed
      return NO_TARGET
    if best.track_id != self.target:
      self.lost = None
    self.target = best.track_id
    self.last_seen = (t, best.d_rel, best.y_rel, best.v_rel)
    return Target(present=True, source=TargetSource.RADAR, track_id=best.track_id, d_rel=best.d_rel, v_rel=best.v_rel)
