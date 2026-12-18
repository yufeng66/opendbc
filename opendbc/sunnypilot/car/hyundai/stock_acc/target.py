"""
Target selection of the stock-like cruise: which radar track the car follows.

StockTargetSelector is the target choice of the Palisade's own adaptive cruise (the "ADRV" unit), identified from logs:
a port of the reference model untracked/c3x_logs_2026-12-17/stockacc_target/stock_target.py (class StockTarget, report.txt
in that folder) with the same arithmetic in the same order. On held-out stock-cruise routes the reference has the same
target as the car's unit in 97.8-98.4 % of the engaged radar cycles. The mode calls it once per complete radar cycle
(about 20 Hz), engaged or not, as the unit runs; the target is held between cycles.

The unit reports the target track's own LONG_DIST / REL_SPEED (0.10 s later, no sign of filtering), so the target carries
the raw values of the track at the cycle.

Known gaps: targets that exist only in the car camera's list are not modeled (21 events in 17 h of stock cruise); takes
beyond about 60 m are late or early against the unit.

Not in the reference (the car's unit does not see our CAN losses): an object that is absent from a cycle (no valid track
with its id) keeps its state (in-path timers, "was moving", and being the current target) for at most OBJ_KEEP_CYCLES
cycles; the reference deletes it at once. Together with the parser's carry-over of a lost radar frame (inputs.py,
RADAR_CARRY_CYCLES) one lost frame no longer restarts the target.
"""
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum

from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import CamFrame, Cruise, Ego, RadarFrame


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


# The parameter block of the reference (stock_target.py P), with its comments.
# Parameter sources: coordinate-descent fit on each half of the 52 stock-cruise routes. Each comment gives the two halves'
# values; where they differ, the value here lies between them.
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
)

MOTION_STATIONARY = 1
MOTION_MOVING = 2
LANE_FLAG_EGO = 2  # NEW_SIGNAL_4: in the ego lane
OBJ_KEEP_CYCLES = 2  # radar cycles an absent object keeps its state (not in the reference, which deletes it at once)


class _Obj:
  __slots__ = ('ever_moving', 't_in', 't_out', 'in_path', 'missed')

  def __init__(self):
    self.ever_moving = False
    self.t_in = 0.0
    self.t_out = 0.0
    self.in_path = False
    self.missed = 0  # cycles in a row without a valid track of this object (OBJ_KEEP_CYCLES)


class StockTargetSelector(TargetSelector):
  """The rule in words (from the reference):
    1. Path: a circle arc from the yaw rate (low-pass YAW_TAU) and the ego speed; off = y - curvature * d^2 / 2.
    2. An object enters the path after T_IN s with |off| < W_IN; it leaves after T_OUT s with |off| > W_OUT + W_D_OUT * d.
    3. A new target must also carry the radar's lane flag (NEW_SIGNAL_4 == 2), be nearer than D_TAKE, and either have track
       quality >= Q_TAKE or be confirmed by the car camera (an object within max(3 m, 15 %) in distance, 1.5 m laterally,
       2.5 m/s in speed).
    4. An object never classed moving (motion 2) is taken only below V_STAND, only while classed stationary (motion 1), with
       quality >= Q_STAND and with the car camera's confirmation.
    5. The target is the nearest object that passes these tests; the current target needs only to stay in the path and
       nearer than D_KEEP.
  Inputs: the valid radar tracks (STATE 3 or 4) in slot order, the car camera's present objects, the ego speed and the
  yaw rate in deg/s (ESP12, left positive)."""

  def __init__(self, params: dict | None = None):
    self.p = dict(STOCK_TARGET_PARAMS)
    if params:
      self.p.update({k: v for k, v in params.items() if k in STOCK_TARGET_PARAMS})
    self.reset()

  def reset(self) -> None:
    self.objs: dict[int, _Obj] = {}  # track id -> _Obj
    self.yaw_f = 0.0  # low-passed yaw rate, rad/s
    self.target: int | None = None  # track id of the current target
    self.t_last: float | None = None

  def _cam_confirms(self, d: float, y: float, v_rel: float, cam: CamFrame) -> bool:
    p = self.p
    d_tol = max(p['CAM_DD'], p['CAM_DDR'] * d)
    for o in cam.objects:
      if abs(o.d_rel - d) < d_tol and abs(o.y_rel - y) < p['CAM_DY'] and abs(o.v_rel - v_rel) < p['CAM_DV']:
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

    alive = set()
    best = None
    for trk in radar.tracks:
      if not trk.valid:
        continue
      i = trk.track_id
      d, y = trk.d_rel, trk.y_rel
      alive.add(i)
      o = self.objs.get(i)
      if o is None:
        o = self.objs[i] = _Obj()
      o.missed = 0
      if trk.motion_state == MOTION_MOVING:
        o.ever_moving = True
      # lane window with hysteresis
      off = abs(y - curv * d * d / 2)
      o.t_in = o.t_in + dt if off < p['W_IN'] else 0.0
      o.t_out = o.t_out + dt if off > p['W_OUT'] + p['W_D_OUT'] * d else 0.0
      if not o.in_path and o.t_in >= p['T_IN'] - 1e-6:
        o.in_path = True
      elif o.in_path and o.t_out >= p['T_OUT'] - 1e-6:
        o.in_path = False
      if not o.in_path:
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
          if trk.track_quality < p['Q_TAKE'] and not self._cam_confirms(d, y, trk.v_rel, cam_objects):
            continue
        else:
          if v_ego > p['V_STAND'] or trk.motion_state != MOTION_STATIONARY or trk.track_quality < p['Q_STAND']:
            continue
          if not self._cam_confirms(d, y, trk.v_rel, cam_objects):
            continue
      if best is None or d < best.d_rel:
        best = trk

    for i in list(self.objs):
      if i not in alive:
        o = self.objs[i]
        o.missed += 1
        if o.missed > OBJ_KEEP_CYCLES:
          del self.objs[i]
    if best is None:
      if self.target not in self.objs or self.target in alive:
        self.target = None  # an absent target that keeps its state stays the current target (no target in this cycle)
      return NO_TARGET
    self.target = best.track_id
    return Target(present=True, source=TargetSource.RADAR, track_id=best.track_id, d_rel=best.d_rel, v_rel=best.v_rel)
