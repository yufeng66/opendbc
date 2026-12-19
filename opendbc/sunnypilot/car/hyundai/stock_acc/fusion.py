"""
Camera fusion of the tuned cruise (controller 3): the target also follows a lead that a camera sees.

The frozen copy takes its target from the front radar's track list alone (StockTargetSelector; the car camera's object list only
confirms a radar track). FusedTargetSelector keeps that selector as it is and adds two more sources of a lead:
  - the comma camera's lead (radard's radarState.leadOne, which reaches the car controller as CarControlSP.leadOne): the model's
    lead in the path, its distance and speed, and whether radard matched a radar track to it;
  - the car camera's in-lane object (0x180/0x181, status 0x2d).
Each source is a sensor; the radar's track list is the third. The fused target is the nearest of: the radar selector's target, the
comma camera's lead, the car camera's object.

Values of the target: the matched radar track's distance and speed when a track sits at the camera lead's place; else the comma
camera's distance and speed (smoothed); a car-camera object with no other source gets its distance and a speed from the slope of its
own distance (the car camera's speed field wraps beyond about -23 m/s closing and is not used).

Rules (parameters in StockAccParams, constants below):
  - Persistence: a camera lead is taken after fuse_take_s of continuous presence (the radar selector's own wait times T_IN / T_OUT do
    not apply to it). It is dropped after FUSE_GAP_S without it. A ghost shorter than fuse_take_s is never taken.
  - Up to the radar selector's reach (D_TAKE, 120 m; D_KEEP, 130 m once taken) one camera is enough. A car-camera object with
    no radar track and no comma lead is taken only up to CAR_CAM_MAX_D (its distance reads 18-27 % short beyond 100 m).
  - Beyond that, up to fuse_far_take_m: only with a radar track at the lead's place and at least fuse_far_sensors sensors in
    agreement (radar + one camera = 2). One sensor alone is never taken there.
  - A matched radar track that stands still (absolute speed below STAND_V, not classed moving by the radar) is taken only if it is
    in the ego lane by the radar's own flag, has the quality of a standing object (Q_STAND) and lies inside the path's enter window;
    a camera lead does not need the car's low-speed limit V_STAND (the comma camera confirms it).
  - A taken lead that follows a radar track stays on it for FUSE_KEEP_S after its cameras let go (a status byte flickers), while the
    track lives and stays in the path; this is the radar selector's own keep rule and needs no camera.
  - A comma lead with modelProb <= FUSE_MIN_PROB (radard's low-speed radar override sends 0) is not a camera lead. A lead whose values
    do not change for FUSE_STALE_S is stale (radard stopped) and is ignored.
Display: the target is what the cluster fields show (cluster_from_selector).
The selector runs once per radar cycle in the after-send step, like the radar selector; the lead is read from the reference that
the car controller step stored.
"""
import math
from dataclasses import dataclass

from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import CamFrame, CamObject, Cruise, Ego, RadarFrame, RadarTrack
from opendbc.sunnypilot.car.hyundai.stock_acc.params import StockAccParams
from opendbc.sunnypilot.car.hyundai.stock_acc.target import (CAM_INLANE, LANE_FLAG_EGO, MOTION_MOVING, NO_TARGET, StockTargetSelector, Target,
                                                             TargetSelector, TargetSource)

FUSE_MIN_PROB = 0.5     # the comma lead's modelProb must be above this (radard sends 0 for its radar-only low-speed override)
FUSE_MAX_Y = 2.0        # m, |lateral offset| of a comma lead from the car's centre line
FUSE_GAP_S = 0.15       # s, a source may vanish for this long without losing its persistence time; its last value is held
FUSE_STALE_S = 0.5      # s, a comma lead whose values stay identical this long is stale
CAR_CAM_MAX_D = 100.0   # m, a car-camera object with no radar track and no comma lead is taken only up to this distance
SMOOTH_TAU = 0.3        # s, low-pass of the distance and speed of a lead taken from a camera alone
SLOPE_WINDOW_S = 0.8    # s, window of the distance slope used as the speed of a car-camera object alone
SLOPE_MIN_S = 0.25      # s, shortest history for that slope: a car-camera object alone is not taken before it has one
FUSE_KEEP_S = 1.5       # s, a taken lead that follows a radar track stays on it this long after its cameras let go (flicker of a status byte)
STAND_V = 3.0           # m/s, the radar track's absolute speed below this: standing (the radar selector's RS_VMOV)
# matching a camera lead to a radar track: distance tolerance max(abs, rel * d), lateral tolerance, speed scale of the score
COMMA_RADAR_DD = (3.0, 0.06)     # the lead is radard's radar track already (radar True)
COMMA_VISION_DD = (4.0, 0.20)    # the model's own distance (error p5-p95 about +-15 % in 50-125 m)
MATCH_DY = 2.0
MATCH_DV = 5.0
CAR_CAM_DD = (3.0, 0.15)
CAR_CAM_FAR_SHORT = 0.30         # beyond 100 m the car camera reads up to this share short
CAR_CAM_DY = 2.0


@dataclass(frozen=True, slots=True)
class CommaLead:
  present: bool = False
  d_rel: float = 0.0
  y_rel: float = 0.0
  v_rel: float = 0.0
  model_prob: float = 0.0
  radar: bool = False


NO_COMMA_LEAD = CommaLead()


def read_comma_lead(ref) -> CommaLead:
  """CarControlSP.leadOne (a LeadData reader) as a CommaLead; anything unreadable or not finite is no lead. Never raises."""
  try:
    d, y, v, prob = float(ref.dRel), float(ref.yRel), float(ref.vRel), float(ref.modelProb)
    if not (math.isfinite(d) and math.isfinite(y) and math.isfinite(v) and math.isfinite(prob)):
      return NO_COMMA_LEAD
    return CommaLead(bool(ref.status), d, y, v, prob, bool(ref.radar))
  except Exception:
    return NO_COMMA_LEAD


class _Cand:
  """one fused candidate of a cycle"""
  __slots__ = ('d', 'v', 'y', 'track_id', 'source', 'sensors', 'has_radar', 'comma', 'car')

  def __init__(self, d, v, y, track_id, source, sensors, has_radar, comma, car):
    self.d, self.v, self.y, self.track_id, self.source = d, v, y, track_id, source
    self.sensors, self.has_radar, self.comma, self.car = sensors, has_radar, comma, car


class _Stream:
  """persistence of one source (the comma lead, the car camera's object) and the smoothing of its camera-only values"""

  def __init__(self):
    self.reset()

  def reset(self):
    self.t = 0.0          # s of continuous presence
    self.gap = 0.0        # s without it
    self.d = None         # distance at the last presence
    self.taken = False
    self.keep_s = 0.0     # s the taken lead has been kept on its radar track alone
    self.last: Target | None = None   # last output, held through a short gap
    self.sm: tuple[float, float] | None = None  # smoothed (d, v) of a camera-only lead
    self.hist: list[tuple[float, float]] = []   # (t, d) of the car camera's object, for its slope

  def present(self, dt: float, d: float, jump: float) -> None:
    if self.d is None or self.gap > FUSE_GAP_S or abs(d - self.d) > jump:
      self.t = 0.0
      self.sm = None
      self.hist = []
      self.taken = False
    self.t += dt
    self.gap = 0.0
    self.d = d

  def absent(self, dt: float) -> None:
    self.gap += dt
    if self.gap > FUSE_GAP_S:
      self.t = 0.0
      self.d = None
      self.taken = False
      self.sm = None
      self.hist = []
      self.keep_s = 0.0
      self.last = None


class FusedTargetSelector(TargetSelector):
  def __init__(self, params: StockAccParams, base: TargetSelector | None = None):
    self.params = params
    self.base = base if base is not None else StockTargetSelector()
    self.p = getattr(self.base, 'p', None) or StockTargetSelector().p
    self.comma_lead: CommaLead = NO_COMMA_LEAD  # set by the mode before each call
    self.reset()

  def reset(self) -> None:
    self.base.reset()
    self.t_last: float | None = None
    self.comma = _Stream()
    self.car = _Stream()
    self._lead_vals: tuple | None = None
    self._lead_changed_t = 0.0
    self.info: dict = {}  # of the latest call, for tests and the replay tools: sources seen, the pick

  # ---- helpers ----
  def _lead(self, t: float) -> CommaLead:
    lead = self.comma_lead
    if not lead.present or lead.model_prob <= FUSE_MIN_PROB:
      return NO_COMMA_LEAD
    vals = (lead.d_rel, lead.y_rel, lead.v_rel, lead.model_prob)
    if vals != self._lead_vals:
      self._lead_vals = vals
      self._lead_changed_t = t
    elif t - self._lead_changed_t > FUSE_STALE_S:
      return NO_COMMA_LEAD
    if not (1.0 < lead.d_rel < 300.0) or abs(lead.y_rel) > FUSE_MAX_Y:
      return NO_COMMA_LEAD
    return lead

  def _path_off(self, trk: RadarTrack, curv: float) -> float:
    dc = min(trk.d_rel, self.p['D_ARC'])
    return abs(trk.y_rel - curv * dc * dc / 2)

  def _track_ok(self, trk: RadarTrack, ego: Ego, curv: float) -> bool:
    """a standing radar track (absolute speed below STAND_V and not classed moving by the radar) may be a lead only if it looks
    like a stopped car in the lane"""
    if trk.motion_state == MOTION_MOVING or abs(ego.v_ego + trk.v_rel) >= STAND_V:
      return True
    p = self.p
    return trk.lane_flag == LANE_FLAG_EGO and trk.track_quality >= p['Q_STAND'] and self._path_off(trk, curv) < p['W_IN']

  def _match(self, d, y, v, dd_rule, tracks, ego, curv, use_speed: bool):
    """the valid radar track at the place (d, y [, speed v_rel]) with the best score, or None"""
    dd = max(dd_rule[0], dd_rule[1] * d)
    best, best_s = None, None
    for trk in tracks:
      e_d = abs(trk.d_rel - d)
      e_y = abs(trk.y_rel - y)
      if e_d >= dd or e_y >= MATCH_DY or not self._track_ok(trk, ego, curv):
        continue
      s = e_d / dd + e_y / MATCH_DY + (0.5 * min(abs(trk.v_rel - v), 20.0) / MATCH_DV if use_speed else 0.0)
      if best_s is None or s < best_s:
        best, best_s = trk, s
    return best

  def _car_objects(self, cam: CamFrame):
    return [o for o in cam.objects if o.status == CAM_INLANE]

  @staticmethod
  def _car_agrees(o: CamObject, d: float, y: float) -> bool:
    """the car camera's object o is at the place (d, y) (its distance reads short beyond 100 m)"""
    if abs(o.y_rel - y) >= CAR_CAM_DY:
      return False
    if d <= 100.0:
      return abs(o.d_rel - d) < max(CAR_CAM_DD[0], CAR_CAM_DD[1] * d)
    return d * (1.0 - CAR_CAM_FAR_SHORT) - CAR_CAM_DD[0] < o.d_rel < d + CAR_CAM_DD[0]

  # ---- the candidates of a cycle ----
  def _comma_candidate(self, lead: CommaLead, tracks, cams, ego, curv, dt) -> _Cand | None:
    if not lead.present:
      return None
    dd_rule = COMMA_RADAR_DD if lead.radar else COMMA_VISION_DD
    trk = self._match(lead.d_rel, lead.y_rel, lead.v_rel, dd_rule, tracks, ego, curv, use_speed=True)
    if trk is not None:
      d, v, y, tid, src = trk.d_rel, trk.v_rel, trk.y_rel, trk.track_id, TargetSource.RADAR
    else:
      d, v, y, tid, src = lead.d_rel, lead.v_rel, lead.y_rel, -1, TargetSource.CAMERA
    car = self.params.fuse_car_camera and any(self._car_agrees(o, d, y) for o in cams)
    return _Cand(d, v, y, tid, src, 1 + (trk is not None) + bool(car), trk is not None, True, bool(car))

  def _car_candidate(self, cams, tracks, lead_cand: _Cand | None, ego, curv, dt) -> _Cand | None:
    best = None
    for o in sorted(cams, key=lambda o: o.d_rel):
      if lead_cand is not None and self._car_agrees(o, lead_cand.d, lead_cand.y):
        continue  # the object of the comma lead: one candidate, with both sensors counted
      # the radar track at its place (the car camera's speed is not used: it wraps)
      trk = None
      for tk in tracks:
        if abs(tk.y_rel - o.y_rel) >= CAR_CAM_DY or not self._track_ok(tk, ego, curv):
          continue
        if not self._car_agrees(o, tk.d_rel, tk.y_rel):
          continue
        if trk is None or abs(tk.d_rel - o.d_rel) < abs(trk.d_rel - o.d_rel):
          trk = tk
      if trk is not None:
        best = _Cand(trk.d_rel, trk.v_rel, trk.y_rel, trk.track_id, TargetSource.RADAR, 2, True, False, True)
      elif o.d_rel <= CAR_CAM_MAX_D:
        best = _Cand(o.d_rel, 0.0, o.y_rel, -1, TargetSource.CAMERA, 1, False, False, True)
      else:
        continue
      break
    return best

  def _admit(self, c: _Cand, stream: _Stream) -> bool:
    """the range and sensor rules of a candidate"""
    p, near = self.params, self.p
    cap = near['D_KEEP'] if stream.taken else near['D_TAKE']
    if c.d <= cap:
      return True
    return c.has_radar and c.d <= p.fuse_far_take_m and c.sensors >= p.fuse_far_sensors

  def _keep_candidate(self, stream: _Stream, tracks, ego: Ego, curv: float) -> _Cand | None:
    """a taken lead that followed a radar track stays on that track for FUSE_KEEP_S after its cameras let go, while the track lives
    and stays in the path (the radar selector's own keep rule), up to fuse_far_take_m"""
    last = stream.last
    if last is None or last.track_id == -1 or stream.keep_s >= FUSE_KEEP_S:
      return None
    p = self.p
    for trk in tracks:
      if trk.track_id == last.track_id:
        if trk.d_rel > self.params.fuse_far_take_m or not self._track_ok(trk, ego, curv):
          return None
        if self._path_off(trk, curv) > p['W_OUT'] + p['W_D_OUT'] * trk.d_rel:
          return None
        return _Cand(trk.d_rel, trk.v_rel, trk.y_rel, trk.track_id, TargetSource.RADAR, 1, True, False, False)
    return None

  def _stream_step(self, stream: _Stream, cand: _Cand | None, dt: float, ego: Ego, car_slope: bool, tracks, curv: float) -> Target | None:
    """persistence, smoothing and the held value of one stream; returns its Target when it is taken"""
    p = self.params
    kept = False
    if cand is not None and not self._admit(cand, stream):
      cand = None
    if cand is None and stream.taken:
      cand = self._keep_candidate(stream, tracks, ego, curv)
      kept = cand is not None
    if kept:
      stream.keep_s += dt
    elif cand is not None:
      stream.keep_s = 0.0  # a camera confirmation again: the keep time starts over
    if cand is None:
      stream.absent(dt)
      if stream.taken and stream.last is not None and stream.gap <= FUSE_GAP_S:
        lt = stream.last  # held through a short gap, moved by its own speed
        return Target(True, lt.source, lt.track_id, lt.d_rel + lt.v_rel * dt, lt.v_rel)
      return None
    stream.present(dt, cand.d, max(6.0, 0.25 * cand.d))
    d, v = cand.d, cand.v
    if cand.source == TargetSource.CAMERA:
      if car_slope:  # the car camera's object alone: its speed is the slope of its own distance
        t_now = (stream.hist[-1][0] if stream.hist else 0.0) + dt
        stream.hist.append((t_now, d))
        while stream.hist and t_now - stream.hist[0][0] > SLOPE_WINDOW_S:
          stream.hist.pop(0)
        if len(stream.hist) < 3 or stream.hist[-1][0] - stream.hist[0][0] < SLOPE_MIN_S - 1e-6:
          return None  # no speed yet
        n = len(stream.hist)
        mt = sum(h[0] for h in stream.hist) / n
        md = sum(h[1] for h in stream.hist) / n
        den = sum((h[0] - mt) ** 2 for h in stream.hist)
        v = sum((h[0] - mt) * (h[1] - md) for h in stream.hist) / den if den > 0 else 0.0
        if abs(ego.v_ego + v) < STAND_V and ego.v_ego > self.p['V_STAND']:
          stream.taken = False
          stream.last = None
          return None  # no standing object from the car camera above the radar selector's own speed limit
      a = dt / (SMOOTH_TAU + dt)
      sd, sv = stream.sm if stream.sm is not None else (d, v)
      sd = sd + sv * dt  # the held distance moves with the relative speed: no lag in a steady approach
      sd, sv = sd + a * (d - sd), sv + a * (v - sv)
      stream.sm = (sd, sv)
      d, v = sd, sv
    else:
      stream.sm = None
    if stream.t < p.fuse_take_s - 1e-6:
      stream.last = None
      return None
    stream.taken = True
    tgt = Target(True, cand.source, cand.track_id, d, v)
    stream.last = tgt
    return tgt

  # ---- the selector ----
  def update(self, t: float, radar: RadarFrame, cam_objects: CamFrame, ego: Ego, cruise: Cruise) -> Target:
    base = self.base.update(t, radar, cam_objects, ego, cruise)  # the radar selector, unchanged
    dt = 0.05 if self.t_last is None else min(max(t - self.t_last, 0.0), 0.5)
    self.t_last = t
    tracks = [trk for trk in radar.tracks if trk.valid]
    curv = getattr(self.base, 'yaw_f', 0.0) / max(ego.v_ego, 1.0)
    lead = self._lead(t)
    cams = self._car_objects(cam_objects) if self.params.fuse_car_camera else []

    lead_cand = self._comma_candidate(lead, tracks, cams, ego, curv, dt)
    comma_t = self._stream_step(self.comma, lead_cand, dt, ego, False, tracks, curv)
    car_cand = self._car_candidate(cams, tracks, lead_cand, ego, curv, dt) if cams else None
    car_t = self._stream_step(self.car, car_cand, dt, ego, True, tracks, curv)

    pick = base
    pick_name = 'radar' if base.present else 'none'
    for name, tgt in (('comma', comma_t), ('car', car_t)):
      if tgt is None or not tgt.present:
        continue
      if not pick.present:
        pick, pick_name = tgt, name
      elif tgt.track_id != -1 and tgt.track_id == pick.track_id:
        continue  # the same radar track: keep the first
      elif abs(tgt.d_rel - pick.d_rel) < max(3.0, 0.1 * pick.d_rel) and pick_name == 'radar':
        continue  # the same object as the radar selector's target
      elif tgt.d_rel < pick.d_rel:
        pick, pick_name = tgt, name
    self.info = dict(pick=pick_name, comma=lead.present, comma_cand=lead_cand is not None, car_cand=car_cand is not None,
                     comma_taken=comma_t is not None, car_taken=car_t is not None, base=base.present)
    if not pick.present:
      return NO_TARGET
    return pick
