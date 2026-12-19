"""
Camera fusion of the tuned cruise (controller 3): the target also follows a lead that a camera sees.

The frozen copy takes its target from the front radar's track list alone (StockTargetSelector; the car camera's object list only
confirms a radar track). FusedTargetSelector keeps that selector as it is and adds two more sources of a lead:
  - the comma camera's lead (radard's radarState.leadOne, which reaches the car controller as CarControlSP.leadOne): the model's
    lead in the path, its distance and speed, and whether radard matched a radar track to it;
  - the car camera's in-lane object (0x180/0x181, status 0x2d; below LOW_STATUS_MAX_V also 0x28, the in-lane status at low speed).
Each source is a sensor; the radar's track list is the third. The fused target is the nearest of: the radar selector's target, the
comma camera's lead, the car camera's object.

THE RULE (12-19, at the user's word): a lead is followed only when TWO OF THE THREE SENSORS agree on it (MIN_SENSORS). One camera alone
is never followed, at any speed. The one exception is the copy's floor: a moving radar track in the path is followed on the radar
alone, exactly as the radar selector does (it is never dropped). The pairs: radar + comma camera (a radar track at the comma lead's
place), radar + car camera (a radar track at the car camera's object), comma camera + car camera (the same object by position, and by
speed where the car camera's speed is usable). A standing radar track needs a camera (below). Any take beyond 120 m needs radar + a camera.

Values of the target: when the radar is one of the agreeing sensors, its distance and speed (the radar measures). Two cameras without a
radar track: the nearer of the two distances (conservative; the car camera reads 15-30 % short beyond 70 m), and the comma camera's speed
unless the car camera's speed (its speed field below CAR_FIELD_MAX_V, above it the slope of its own distance) closes faster by more
than CAMS_V_PICK (then the one that closes faster).
Third review (12-19): an oncoming radar track (absolute speed below ONCOMING_V) is never matched, also not as the held track; the held
track must not jump in speed from one cycle to the next (HOLD_DV). The car stream's radar track must sit within the measured lateral
difference of the car camera's object (CAR_STREAM_DY). The two-camera reach (120 m) is tested with the farther of the two readings. When the
veto drops the radar selector's standing target, a second unchanged radar selector (the floor) on the frame without the unconfirmed
never-moving standing tracks gives the target, so a moving radar lead behind the dropped track is not lost (only with the veto on, from
VETO_MIN_V). A stopped car that radard matched (radar = True, standing speed) is not clutter in front of a moving track. A cycle counts at
most MAX_COUNT_DT toward a stream's persistence (a stall); a lead beyond 120 m is kept at most KEEP_FAR_S; a car-camera object that is not the
nearest one needs a usable speed check above CAR_FIELD_MAX_V.
Fourth review (12-19): the floor (the second radar selector) runs at every speed, so it is warm when the veto turns on, and it never
hands back the track the veto just dropped (no leak through a single confirming frame). The veto has a hysteresis around VETO_MIN_V (on
above 3.3, off below 2.7 m/s). The car stream's lateral tolerance grows for a radar track far off the centre line (a bend). radard's
vouching for a standing track needs it at the track's own lateral place (VOUCH_DY). The keep path has the oncoming gate and the speed
continuity of the held track. A camera-valued lead is the same object as a radar target only within SAME_OBJ_DV of speed.
A standing radar track that a stream took (radar + a camera agree: two of three sensors) is no longer skipped as clutter in front of a moving
lead (CLUTTER_SKIP_CONFIRMED = False; measured on 8.65 h: no change in the phantom requests; True restores the skip and the radard vouch).
A nearer radar-selector target is never traded for a farther, different object.
Fifth review (12-19): `_match` takes a standing track only at the camera lead's own lateral place (VOUCH_DY), in every configuration. The
car stream's grown lateral tolerance applies only where the path arc explains the offset (BEND_PATH_MARGIN). From STAND_FAST_V (20 m/s) a
STANDING candidate needs STAND_TAKE_S (0.6 s) of consecutive sightings (a flicker of a vision lead on a standing radar return, an overpass,
does not build up the wait). The car stream's take of a standing radar return together with a car-camera object within 0.8 m (rule 3:
radar + car camera, two of three) is kept as it is. The veto logs an observation line when it drops a near standing radar-only track.
KNOWN LIMIT (accepted, 12-19): when the radar and the comma camera both claim a standing object (a standing clutter track in the lane and a
comma lead matched to it), two of the three sensors agree and it is followed, whatever the car camera shows. No third condition.
  (Decided 12-19 after the third review: the reviewers' radar_clutter scenes, radard matched to a standing clutter track with a moving track
  beyond it, are followed too. The real F1 event, a vision-only flicker, is not.)
The radard override (a lead with radar = True and modelProb 0 below 4 m/s) names a radar point: it is no camera sighting.
Seventh review (12-19): a stopped car is never refused for good. `_match` tries the standing tracks at the lead's place best fit first: a track
outside the ego lane ends the search (a parked car at the lane edge is the object, not the clutter in the lane), an in-lane track of low
quality or beyond the lateral gate is passed over (a second track on the same car). The gate is VOUCH_DY (1.0 m, inclusive) for a lead with
radar = True and PLACE_DY (1.5 m up to 50 m, 2.0 m from 100 m) for a vision-only lead, whose own lateral error is larger. The wait of a standing
candidate at speed (STAND_TAKE_S, 0.6 s) bridges one missing cycle after STAND_MISS_GAP cycles with the candidate (a miss every 7 cycles or oftener
still resets it), keeps down to STAND_FAST_V - STAND_FAST_HYST (no cliff at 20 m/s) and is STAND_TAKE3_S (0.3 s) where radar, comma camera and car
camera all show the object. BEND_PATH_MARGIN is 2.0 m (the yaw rate lags a bend entry). bend_lead (StockAccParams): a lead on a MOVING radar
track that radard matched (radar = True, modelProb 0.7 or more) may stand off the straight path by 1 m + d^2 / (2 * 150 m): the straight window
and FUSE_MAX_Y do not apply to that pair, and only to the lead's OWN track (within 0.5 m laterally, max(1.5 m, 3 % of d) in distance and 1.5 m/s
in speed of the lead). bend_lead is OFF in TUNED (eighth review: it has no bend direction, so on a straight road it takes a radar lead in another lane;
it brings nothing at 000001e7 t 1882 once item 6 acts); it stays in TUNABLE for a live trial. `pending` tells the controller that a candidate is
being built up (item 6's gate); the selector is not called while the radar is stale, so it keeps its last value then.

Rules (parameters in StockAccParams, constants below):
  - Persistence: a lead is taken after fuse_take_s of continuous presence (the radar selector's own wait times T_IN / T_OUT do
    not apply to it). It is dropped after FUSE_GAP_S without it. A ghost shorter than fuse_take_s is never taken.
  - Up to the radar selector's reach (D_TAKE, 120 m; D_KEEP, 130 m once taken) two sensors are enough.
  - Beyond that, up to fuse_far_take_m: only with a radar track at the lead's place and at least fuse_far_sensors sensors in
    agreement (radar + one camera = 2). Two cameras without a radar track are never taken there.
  - A radar track that stands still (absolute speed below STAND_V, not classed moving by the radar) is a candidate only if it is
    in the ego lane by the radar's own flag, has the quality of a standing object (Q_STAND) and lies inside the path's enter window;
    a camera lead does not need the car's low-speed limit V_STAND (15 m/s; the comma camera confirms it). A camera lead is matched to
    a standing track only if the camera's own absolute speed also looks standing (STAND_CAM_V, STAND_CAM_VD); the car camera's
    object is matched to a standing track only if the slope of its own distance also shows it as slow or standing. A standing candidate
    that is nearer than a moving lead is clutter and not taken (a standing track in the lane in front of a moving car).
  - The radar measures: when a radar track is at the lead's place, its distance and speed are the target's; the camera's values are
    the exception, for a lead without a radar track. A moving radar track in the path is followed on the radar alone. A standing
    radar track (never seen moving; the radar measures standing objects badly) is followed above VETO_MIN_V (3 m/s) only while a camera confirms an object
    in the way at its place (position, a camera speed of slow or standing, in the lane): at any ego speed. With fuse_stand_confirm
    this holds also for the radar selector's own takes of a standing track (at most 15 m/s, V_STAND): without a camera
    confirmation in the last CONFIRM_HOLD_S the selector's target is dropped.
  - Each source (comma lead, car camera object) has its own persistence. A stream restarts its wait when its candidate changes to
    another object (another radar track or the camera's own values, with a speed that differs by more than SAME_DV, or a distance
    that jumps): a taken stream does not hop to another object without a new wait.
  - A source that matched a radar track keeps that track while it lives and fits a wider window (HOLD_WIDEN), so the values do not
    flip between the track's and the camera's.
  - A taken lead that follows a radar track stays on it for fuse_keep_s (a standing track: CONFIRM_HOLD_S) after its cameras let go
    (a status byte flickers), while the track lives and stays in the path; this is the radar selector's own keep rule.
  - A comma lead with modelProb <= FUSE_MIN_PROB (radard's low-speed radar override sends 0) is not a camera lead. A lead whose values
    do not change for FUSE_STALE_S is stale (radard stopped) and is ignored. A lead with |v_rel| of 80 m/s or more, or a car-camera
    object nearer than 1 m, is a read error. A comma lead is taken only within FUSE_MAX_Y of the car's centre line: on a bend a lead
    beyond about 60 m can stand 3-5 m off that line and is missed (the radar selector's path arc handles bends up to D_ARC).
Display: the target is what the cluster fields show (cluster_from_selector).
The selector runs once per radar cycle in the after-send step, like the radar selector; the lead is read from the reference that
the car controller step stored. An exception in the fused part (after the radar selector ran) is logged once, and the selector then
returns the radar selector's target for the rest of the drive: the proven radar selector is not faulted by it. Every take of a fused
target is logged (at most once a second): source, distance, speed, matched radar track.
"""
import math
from dataclasses import dataclass, replace

from opendbc.car.carlog import carlog
from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import CamFrame, CamObject, Cruise, Ego, RadarFrame, RadarTrack
from opendbc.sunnypilot.car.hyundai.stock_acc.params import StockAccParams
from opendbc.sunnypilot.car.hyundai.stock_acc.target import (CAM_INLANE, LANE_FLAG_EGO, MOTION_MOVING, NO_TARGET, StockTargetSelector, Target,
                                                             TargetSelector, TargetSource)

FUSE_MIN_PROB = 0.5     # the comma lead's modelProb must be above this (radard sends 0 for its radar-only low-speed override)
FUSE_MAX_Y = 2.0        # m, |lateral offset| of a comma lead from the car's centre line (a bend beyond about 60 m is missed, see above)
FUSE_MAX_VREL = 80.0    # m/s, |v_rel| of a comma lead at or above this is a read error
FUSE_GAP_S = 0.15       # s, a source may vanish for this long without losing its persistence time; its last value is held
FUSE_STALE_S = 0.5      # s, a comma lead whose values stay identical this long is stale
CAR_CAM_MIN_D = 1.0     # m, a car-camera object nearer than this is a read error
SMOOTH_TAU = 0.3        # s, low-pass of the distance and speed of a lead taken from the two cameras (no radar track)
SLOPE_WINDOW_S = 0.8    # s, window of the distance slope of the car camera's nearest object (its speed above CAR_FIELD_MAX_V)
SLOPE_MIN_S = 0.25      # s, shortest history for that slope
STAND_V = 3.0           # m/s, the radar track's absolute speed below this: standing (the radar selector's RS_VMOV)
STAND_CAM_V = (4.0, 0.08)  # the comma camera's absolute speed below a + b * d looks standing: only then may its lead match a standing track
CAR_FIELD_MAX_V = 20.0  # m/s, below this ego speed the car camera's speed field is used to see an object as standing (it wraps beyond -23 m/s)
CONFIRM_HOLD_S = 0.5    # s, a camera confirmation of a standing radar track holds this long
ONCOMING_V = -2.0       # m/s, a radar track whose absolute speed is below this is oncoming: no lead
HOLD_DV = 2.5           # m/s, the held radar track must not jump in speed from one cycle to the next by more than this
MAX_COUNT_DT = 0.1      # s, one cycle counts at most this long toward a stream's persistence (a stall of the car process is no evidence)
KEEP_FAR_S = 1.0        # s, a lead beyond the radar selector's reach (D_TAKE) is kept at most this long after its cameras let go
VETO_MIN_V = 3.0        # m/s, below this ego speed the stand-confirm veto is off (a false target at standstill only keeps the car still)
VETO_HYST = 0.3         # m/s, the veto turns on above VETO_MIN_V + this and off below VETO_MIN_V - this (no flapping at the border)
SAME_OBJ_DV = 5.0       # m/s, a camera-valued lead is the same object as a radar target only within this speed difference
CLUTTER_SKIP_CONFIRMED = False  # True: a standing radar track nearer than a moving lead is skipped as clutter even when a camera confirmed it
STAND_FAST_V = 20.0     # m/s, from this ego speed a standing candidate needs STAND_TAKE_S of consecutive sightings (a flicker of a vision lead on
#                         a standing radar return is no obstacle: overpass, sign gantry)
STAND_TAKE_S = 0.6
STAND_TAKE3_S = 0.3     # s, the wait of a standing candidate that all three sensors show (radar, comma camera, car camera): no extra wait
STAND_FAST_HYST = 1.5   # m/s, once a standing candidate waits STAND_TAKE_S, it keeps that wait down to STAND_FAST_V - this (no cliff at the border)
STAND_MISS_GAP = 8      # cycles: the wait of a standing candidate bridges a missing cycle only after this many cycles with it (a miss every 7: reset)
BEND_PATH_MARGIN = 2.0  # m, the car stream's lateral tolerance grows only for a track within W_OUT + W_D_OUT * d + this of the path
VOUCH_DY = 1.0          # m, radard's matched lead (radar = True) takes a standing radar track only within this lateral distance (inclusive)
PLACE_DY = (1.5, 2.0, 50.0, 100.0)  # m: the same for a vision-only lead (its y is the model's own, off the radar's by 1 m or more in 10-45 % of
#                         the cycles at 40-130 m): (dy at d <= d0, dy at d >= d1, d0, d1), linear between. Set from the measured |dy| of in-lane standing pairs
#                         (review10 ydiff3: p90 1.06-1.8 m at 20-60 m, 2.3 m at 60-80 m) and capped below the 1.8 m of a parked car at the lane edge
#                         (s_edge), which a bound of 1.5 m at 50 m and 2.0 m at 100 m still rejects up to 64 m
BEND_LEAD_PROB = 0.7    # a lead on a moving radar track (radar = True) at this model probability or more may stand off the straight path (bend_lead)
BEND_LEAD_R = 150.0     # m, ... by up to BEND_LEAD_Y0 + d^2 / (2 R): the offset a bend of this radius or wider makes at its distance
BEND_LEAD_Y0 = 1.0      # m
CONFIRM_MIN_S = 0.1     # s, a camera must confirm a standing radar track this long before it counts
STAND_HARD_V = (3.0, 0.06)  # a camera's speed must be within max(a, b * d) of a standing radar track's speed to confirm it
LOW_STATUS = 0x28       # the car camera's in-lane status at low ego speed (below about 7 m/s it never shows 0x2d): a confirmation only
LOW_STATUS_MAX_V = 10.0  # m/s, ego speed below which LOW_STATUS objects count as confirmations
JUMP_STEP = (2.5, 0.06)  # m, m per m: a car-camera reading that steps by more than max(a, b * d) in one cycle is another object
FLIP_TOL = 0.40         # share of the larger reading: the comma lead's distance may differ this much across a radar / vision flip
HOLD_TOL = 0.35         # share of the distance: the last matched radar track stays matched within this (vision distance error)
MIN_SENSORS = 2         # a lead is followed only when at least this many of the three sensors (radar, comma camera, car camera) agree on it
CAMS_DV = (4.0, 0.08)   # two cameras are the same object when their speeds are within max(a, b * d) (plus the car camera's slope bias)
CAMS_V_PICK = 3.0       # m/s, the car camera closing faster than the comma camera by more than this: its speed is the one used
SAME_DV = 6.0           # m/s, a candidate of another object (track or the camera's own values) is the same object within this speed
HOLD_WIDEN = 1.6        # a source keeps its last radar track within this multiple of the match window
OBS_VETO_D = 40.0       # m, the observation log of the veto: a standing track nearer than this ...
OBS_VETO_Q = 80         # ... with at least this quality
LOG_EVERY_S = 1.0       # s, at most one log line of a fused take per this time
# matching a camera lead to a radar track: distance tolerance max(abs, rel * d), lateral tolerance, speed scale of the score
COMMA_RADAR_DD = (3.0, 0.06)     # the lead is radard's radar track already (radar True)
COMMA_VISION_DD = (4.0, 0.20)    # the model's own distance (error p5-p95 about +-15 % in 50-125 m)
MATCH_DY = 2.0
MATCH_DV = 5.0
SAME_FRAC_RADAR = 0.35           # a camera-valued lead this share nearer than a moving radar target is the same object
SAME_FRAC = 0.20                 # ... than another target
SAME_FRAC_NEAR = 0.15            # ... and for targets nearer than SAME_NEAR_D
SAME_NEAR_D = 40.0
CAR_CAM_DD = (3.0, 0.15)
CAR_CAM_FAR_SHORT = 0.30         # beyond 100 m the car camera reads up to this share short (the window widens from 70 m to 100 m)
CAR_CAM_DY = 2.0
# the car stream's radar track must be within min(CAR_CAM_DY, max(c, a + b * d)) m sideways of the car camera's object (a, b, c below): about the
# p99 of that difference for surely-the-same pairs (111k pairs of real logs: p99 0.64 m below 30 m, 0.75 m at 30-60 m, 1.6 m at 60-100 m, 1.8 m beyond)
CAR_STREAM_DY = (0.5, 0.015, 0.8)
CAR_STREAM_DY_Y = 0.3  # m per m: the tolerance grows by this for each metre the radar track is off the centre line beyond 1.5 m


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
  """one fused candidate of a cycle. raw: the camera's own distance reading (None for a kept radar track); v None: not known yet
  (the car camera's object alone, its speed comes from the slope)"""
  __slots__ = ('d', 'v', 'y', 'track_id', 'source', 'sensors', 'has_radar', 'raw', 'kind')

  def __init__(self, d, v, y, track_id, source, sensors, has_radar, raw, kind=None):
    self.d, self.v, self.y, self.track_id, self.source = d, v, y, track_id, source
    self.sensors, self.has_radar, self.raw, self.kind = sensors, has_radar, raw, kind  # kind: the comma lead's radar flag


class _Stream:
  """persistence of one source (the comma lead, the car camera's object) and the smoothing of its camera-only values"""

  def __init__(self):
    self.reset()

  def reset(self):
    self.t = 0.0          # s of continuous presence
    self.gap = 0.0        # s without it
    self.ident = None     # (raw reading, d, v, track id, kind) of the last candidate: is the next one the same object?
    self.taken = False
    self.keep_s = 0.0     # s the taken lead has been kept on its radar track alone
    self.last: Target | None = None   # last output, held through a short gap
    self.sm: tuple[float, float] | None = None  # smoothed (d, v) of a camera-only lead
    self.trk_id: int | None = None   # the radar track the source matched in the last cycle
    self.trk_v: float | None = None  # its speed in that cycle (the held track must not jump)
    self.standing = False  # the candidate being built up stands (at speed: a longer wait, and one missing cycle at most per STAND_MISS_GAP cycles)
    self.since_miss = 0   # cycles with the candidate since the last missing cycle (a bridge needs STAND_MISS_GAP of them)

  def absent(self, dt: float) -> None:
    self.gap += dt
    if self.gap > FUSE_GAP_S:
      self.reset()


class FusedTargetSelector(TargetSelector):
  def __init__(self, params: StockAccParams, base: TargetSelector | None = None):
    self.params = params
    self.base = base if base is not None else StockTargetSelector()
    # the floor of the veto: a second, unchanged radar selector on the radar frame without the standing tracks the veto drops
    self.floor_sel = StockTargetSelector() if isinstance(self.base, StockTargetSelector) else None
    self.floor_on = False
    self.veto_on = False
    self.p = getattr(self.base, 'p', None) or StockTargetSelector().p
    self.comma_lead: CommaLead = NO_COMMA_LEAD  # set by the mode before each call
    self.failed = False  # an exception in the fused part: the radar selector's target alone for the rest of the drive
    self.reset()

  def reset(self) -> None:
    self.base.reset()
    self.t_last: float | None = None
    self.comma = _Stream()
    self.car = _Stream()
    self.pending = False  # a camera lead is being built up (seen, not taken yet): the controller's gate on the planner's braking reads it
    self._lead_vals: tuple | None = None
    self._lead_changed_t = 0.0
    self._log_t = -1e9
    self._veto_log_t = -1e9
    self._veto_ep: int | None = None  # the track of the veto episode that was logged
    self._log_key: tuple | None = None
    self.base_stands = False
    if self.floor_sel is not None:
      self.floor_sel.reset()
    self.floor_on = False
    self.veto_on = False
    self.hist: list[tuple[float, float]] = []   # (cycle time, reading) of the car camera's nearest in-lane object, for its slope
    self._conf: list | None = None  # [track id, first, last] time of the camera confirmation of the radar selector's standing target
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
    if not (1.0 < lead.d_rel < 300.0) or abs(lead.v_rel) >= FUSE_MAX_VREL:
      return NO_COMMA_LEAD
    if abs(lead.y_rel) > FUSE_MAX_Y and not self._bend_lead(lead, lead.d_rel, lead.y_rel):
      return NO_COMMA_LEAD
    return lead

  def _bend_lead(self, lead: CommaLead, d: float, y: float) -> bool:
    """bend_lead: radard's lead (radar = True, a sure one) may stand off the straight path by the offset of a bend of radius BEND_LEAD_R or wider"""
    return (self.params.bend_lead and lead.radar and lead.model_prob >= BEND_LEAD_PROB
            and abs(y) <= BEND_LEAD_Y0 + d * d / (2.0 * BEND_LEAD_R))

  @staticmethod
  def _place_dy(lead: CommaLead) -> float:
    """how far a standing radar track may lie off the camera lead's own lateral place"""
    if lead.radar:
      return VOUCH_DY
    f = min(max((lead.d_rel - PLACE_DY[2]) / (PLACE_DY[3] - PLACE_DY[2]), 0.0), 1.0)
    return PLACE_DY[0] + (PLACE_DY[1] - PLACE_DY[0]) * f

  def _path_off(self, trk: RadarTrack, curv: float) -> float:
    dc = min(trk.d_rel, self.p['D_ARC'])
    return abs(trk.y_rel - curv * dc * dc / 2)

  @staticmethod
  def _stands(trk: RadarTrack, ego: Ego) -> bool:
    """the radar track stands still: not classed moving by the radar and an absolute speed below STAND_V"""
    return trk.motion_state != MOTION_MOVING and abs(ego.v_ego + trk.v_rel) < STAND_V

  def _track_ok(self, trk: RadarTrack, ego: Ego, curv: float) -> bool:
    """a standing radar track may be a lead only if it looks like a stopped car in the lane"""
    if not self._stands(trk, ego):
      return True
    p = self.p
    return trk.lane_flag == LANE_FLAG_EGO and trk.track_quality >= p['Q_STAND'] and self._path_off(trk, curv) < p['W_IN']

  def _match(self, lead: CommaLead, dd_rule, tracks, ego, curv, hold: int | None, hold_v: float | None = None):
    """the radar track at the comma lead's place (distance, lateral offset, speed) with the best score, or None. A standing track
    only if the camera's own absolute speed looks standing; a moving track only inside the path's leave window (bend_lead: or, for a sure
    radar lead, where a bend of radius BEND_LEAD_R or wider puts it). The track `hold` (the last match) fits a window HOLD_WIDEN times
    wider and wins when it fits. A standing track: the best fitting ones are tried first (distance, lateral place, speed). A track outside
    the ego lane that fits best ends the search (the lead is that car at the lane edge, not the clutter in the lane); an in-lane one of too
    low a quality, or off the lead's own lateral place by more than _place_dy, is passed over."""
    d, y, v = lead.d_rel, lead.y_rel, lead.v_rel
    dd = max(dd_rule[0], dd_rule[1] * d)
    p = self.p
    cam_stands = abs(ego.v_ego + v) < STAND_CAM_V[0] + STAND_CAM_V[1] * d
    gate = self._place_dy(lead)
    best, best_s = None, None
    stands = []  # the standing tracks at the lead's place: (score, track, window factor)
    for trk in tracks:
      held = trk.track_id == hold and (hold_v is None or abs(trk.v_rel - hold_v) < HOLD_DV)  # the held track must not jump in speed
      w = HOLD_WIDEN if held else 1.0
      e_d = abs(trk.d_rel - d)
      e_y = abs(trk.y_rel - y)
      lim = max(dd * w, HOLD_TOL * max(d, trk.d_rel)) if held else dd
      if e_d >= lim or e_y >= MATCH_DY * w:
        continue
      if ego.v_ego + trk.v_rel < ONCOMING_V:
        continue  # an oncoming track is no lead (another object), also the held one, every cycle
      s = e_d / dd + e_y / MATCH_DY + 0.5 * min(abs(trk.v_rel - v), 20.0) / MATCH_DV - (100.0 if w > 1.0 else 0.0)
      if self._stands(trk, ego):
        if not cam_stands or abs(trk.v_rel - v) >= max(STAND_HARD_V[0], STAND_HARD_V[1] * d):
          continue  # a standing track only for a camera lead that stands too, at the track's own speed
        stands.append((s, trk, w))
        continue
      if self._path_off(trk, curv) >= p['W_OUT'] + p['W_D_OUT'] * trk.d_rel and not (
          self._bend_lead(lead, trk.d_rel, trk.y_rel) and e_y < 0.5 and e_d < max(1.5, 0.03 * d) and abs(trk.v_rel - v) < 1.5):
        continue  # (bend_lead: only the lead's own track is exempt from the straight window, not a nearer one beside it)
      if best_s is None or s < best_s:
        best, best_s = trk, s
    # the standing tracks, the best fit first. One that lies outside the ego lane (the radar's flag, the path) is the object: the lead is
    # not the clutter in the lane, and no other standing track is tried. One in the lane with too low a quality, or off the lead's own
    # lateral place by more than the gate, is passed over (a second track on the same car)
    for s, trk, w in sorted(stands, key=lambda x: x[0]):
      if trk.lane_flag != LANE_FLAG_EGO or self._path_off(trk, curv) >= p['W_IN']:
        break
      if trk.track_quality >= p['Q_STAND'] and abs(trk.y_rel - y) <= gate * w + 1e-3:
        if best_s is None or s < best_s:
          best = trk
        break
    return best

  @staticmethod
  def _car_objects(cam: CamFrame, ego: Ego):
    """the car camera's in-lane objects: status 0x2d, and below LOW_STATUS_MAX_V also the low-speed in-lane status 0x28 (it never shows
    0x2d below about 7 m/s). One list for every use: a sighting of the car camera is the same everywhere."""
    ok = (CAM_INLANE, LOW_STATUS) if ego.v_ego < LOW_STATUS_MAX_V else (CAM_INLANE,)
    return [o for o in cam.objects if o.status in ok and math.isfinite(o.d_rel) and o.d_rel > CAR_CAM_MIN_D]

  @staticmethod
  def _car_agrees(o: CamObject, d: float, y: float, widen: float = 1.0) -> bool:
    """the car camera's object o is at the place (d, y). Its distance reads short beyond 100 m: the window is symmetric up to 70 m
    and widens to the short side up to 100 m (so no jump at 100 m)"""
    if abs(o.y_rel - y) >= CAR_CAM_DY * widen:
      return False
    f = min(max((d - 70.0) / 30.0, 0.0), 1.0)
    short = CAR_CAM_DD[1] + (CAR_CAM_FAR_SHORT - CAR_CAM_DD[1]) * f
    below = max(CAR_CAM_DD[0], short * d) + CAR_CAM_DD[0] * f
    above = max(CAR_CAM_DD[0], CAR_CAM_DD[1] * d) * (1.0 - f) + CAR_CAM_DD[0] * f
    return d - below * widen < o.d_rel < d + above * widen

  # ---- the candidates of a cycle ----
  def _comma_candidate(self, lead: CommaLead, tracks, cams, ego, curv, t: float) -> _Cand | None:
    """the comma camera's lead: with a radar track at its place, the radar's values (radar + comma camera); else the two cameras'
    values when the car camera shows the same object (position and, where its speed is usable, speed). Alone it is no candidate."""
    if not lead.present:
      return None
    dd_rule = COMMA_RADAR_DD if lead.radar else COMMA_VISION_DD
    trk = self._match(lead, dd_rule, tracks, ego, curv, self.comma.trk_id, self.comma.trk_v)
    if trk is None and abs(lead.y_rel) > FUSE_MAX_Y:
      return None  # off the straight path (bend_lead): only on a moving radar track
    if trk is not None:
      d, v, y, tid, src = trk.d_rel, trk.v_rel, trk.y_rel, trk.track_id, TargetSource.RADAR
      car = any(self._car_agrees(o, d, y) for o in cams)
    else:
      d, v, y, tid, src = lead.d_rel, lead.v_rel, lead.y_rel, -1, TargetSource.CAMERA
      o = self._two_cameras(lead, cams, ego, t)
      car = o is not None
      if o is not None:
        d, v = self._two_camera_values(lead, o, ego, t)
    return _Cand(d, v, y, tid, src, 1 + (trk is not None) + car, trk is not None, lead.d_rel, lead.radar)

  def _car_speed(self, o: CamObject, ego: Ego, t: float) -> tuple[float | None, float]:
    """the car camera's own reading of an object's speed and the share of |speed| by which it may be off: its speed field at ego
    speeds below CAR_FIELD_MAX_V, above them the slope of its own distance (which reads short beyond 70 m); None: not usable yet"""
    if ego.v_ego < CAR_FIELD_MAX_V:
      return o.v_rel, 0.0
    cv = self._slope(o.d_rel, t)
    f = min(max((o.d_rel - 70.0) / 30.0, 0.0), 1.0)
    return cv, CAR_CAM_DD[1] + (CAR_CAM_FAR_SHORT - CAR_CAM_DD[1]) * f

  def _car_stands(self, o: CamObject, ego: Ego, t: float, trk: RadarTrack) -> bool:
    """the car camera's own reading shows the object as slow or standing and at the standing radar track's own speed"""
    cv, bias = self._car_speed(o, ego, t)
    if cv is None:
      return False
    gate = STAND_CAM_V[0] + STAND_CAM_V[1] * o.d_rel
    hard = max(STAND_HARD_V[0], STAND_HARD_V[1] * o.d_rel) + bias * abs(trk.v_rel)
    return abs(ego.v_ego + cv) < gate and abs(trk.v_rel - cv) < hard

  def _two_cameras(self, lead: CommaLead, cams, ego: Ego, t: float) -> CamObject | None:
    """the car camera's object that is the comma lead's object: at its place and, where the car camera's speed is usable, at its
    speed. The nearest such object."""
    best = None
    for o in cams:
      if not self._car_agrees(o, lead.d_rel, lead.y_rel):
        continue
      cv, bias = self._car_speed(o, ego, t)
      if cv is None and ego.v_ego >= CAR_FIELD_MAX_V:
        continue  # no usable speed check (a non-nearest object, or no history yet): no agreement by position alone
      if cv is not None and abs(cv - lead.v_rel) >= max(CAMS_DV[0], CAMS_DV[1] * lead.d_rel) + bias * abs(lead.v_rel):
        continue
      if best is None or o.d_rel < best.d_rel:
        best = o
    return best

  def _two_camera_values(self, lead: CommaLead, o: CamObject, ego: Ego, t: float) -> tuple[float, float]:
    """distance and speed of a lead that two cameras agree on and no radar track shows: the nearer of the two distances; the comma
    camera's speed, unless the car camera's speed is more than CAMS_DV closer-closing (the one that closes faster)"""
    d = min(lead.d_rel, o.d_rel)
    v = lead.v_rel
    cv, _ = self._car_speed(o, ego, t)
    if cv is not None and cv < v - CAMS_V_PICK:
      v = cv
    return d, v

  @staticmethod
  def _car_dy(d: float, y: float = 0.0) -> float:
    """the lateral tolerance between the radar track and the car camera's object: by range, wider for a track far off the centre line (a
    bend: the camera's lane puts the object nearer the centre than the radar's track)"""
    return min(CAR_CAM_DY, max(CAR_STREAM_DY[2], CAR_STREAM_DY[0] + CAR_STREAM_DY[1] * d) + CAR_STREAM_DY_Y * max(0.0, abs(y) - 1.5))

  def _car_candidate(self, cams, tracks, lead_cand: _Cand | None, ego, curv, t: float) -> _Cand | None:
    """the car camera's in-lane object at a radar track's place: radar + car camera"""
    hold, hold_v = self.car.trk_id, self.car.trk_v
    for o in sorted(cams, key=lambda o: o.d_rel):
      # the radar track at its place (the car camera's speed is not used: it wraps)
      trk, best_key = None, None
      for tk in tracks:
        held = tk.track_id == hold and (hold_v is None or abs(tk.v_rel - hold_v) < HOLD_DV)
        w = 1.5 if held else 1.0
        # the tolerance grows with the lateral offset only for a bend that the path arc explains (the track is near the path)
        y_grow = tk.y_rel if self._path_off(tk, curv) < self.p['W_OUT'] + self.p['W_D_OUT'] * tk.d_rel + BEND_PATH_MARGIN else 0.0
        if abs(tk.y_rel - o.y_rel) >= self._car_dy(tk.d_rel, y_grow) * w or not self._track_ok(tk, ego, curv):
          continue
        if ego.v_ego + tk.v_rel < ONCOMING_V:
          continue  # oncoming
        if not self._car_agrees(o, tk.d_rel, tk.y_rel, w):
          continue
        if self._stands(tk, ego) and not self._car_stands(o, ego, t, tk):
          continue  # a standing track needs the camera's own reading to show a slow or standing object: else clutter
        key = abs(tk.d_rel - o.d_rel) - (1000.0 if w > 1.0 else 0.0)
        if best_key is None or key < best_key:
          trk, best_key = tk, key
      if trk is not None:
        comma = lead_cand is not None and self._car_agrees(o, lead_cand.d, lead_cand.y)
        return _Cand(trk.d_rel, trk.v_rel, trk.y_rel, trk.track_id, TargetSource.RADAR, 2 + comma, True, o.d_rel)
    return None  # a car-camera object with no radar track is a lead only together with the comma camera (the comma candidate)

  def _admit(self, c: _Cand, stream: _Stream) -> bool:
    """the range and sensor rules of a candidate: at least MIN_SENSORS of the three sensors agree on it"""
    p, near = self.params, self.p
    if c.sensors < MIN_SENSORS:
      return False
    cap = near['D_KEEP'] if stream.taken else near['D_TAKE']
    reach = c.d if c.has_radar else max(c.d, c.raw if c.raw is not None else 0.0)  # two cameras: the farther reading counts (the car camera reads short)
    if reach <= cap:
      return True
    return c.has_radar and c.d <= p.fuse_far_take_m and c.sensors >= p.fuse_far_sensors

  def _keep_candidate(self, stream: _Stream, tracks, ego: Ego, curv: float) -> _Cand | None:
    """a taken lead that followed a radar track stays on that track for fuse_keep_s after its cameras let go, while the track lives
    and stays in the path (the radar selector's own keep rule), up to fuse_far_take_m"""
    last = stream.last
    if last is None or last.track_id == -1 or stream.keep_s >= self.params.fuse_keep_s:
      return None
    keep_far = min(self.params.fuse_keep_s, KEEP_FAR_S)
    p = self.p
    for trk in tracks:
      if trk.track_id == last.track_id:
        if trk.d_rel > self.params.fuse_far_take_m or not self._track_ok(trk, ego, curv):
          return None
        if trk.d_rel > p['D_TAKE'] and stream.keep_s >= keep_far:
          return None  # beyond the radar selector's reach a lead is kept only a short time
        if ego.v_ego + trk.v_rel < ONCOMING_V:
          return None  # an oncoming track is no lead
        if stream.trk_v is not None and abs(trk.v_rel - stream.trk_v) >= HOLD_DV:
          return None  # the kept track must not jump in speed from one cycle to the next (another object under the same id)
        if self.params.fuse_stand_confirm and self.veto_on and self._stands(trk, ego) and stream.keep_s >= CONFIRM_HOLD_S:
          return None  # a standing track is followed only while a camera confirms it (a short hold for a flicker)
        if self._path_off(trk, curv) > p['W_OUT'] + p['W_D_OUT'] * trk.d_rel:
          return None
        return _Cand(trk.d_rel, trk.v_rel, trk.y_rel, trk.track_id, TargetSource.RADAR, 1, True, None)
    return None

  @staticmethod
  def _continues(s: _Stream, c: _Cand) -> bool:
    """the candidate is the object of the stream's last candidate (else the wait starts again): the camera's own reading did not
    jump; another radar track, or a switch between a radar track and the camera's own values, must have a speed within SAME_DV, and
    two radar tracks a distance that did not jump"""
    if s.ident is None or s.gap > FUSE_GAP_S:
      return False
    raw0, d0, v0, tid0, kind0 = s.ident
    if c.raw is not None and raw0 is not None:
      # a flip of radard's lead between radar-matched and vision-only moves its distance by the vision error: a wider tolerance then
      if c.kind != kind0:
        if abs(c.raw - raw0) > max(6.0, FLIP_TOL * max(c.raw, raw0)):
          return False
      elif abs(c.raw - raw0) > max(6.0, 0.25 * raw0):
        return False
    if c.track_id != tid0:
      if v0 is not None and c.v is not None and abs(c.v - v0) > SAME_DV:
        return False
      if c.track_id != -1 and tid0 != -1 and abs(c.d - d0) > max(6.0, 0.25 * d0):
        return False
    elif c.track_id == -1 and abs(c.d - d0) > max(6.0, 0.25 * d0):
      return False
    return True

  def _record(self, t: float, cams) -> None:
    """the car camera's reading of its nearest in-lane object, every cycle that it shows one (also while a radar track gives the
    values), stamped with the cycle's time; a gap in time or a step of the reading that no car makes in a cycle (JUMP_STEP) starts the history again"""
    h = self.hist
    if not cams:
      return
    raw = min(o.d_rel for o in cams)
    if h and (t - h[-1][0] > FUSE_GAP_S + 1e-6 or abs(raw - h[-1][1]) > max(JUMP_STEP[0], JUMP_STEP[1] * h[-1][1])):
      h.clear()  # a step that no car makes in one cycle: another object
    h.append((t, raw))
    while h and t - h[0][0] > SLOPE_WINDOW_S + 1e-6:
      h.pop(0)

  def _slope(self, raw: float, t: float) -> float | None:
    """the car camera's own reading over SLOPE_WINDOW_S as a speed (least squares), None before SLOPE_MIN_S of history or when the
    reading is not the one of the history"""
    h = self.hist
    if len(h) < 3 or h[-1][0] - h[0][0] < SLOPE_MIN_S - 1e-6 or t - h[-1][0] > 1e-6 or abs(raw - h[-1][1]) > 1.0:
      return None
    return self._lsq(h)

  @staticmethod
  def _lsq(h) -> float:
    n = len(h)
    mt = sum(x[0] for x in h) / n
    md = sum(x[1] for x in h) / n
    den = sum((x[0] - mt) ** 2 for x in h)
    return sum((x[0] - mt) * (x[1] - md) for x in h) / den if den > 0 else 0.0

  def _stream_step(self, stream: _Stream, cand: _Cand | None, t: float, dt: float, ego: Ego, tracks, curv: float) -> Target | None:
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
      if stream.standing and not stream.taken:
        if stream.since_miss >= STAND_MISS_GAP and stream.t > 0.0:
          stream.since_miss = 0  # one missing cycle in STAND_MISS_GAP is bridged: the wait stays, it does not count this cycle
        else:
          stream.reset()  # a standing candidate at speed needs nearly consecutive sightings: a flicker does not build up the wait
      stream.absent(dt)
      if stream.taken and stream.last is not None and stream.gap <= FUSE_GAP_S:
        lt = stream.last  # held through a short gap, moved by its own speed
        return Target(True, lt.source, lt.track_id, lt.d_rel + lt.v_rel * dt, lt.v_rel)
      return None
    if kept:
      stream.t += min(dt, MAX_COUNT_DT)
      stream.gap = 0.0
      if stream.ident is not None:
        stream.ident = (None, cand.d, cand.v, cand.track_id, cand.kind)
    else:
      if not self._continues(stream, cand):
        stream.t = 0.0
        stream.sm = None
        stream.taken = False
      stream.t += min(dt, MAX_COUNT_DT)
      stream.gap = 0.0
    stream.since_miss += 1
    fast_v = STAND_FAST_V - STAND_FAST_HYST if stream.standing else STAND_FAST_V  # the wait is not dropped at once below the border
    stream.standing = (ego.v_ego >= fast_v and cand.v is not None and abs(ego.v_ego + cand.v) < STAND_V
                       and (cand.source != TargetSource.RADAR or any(k.track_id == cand.track_id and self._stands(k, ego) for k in tracks)))
    stream.trk_id = cand.track_id if cand.source == TargetSource.RADAR else None
    stream.trk_v = cand.v if cand.source == TargetSource.RADAR else None
    d, v = cand.d, cand.v
    if not kept:
      stream.ident = (cand.raw, cand.d, v, cand.track_id, cand.kind)
    if cand.source == TargetSource.CAMERA:
      a = dt / (SMOOTH_TAU + dt)
      sd, sv = stream.sm if stream.sm is not None else (d, v)
      sd = sd + sv * dt  # the held distance moves with the relative speed: no lag in a steady approach
      sd, sv = sd + a * (d - sd), sv + a * (v - sv)
      stream.sm = (sd, sv)
      d, v = sd, sv
    else:
      stream.sm = None
    # three sensors on a standing object (radar, comma camera and car camera): STAND_TAKE3_S at any speed
    wait = p.fuse_take_s
    if stream.standing:
      wait = max(wait, STAND_TAKE3_S if cand.sensors >= 3 else STAND_TAKE_S)
    # the wait is a rule of the take. A taken lead stays taken while it is the same object (_continues above): the wait can grow after the
    # take (a standing lead that three sensors took after STAND_TAKE3_S and one camera then lets go of; a lead that slows to a stand)
    if not stream.taken and stream.t < wait - 1e-6:
      stream.last = None
      return None
    stream.taken = True
    tgt = Target(True, cand.source, cand.track_id, d, v)
    stream.last = tgt
    return tgt

  def _confirms(self, trk: RadarTrack, lead: CommaLead, cams, ego: Ego, t: float) -> bool:
    """a camera shows an object in the way at the radar track's place, as slow or standing and at the track's own speed: the comma
    lead (position within the match window, its own absolute speed standing by STAND_CAM_V) or the car camera's in-lane object (also
    with the low-speed status LOW_STATUS: position window, speed field or slope)"""
    if lead.present:
      dd = max(COMMA_VISION_DD[0], COMMA_VISION_DD[1] * trk.d_rel)
      if (abs(lead.d_rel - trk.d_rel) < dd and abs(lead.y_rel - trk.y_rel) < MATCH_DY
              and abs(ego.v_ego + lead.v_rel) < STAND_CAM_V[0] + STAND_CAM_V[1] * lead.d_rel
              and abs(trk.v_rel - lead.v_rel) < max(STAND_HARD_V[0], STAND_HARD_V[1] * lead.d_rel)):
        return True
    return any(self._car_agrees(o, trk.d_rel, trk.y_rel) and self._car_stands(o, ego, t, trk) for o in cams)

  def _unconfirmed_standing(self, base: Target, t: float, tracks, lead: CommaLead, cams, ego: Ego) -> bool:
    """the radar selector's target is a radar track that never moved (and stands) that no camera confirmed for CONFIRM_MIN_S within
    CONFIRM_HOLD_S. A track the radar selector has seen moving is never vetoed (a car that stopped in front of us, whatever class
    the radar gives it now). The record of a confirmation lasts through gaps of up to CONFIRM_HOLD_S."""
    trk = next((k for k in tracks if k.track_id == base.track_id), None) if base.source == TargetSource.RADAR else None
    obj = getattr(self.base, 'objs', {}).get(base.track_id) if trk is not None else None
    self.base_stands = trk is not None and self._stands(trk, ego) and not (obj is not None and obj.ever_moving)
    if not self.base_stands:
      self._conf = None
      return False
    if self._confirms(trk, lead, cams, ego, t):
      if self._conf is None or self._conf[0] != trk.track_id or t - self._conf[2] > CONFIRM_HOLD_S + 1e-6:
        self._conf = [trk.track_id, t, t]
      self._conf[2] = t
    elif self._conf is not None and self._conf[0] != trk.track_id:
      self._conf = None
    c = self._conf
    return not (c is not None and c[0] == trk.track_id and t - c[2] <= CONFIRM_HOLD_S + 1e-6 and c[2] - c[1] >= CONFIRM_MIN_S - 1e-6)

  def _floor_target(self, t, radar, cam_objects, ego, cruise, tracks, lead, cams, vetoed_id: int | None = None) -> Target:
    """the unchanged radar selector on the radar frame without the standing tracks that were never seen moving and that no camera confirms
    (the ones the veto drops): a moving radar track behind a dropped standing one is still followed"""
    objs = getattr(self.base, 'objs', {})
    keep = []
    for trk in radar.tracks:
      if trk.valid and trk.track_id == vetoed_id:
        continue  # the veto's own verdict on the radar selector's target: the floor must agree with it
      if trk.valid and self._stands(trk, ego):
        o = objs.get(trk.track_id)
        if not (o is not None and o.ever_moving) and not self._confirms(trk, lead, cams, ego, t):
          continue
      keep.append(trk)
    self.floor_on = True
    return self.floor_sel.update(t, replace(radar, tracks=tuple(keep)), cam_objects, ego, cruise)

  @staticmethod
  def _radard_vouches(tgt: Target, lead: CommaLead, ego: Ego, y_trk: float | None) -> bool:
    """radard's lead is matched to this radar track (radar = True) at its place and shows a standing speed: a stopped car with a moving
    track beyond it, not clutter"""
    return (lead.present and lead.radar and tgt.source == TargetSource.RADAR and tgt.track_id != -1 and y_trk is not None
            and abs(lead.d_rel - tgt.d_rel) < max(COMMA_RADAR_DD[0], COMMA_RADAR_DD[1] * lead.d_rel)
            and abs(lead.y_rel - y_trk) < VOUCH_DY
            and abs(ego.v_ego + lead.v_rel) < STAND_CAM_V[0] + STAND_CAM_V[1] * lead.d_rel)

  def _is_clutter(self, pick: Target, tgt: Target, lead: CommaLead, ego: Ego, y_trk: float | None) -> bool:
    """a standing candidate nearer than a moving pick that is not followed: clutter in front of the lead. A standing radar track that a
    stream took (radar + a camera agree on it: two of three sensors) is followed unless CLUTTER_SKIP_CONFIRMED; the camera-valued ones (no
    radar track) stay skipped, and so does a radar track that radard did not match at its own place when CLUTTER_SKIP_CONFIRMED."""
    if self._standing(pick, ego) or not self._standing(tgt, ego) or tgt.d_rel >= pick.d_rel:
      return False
    if tgt.source == TargetSource.RADAR and tgt.track_id != -1 and not CLUTTER_SKIP_CONFIRMED:
      return False
    return not self._radard_vouches(tgt, lead, ego, y_trk)

  def _standing(self, tgt: Target, ego: Ego) -> bool:
    return abs(ego.v_ego + tgt.v_rel) < STAND_V

  def _same_object(self, a: Target, b: Target, a_is_radar_selector: bool, ego: Ego) -> bool:
    """b is the object of a (a is the pick so far)"""
    if a.track_id != -1 and a.track_id == b.track_id:
      return True
    if a.source == TargetSource.RADAR and b.source == TargetSource.RADAR:
      return False  # two radar tracks: the nearest wins
    if abs(a.v_rel - b.v_rel) >= SAME_OBJ_DV:
      return False  # a much slower (or faster) object is another one, however near its distance is
    frac = SAME_FRAC_RADAR if a_is_radar_selector and not self._standing(a, ego) else SAME_FRAC
    if a.d_rel < SAME_NEAR_D:
      frac = min(frac, SAME_FRAC_NEAR)
    return abs(a.d_rel - b.d_rel) < max(4.0, frac * max(a.d_rel, b.d_rel))

  # ---- the selector ----
  def update(self, t: float, radar: RadarFrame, cam_objects: CamFrame, ego: Ego, cruise: Cruise) -> Target:
    base = self.base.update(t, radar, cam_objects, ego, cruise)  # the radar selector, unchanged
    if self.failed:
      return base
    try:
      return self._fuse(base, t, radar, cam_objects, ego, cruise)
    except Exception:
      self.failed = True
      carlog.exception("stock-like cruise: camera fusion failed, the radar selector alone for the rest of the drive")
      self.info = dict(pick='failed')
      return base

  def _fuse(self, base: Target, t: float, radar: RadarFrame, cam_objects: CamFrame, ego: Ego, cruise: Cruise) -> Target:
    dt = 0.05 if self.t_last is None else min(max(t - self.t_last, 0.0), 0.5)
    self.t_last = t
    tracks = [trk for trk in radar.tracks if trk.valid]
    curv = getattr(self.base, 'yaw_f', 0.0) / max(ego.v_ego, 1.0)
    lead = self._lead(t)
    cams = self._car_objects(cam_objects, ego) if self.params.fuse_car_camera else []

    self._record(t, cams)
    vetoed = False
    self.base_stands = False  # the radar selector's target is a standing radar track (for the replay tools)
    self.veto_on = ego.v_ego >= VETO_MIN_V + VETO_HYST or (self.veto_on and ego.v_ego >= VETO_MIN_V - VETO_HYST)
    if self.params.fuse_stand_confirm and base.present and self.veto_on:
      vetoed = self._unconfirmed_standing(base, t, tracks, lead, cams, ego)
    self._observe_veto(t, base, vetoed, tracks, ego)
    if self.params.fuse_stand_confirm and self.floor_sel is not None:
      # the floor runs at every speed (warm: no empty cycle at the border), and is used only while the veto drops the target
      floor = self._floor_target(t, radar, cam_objects, ego, cruise, tracks, lead, cams, base.track_id if vetoed else None)
      if vetoed:
        base = floor  # the radar selector's standing target without a camera that confirms it: the radar selector's target without it
    elif vetoed:
      base = NO_TARGET
    lead_cand = self._comma_candidate(lead, tracks, cams, ego, curv, t)
    comma_t = self._stream_step(self.comma, lead_cand, t, dt, ego, tracks, curv)
    car_cand = self._car_candidate(cams, tracks, lead_cand, ego, curv, t) if cams else None
    car_t = self._stream_step(self.car, car_cand, t, dt, ego, tracks, curv)
    self.pending = any(st.t > 0.0 and st.gap <= FUSE_GAP_S for st in (self.comma, self.car))

    pick = base
    pick_name = 'radar' if base.present else 'none'
    y_of = {trk.track_id: trk.y_rel for trk in tracks}
    for name, tgt in (('comma', comma_t), ('car', car_t)):
      if tgt is None or not tgt.present:
        continue
      if not pick.present:
        pick, pick_name = tgt, name
      elif self._same_object(pick, tgt, pick_name == 'radar', ego):
        if pick_name != 'radar' and pick.source == TargetSource.CAMERA and tgt.source == TargetSource.RADAR:
          pick, pick_name = tgt, name  # the same car: the one with the radar track's values
      elif self._is_clutter(pick, tgt, lead, ego, y_of.get(tgt.track_id)):
        continue  # a standing object nearer than a moving lead is clutter in front of it, not an obstacle in the lane
      elif tgt.d_rel < pick.d_rel:
        pick, pick_name = tgt, name
    if base.present and pick.present and pick.d_rel > base.d_rel + 0.01 and ego.v_ego + base.v_rel >= ONCOMING_V \
            and not self._same_object(base, pick, True, ego):
      pick, pick_name = base, 'radar'  # a nearer in-path object of the radar selector is never traded for another, farther one (the camera pick
      #                                  that was replaced by its radar track's values, which is farther than the radar selector's target)
    self.info = dict(pick=pick_name, comma=lead.present, comma_cand=lead_cand is not None, car_cand=car_cand is not None,
                     comma_taken=comma_t is not None, car_taken=car_t is not None, base=base.present, vetoed=vetoed, base_stands=self.base_stands)
    self._log_take(t, pick_name, pick)
    return pick

  def _observe_veto(self, t: float, base: Target, vetoed: bool, tracks, ego: Ego) -> None:
    """an observation log, no control change: the veto drops a radar-only standing track that looks like a stopped car in the lane (near,
    closing, good quality, ego lane). Once per episode of the veto on that track, at most one line per LOG_EVERY_S. It is the case that the
    veto exists for, and also the case in which a real stopped car with no camera sighting would be dropped: the drives show how often."""
    if not vetoed:
      self._veto_ep = None
      return
    trk = next((k for k in tracks if k.track_id == base.track_id), None)
    if (trk is None or self._veto_ep == trk.track_id or t - self._veto_log_t < LOG_EVERY_S or trk.d_rel >= OBS_VETO_D or trk.v_rel >= -0.5
            or ego.v_ego <= VETO_MIN_V + VETO_HYST or trk.track_quality < OBS_VETO_Q or trk.lane_flag != LANE_FLAG_EGO):
      return
    self._veto_ep = trk.track_id
    self._veto_log_t = t
    carlog.info({"event": "stock-like cruise veto dropped a standing track", "d_rel": round(trk.d_rel, 1), "v_rel": round(trk.v_rel, 1),
                 "v_ego": round(ego.v_ego, 1), "radar_track": trk.track_id, "quality": trk.track_quality})

  def _log_take(self, t: float, name: str, tgt: Target) -> None:
    """one log line when a fused target is taken (or changes to another object), at most one a second"""
    key = (name, tgt.track_id) if name in ('comma', 'car') else None
    if key is not None and key != self._log_key and t - self._log_t >= LOG_EVERY_S:
      self._log_t = t
      self._log_line(name, tgt)
    self._log_key = key

  @staticmethod
  def _log_line(name: str, tgt: Target) -> None:
    carlog.info({"event": "stock-like cruise fused take", "source": name, "d_rel": round(tgt.d_rel, 1), "v_rel": round(tgt.v_rel, 1),
                 "radar_track": tgt.track_id if tgt.track_id != -1 else None})
