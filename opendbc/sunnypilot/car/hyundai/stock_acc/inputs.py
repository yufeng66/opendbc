"""
Inputs of the stock-like cruise.

The front radar's track list (0x210-0x21F) and the car camera's object list (0x180/0x181 on the camera bus) are read
by parsers private to this mode. They are not CarState parsers, so a radar or camera dropout cannot clear
carState.canValid. All times are CAN timestamps (ns, the time stamp of the can packet), never step counts.

The radar tracks are decoded with the functions of opendbc/car/hyundai/radar_interface.py (one implementation);
this parser also keeps the raw fields the radar interface drops.
"""
import math
from collections import deque
from dataclasses import dataclass, replace

from opendbc.can import CANParser
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.hyundai.hyundaicanfd import CanBus
from opendbc.car.hyundai.radar_interface import RADAR_210_21F, decode_radar_track, get_detected_radar_tracks, \
                                                get_radar_track_motion_state, get_radar_track_state, get_track_ts_nanos, \
                                                is_radar_track_valid

CAMERA_DBC = "hyundai_camera_objects_180_181_generated"
CAMERA_MSGS = (("CAM_OBJECTS_180", 0x180), ("CAM_OBJECTS_181", 0x181))
CAMERA_FREQUENCY = 33
CAMERA_SLOT_PREFIXES = ("1_", "2_")
CAMERA_STATUS_IN_LANE = 0x2D  # only in the first slot of 0x180

# Car camera field scales: a fit of logged frames against the radar (untracked/c3x_logs_2026-12-17/analysis_carcam/common.py,
# vfit.txt). The relative speed fit is suspect (odd offset; wraps beyond about -23 m/s closing): raw values are kept too.
CAMERA_DIST_SCALE = 0.05244
CAMERA_DIST_OFFSET = -0.17
CAMERA_LAT_SCALE = 0.0941  # left positive
CAMERA_VREL_SCALE = 0.01204
CAMERA_VREL_OFFSET = 2.304

SET_SPEED_UNSET_KPH = 250.0  # hudControl.setSpeed at or above this (km/h) is openpilot's unset set speed (255 km/h)

RADAR_CYCLE_HISTORY = 100
# cycles completed in one card step that get a snapshot of their own (normally 1, 2 when a step is late); the older ones of a
# longer backlog (at start) are counted but not decoded
RADAR_SNAPSHOTS_PER_UPDATE = 4
# the radar signals the mode decodes (of 32 per frame): what the snapshot reads (the lifecycle STATE / STATE_ALT, AGE for
# the track id, the position and speed, MOTION_STATE, the lane flag NEW_SIGNAL_4, TRACK_QUALITY) and the frame's
# CHECKSUM and COUNTER, so the checks stay. COAST_AGE, RCS, REL_ACCEL, REL_LAT_SPEED, OBJECT_ID and NEW_SIGNAL_18 are not
# decoded (cost per radar cycle).
RADAR_SIGNALS = frozenset({"CHECKSUM", "COUNTER"} | {
  prefix + name for prefix in ("1_", "2_")
  for name in ("STATE", "STATE_ALT", "AGE", "LONG_DIST", "LAT_DIST", "REL_SPEED", "MOTION_STATE", "NEW_SIGNAL_4", "TRACK_QUALITY")})

# Track id rule of the stock-target study (untracked/c3x_logs_2026-12-17/stockacc_target/build_tab.py, object_ids): a slot
# keeps its id while it stays occupied (STATE != 0), its AGE does not fall by more than 1 and its distance does not jump by
# more than 3 m against the previous cycle's distance + REL_SPEED * dt; any gap of more than 0.3 s between cycles starts new ids.
TRACK_ID_JUMP_M = 3.0
TRACK_ID_MAX_GAP_S = 0.3
# A radar frame that did not arrive in a cycle (lost, or failed its checksum or counter) is no news, not an empty slot (not in
# the study's rule: the car's unit does not see our CAN losses): its two slots keep their last track, the distance advanced by
# REL_SPEED x dt, with the same id, for at most RADAR_CARRY_CYCLES missed cycles in a row (RadarTrack.missed counts them). A
# frame that arrived and says the slot is empty empties it. Longer losses and gaps above TRACK_ID_MAX_GAP_S: the rule above
# (a new id when the frame returns; the target selector's carry-over, target.py rule 6, moves the target to it within 1 s).
RADAR_CARRY_CYCLES = 2
# A radar that goes partly silent (frames 0x210-0x21E lost or failing their checksum while 0x21F still completes the cycles)
# would look alive with no tracks. So each of the 16 frames has its own time of last valid arrival (arrived, checksum and
# counter good: the CANParser's time stamp), and RadarFrame.frames_age_s is the age of the oldest; the mode treats the radar
# as stale or faulted on the larger of the cycle age and this age (controller.py, StockAccParams.radar_stale_s, radar_fault_s).


@dataclass(frozen=True, slots=True)
class RadarTrack:
  slot: int  # 0-31: (address - 0x210) * 2 + slot in the frame
  track_id: int  # stable while the radar keeps the object in this slot (rule above); a new object gets a new id
  valid: bool  # measured or coasted: the rule of the radar interface
  d_rel: float  # m
  y_rel: float  # m
  v_rel: float  # m/s
  motion_state: int  # 0 unknown, 1 stationary, 2 moving, 3 stopped, 4 oncoming
  lane_flag: int  # NEW_SIGNAL_4: the radar's own lane flag, 2 = in the ego lane (0-2)
  age: int  # radar's track age count
  state: int  # lifecycle as the radar interface reads it (STATE, or STATE_ALT mapped)
  # raw fields the radar interface drops
  state_raw: int
  state_alt: int
  track_quality: int
  # not decoded (RADAR_SIGNALS): 0 here, kept for the study tools
  coast_age: int = 0
  rcs: int = 0
  rel_accel: float = 0.0  # m/s^2
  rel_lat_speed: float = 0.0  # m/s
  object_id: int = 0
  missed: int = 0  # radar cycles in a row this slot's frame did not arrive and the track was carried (RADAR_CARRY_CYCLES)


@dataclass(frozen=True, slots=True)
class RadarFrame:
  t_nanos: int = 0  # CAN time of the packet that completed the cycle, 0 = no complete cycle yet
  age_s: float = math.inf  # time since then, at the latest CAN packet
  tracks: tuple[RadarTrack, ...] = ()  # every non-empty slot received in this cycle
  cycles: int = 0  # complete cycles seen
  # time since the last valid arrival of the oldest of the 16 frames 0x210-0x21F, at the latest CAN packet (inf: a frame not
  # yet received), and that frame's address
  frames_age_s: float = math.inf
  oldest_frame: int = 0

  @property
  def health_age_s(self) -> float:
    """the age the mode judges the radar by: the older of the last complete cycle and the oldest frame"""
    return max(self.age_s, self.frames_age_s)

  @property
  def valid_tracks(self) -> tuple[RadarTrack, ...]:
    return tuple(trk for trk in self.tracks if trk.valid)

  @property
  def n_valid(self) -> int:
    return sum(1 for trk in self.tracks if trk.valid)


@dataclass(frozen=True, slots=True)
class CamObject:
  slot: int  # 0 = 0x180 first slot, 1 = 0x180 second, 2 = 0x181 first, 3 = 0x181 second
  t_nanos: int  # CAN time of the frame
  status: int  # raw: 0 empty, 0x2d in-lane object (slot 0 only), 0x23 other object
  age: int  # raw: frames, saturates at 255
  d_rel: float  # m (fit)
  y_rel: float  # m, left positive (fit)
  v_rel: float  # m/s (fit, suspect)
  long_dist_raw: int
  lat_dist_raw: int
  rel_speed_raw: int
  byte_2: int  # raw, meaning unknown
  byte_3: int  # raw, meaning unknown

  @property
  def present(self) -> bool:
    return self.status != 0

  @property
  def in_lane(self) -> bool:
    return self.slot == 0 and self.status == CAMERA_STATUS_IN_LANE


@dataclass(frozen=True, slots=True)
class CamFrame:
  t_nanos_180: int = 0  # 0 = not received yet
  t_nanos_181: int = 0
  age_s: float = math.inf  # age of the older of the two frames, at the latest CAN packet
  objects: tuple[CamObject, ...] = ()  # present objects only


@dataclass(frozen=True, slots=True)
class Ego:
  v_ego: float = 0.0  # m/s
  a_ego: float = 0.0  # m/s^2
  yaw_rate: float = 0.0  # rad/s, left positive
  yaw_rate_deg: float = 0.0  # deg/s, left positive, as sent (ESP12)
  steering_angle_deg: float = 0.0
  gas_pressed: bool = False
  brake_pressed: bool = False
  standstill: bool = False
  left_blinker: bool = False
  right_blinker: bool = False
  # inputs of the control law, decoded as in its study (stockacc_accel/build.py, lib.py): CarState.stock_acc_chassis, bus 1
  v_wheels_rear: float = 0.0  # m/s, mean of WHL_SPD11 WHL_SPD_RL and WHL_SPD_RR (km/h) / 3.6
  v_cluster_mph: float = 0.0  # mph, CLU11 CF_Clu_Vanz + CF_Clu_VanzDecimal (converted from km/h on a metric cluster: untested)
  a_long_esp: float = 0.0  # m/s^2, ESP12 LONG_ACCEL
  driver_braking: bool = False  # TCS13 DriverBraking

  @staticmethod
  def from_car_state(CS, out=None) -> 'Ego':
    # out: the CarState of this step, for callers where CS.out is not yet set to it
    out = CS.out if out is None else out
    yaw_rate_deg = float(getattr(CS, "adrv_yaw_rate", 0.0))
    whl_rl, whl_rr, vanz, long_accel, driver_braking = getattr(CS, "stock_acc_chassis", (0.0, 0.0, 0.0, 0.0, 0.0))
    v_cluster_mph = vanz * CV.KPH_TO_MPH if getattr(CS, "is_metric", False) else vanz
    return Ego(v_ego=float(out.vEgo), a_ego=float(out.aEgo), yaw_rate=math.radians(yaw_rate_deg), yaw_rate_deg=yaw_rate_deg,
               steering_angle_deg=float(out.steeringAngleDeg), gas_pressed=bool(out.gasPressed), brake_pressed=bool(out.brakePressed),
               standstill=bool(out.standstill), left_blinker=bool(out.leftBlinker), right_blinker=bool(out.rightBlinker),
               v_wheels_rear=(whl_rl / 3.6 + whl_rr / 3.6) / 2, v_cluster_mph=float(v_cluster_mph), a_long_esp=float(long_accel),
               driver_braking=bool(driver_braking))


@dataclass(frozen=True, slots=True)
class Cruise:
  enabled: bool = False  # openpilot engaged (CC.enabled)
  long_active: bool = False  # CC.longActive
  override: bool = False  # CC.cruiseControl.override (gas override)
  set_speed: float = 0.0  # m/s (hudControl.setSpeed)
  gap: int = 0  # 1-4, hudControl.leadDistanceBars
  main_on: bool = False
  set_speed_mph: float = 0.0  # the set speed of the sent SCC12 VSetDis, in mph (below)
  set_speed_valid: bool = True  # False while openpilot's set speed is unset (V_CRUISE_UNSET, 255 km/h: sent as VSetDis 158 mph)

  @staticmethod
  def from_car_control(CC, CS) -> 'Cruise':
    main_on = bool(getattr(CS, "main_cruise_enabled", False))
    # VSetDis as the car controller sends it: hudControl.setSpeed in the cluster's unit, rounded by the packer (8 bits, factor
    # 1), 0 while the main switch is off; in mph for the law (a metric cluster sends km/h: converted, untested)
    is_metric = bool(getattr(CS, "is_metric", False))
    set_speed_in_units = CC.hudControl.setSpeed * (CV.MS_TO_KPH if is_metric else CV.MS_TO_MPH)
    vsetdis = (int(math.floor(set_speed_in_units + 0.5)) & 0xFF) if main_on else 0
    # unset: openpilot's V_CRUISE_UNSET (255 km/h) as hudControl.setSpeed; the highest valid set speed is V_CRUISE_MAX (145 km/h)
    set_speed_valid = CC.hudControl.setSpeed * CV.MS_TO_KPH < SET_SPEED_UNSET_KPH
    return Cruise(enabled=bool(CC.enabled), long_active=bool(CC.longActive), override=bool(CC.cruiseControl.override),
                  set_speed=float(CC.hudControl.setSpeed), gap=int(CC.hudControl.leadDistanceBars), main_on=main_on,
                  set_speed_mph=vsetdis * CV.KPH_TO_MPH if is_metric else float(vsetdis), set_speed_valid=bool(set_speed_valid))


class RadarTrackParser:
  """Own CANParser on the radar's 0x210-0x21F frames; snapshots the 32 slots when a cycle completes (frame 0x21F).
  new_frames: the snapshots of the latest update, oldest first (one per completed cycle, up to RADAR_SNAPSHOTS_PER_UPDATE)."""

  def __init__(self, CP):
    self.spec = RADAR_210_21F
    detected = next((rt for rt in get_detected_radar_tracks(CP) if rt.spec is RADAR_210_21F), None)
    self.bus = detected.bus if detected is not None else CanBus(CP).ACAN
    self.start_addr = self.spec.start_addr
    self.end_addr = self.spec.end_addr
    self.msg_names = tuple(f"RADAR_TRACK_{addr:x}" for addr in self.spec.address_range)
    self._frame_ts_key = f"{self.spec.track_prefixes[0]}LONG_DIST"  # as get_track_ts_nanos for RADAR_210_21F
    self._frames = tuple(zip(self.spec.address_range, self.msg_names, strict=True))
    self.parser = CANParser(self.spec.dbc_name, [(name, self.spec.frequency) for name in self.msg_names], self.bus,
                            signals=RADAR_SIGNALS)
    self.cycle_times: deque[int] = deque(maxlen=RADAR_CYCLE_HISTORY)  # CAN time of each complete cycle
    self.cycles = 0
    self.frame = RadarFrame()
    self.new_frames: list[RadarFrame] = []
    self._next_track_id = 1
    self._prev_slots: dict[int, RadarTrack] = {}  # occupied slots of the previous snapshot

  def update(self, batches: list) -> None:
    # parse packet by packet: a cycle completes at the time of the packet that carries its last frame. Snapshots of the
    # newest RADAR_SNAPSHOTS_PER_UPDATE cycles only (a CAN backlog at start holds many).
    self.new_frames = []
    ends = [k for k, (_, frames) in enumerate(batches) if any(f[0] == self.end_addr for f in frames)]
    first_snapshot = ends[-RADAR_SNAPSHOTS_PER_UPDATE] if len(ends) > RADAR_SNAPSHOTS_PER_UPDATE else 0
    for k, (t, frames) in enumerate(batches):
      if self.end_addr in self.parser.update([(t, frames)]):
        prev_cycle = self.cycle_times[-1] if self.cycle_times else 0
        self.cycle_times.append(t)
        self.cycles += 1
        if k >= first_snapshot:
          self._snapshot(prev_cycle)

  def oldest_frame(self) -> tuple[int, int]:
    """(CAN time of the last valid arrival, address) of the frame that arrived valid least recently; time 0 = never"""
    ts_nanos, key = self.parser.ts_nanos, self._frame_ts_key
    t_old, addr_old = -1, 0
    for addr, name in self._frames:
      ts = ts_nanos[name][key]
      if t_old < 0 or ts < t_old:
        t_old, addr_old = ts, addr
    return t_old, addr_old

  def _snapshot(self, prev_cycle: int) -> None:
    t_nanos = self.cycle_times[-1]
    spec, parser = self.spec, self.parser
    dt = (t_nanos - self.frame.t_nanos) * 1e-9 if self.frame.t_nanos else math.inf
    tracks = []
    for i, name in enumerate(self.msg_names):
      msg = parser.vl[name]
      for j, prefix in enumerate(spec.track_prefixes):
        slot = i * 2 + j
        prev = self._prev_slots.get(slot)
        ts = get_track_ts_nanos(parser, name, spec, prefix)
        if ts == 0 or ts <= prev_cycle:
          # not received in this cycle (lost, or failed its checksum or counter): carry the slot's last track (RADAR_CARRY_CYCLES)
          if prev is not None and prev.missed < RADAR_CARRY_CYCLES and dt <= TRACK_ID_MAX_GAP_S:
            tracks.append(replace(prev, d_rel=prev.d_rel + prev.v_rel * dt, missed=prev.missed + 1))
          continue
        state = get_radar_track_state(spec, msg, prefix)
        if state == 0:
          continue
        d_rel, y_rel, v_rel = decode_radar_track(spec, msg, prefix)
        age = int(msg[f"{prefix}AGE"])
        if prev is None or age < prev.age - 1 or abs(d_rel - prev.d_rel - prev.v_rel * dt) > TRACK_ID_JUMP_M or dt > TRACK_ID_MAX_GAP_S:
          track_id = self._next_track_id
          self._next_track_id += 1
        else:
          track_id = prev.track_id
        tracks.append(RadarTrack(
          slot=slot, track_id=track_id, valid=is_radar_track_valid(spec, msg, prefix), d_rel=float(d_rel), y_rel=float(y_rel),
          v_rel=float(v_rel), motion_state=get_radar_track_motion_state(spec, msg, prefix),
          lane_flag=int(msg[f"{prefix}NEW_SIGNAL_4"]), age=age, state=state,
          state_raw=int(msg[f"{prefix}STATE"]), state_alt=int(msg[f"{prefix}STATE_ALT"]),
          track_quality=int(msg[f"{prefix}TRACK_QUALITY"]),
        ))
    self._prev_slots = {trk.slot: trk for trk in tracks}
    self.frame = RadarFrame(t_nanos=t_nanos, tracks=tuple(tracks), cycles=self.cycles)
    self.new_frames.append(self.frame)


class CameraObjectParser:
  """Own CANParser on the car camera's object list (new DBC, HKG CAN-FD checksum and counter checked)."""

  def __init__(self, CP):
    self.bus = CanBus(CP).CAM
    self.parser = CANParser(CAMERA_DBC, [(name, CAMERA_FREQUENCY) for name, _ in CAMERA_MSGS], self.bus)
    self.frame = CamFrame()

  def update(self, batches: list) -> None:
    if not batches or not self.parser.update(batches):
      return
    parser = self.parser
    objects = []
    ts = []
    for m, (name, _) in enumerate(CAMERA_MSGS):
      t_msg = parser.ts_nanos[name]["COUNTER"]
      ts.append(t_msg)
      if t_msg == 0:
        continue
      msg = parser.vl[name]
      for j, prefix in enumerate(CAMERA_SLOT_PREFIXES):
        status = int(msg[f"{prefix}STATUS"])
        if status == 0:
          continue
        dist_raw = int(msg[f"{prefix}LONG_DIST_RAW"])
        lat_raw = int(msg[f"{prefix}LAT_DIST_RAW"])
        vrel_raw = int(msg[f"{prefix}REL_SPEED_RAW"])
        objects.append(CamObject(
          slot=m * 2 + j, t_nanos=t_msg, status=status, age=int(msg[f"{prefix}AGE"]),
          d_rel=dist_raw * CAMERA_DIST_SCALE + CAMERA_DIST_OFFSET, y_rel=lat_raw * CAMERA_LAT_SCALE,
          v_rel=vrel_raw * CAMERA_VREL_SCALE + CAMERA_VREL_OFFSET, long_dist_raw=dist_raw, lat_dist_raw=lat_raw,
          rel_speed_raw=vrel_raw, byte_2=int(msg[f"{prefix}BYTE_2"]), byte_3=int(msg[f"{prefix}BYTE_3"]),
        ))
    self.frame = CamFrame(t_nanos_180=ts[0], t_nanos_181=ts[1], objects=tuple(objects))


class StockAccInputs:
  """Splits each card step's CAN packets once into radar and camera frames and updates both parsers."""

  def __init__(self, CP):
    self.radar = RadarTrackParser(CP)
    self.camera = CameraObjectParser(CP)
    self.t_nanos = 0  # CAN time of the latest packet seen
    self.radar_frame = self.radar.frame
    self.new_radar_frames: list[RadarFrame] = []  # the radar cycles completed in the latest update, oldest first
    self.camera_frame = self.camera.frame

  def update(self, can_packets) -> None:
    radar_bus, radar_start, radar_end = self.radar.bus, self.radar.start_addr, self.radar.end_addr
    cam_bus = self.camera.bus
    radar_batches = []
    cam_batches = []
    for t, frames in can_packets:
      radar_frames = []
      cam_frames = []
      for frame in frames:
        addr, bus = frame[0], frame[2]
        if bus == radar_bus and radar_start <= addr <= radar_end:
          radar_frames.append(frame)
        elif bus == cam_bus and (addr == 0x180 or addr == 0x181):
          cam_frames.append(frame)
      if radar_frames:
        radar_batches.append((t, radar_frames))
      if cam_frames:
        cam_batches.append((t, cam_frames))
      if t > self.t_nanos:
        self.t_nanos = t

    self.new_radar_frames = []
    if radar_batches:
      self.radar.update(radar_batches)
      self.new_radar_frames = self.radar.new_frames
    if cam_batches:
      self.camera.update(cam_batches)

    radar = self.radar.frame
    t_oldest, addr_oldest = self.radar.oldest_frame()
    self.radar_frame = replace(radar, age_s=self._age_s(radar.t_nanos), frames_age_s=self._age_s(t_oldest), oldest_frame=addr_oldest)
    cam = self.camera.frame
    oldest = min(cam.t_nanos_180, cam.t_nanos_181)
    self.camera_frame = replace(cam, age_s=self._age_s(oldest))

  def _age_s(self, t_nanos: int) -> float:
    if t_nanos == 0:
      return math.inf
    return max(self.t_nanos - t_nanos, 0) * 1e-9
