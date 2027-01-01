"""
The stock-like cruise mode: inputs -> target selector -> law -> shaping step -> cruise frame fields.

StockLikeAcc runs inside the Hyundai car controller (card). StockLikeAccCarController is the mix-in of the car
controller; update_stock_like_acc_inputs is the hook of the car interface's update() (it only keeps the step's inputs) and
update_stock_like_acc_after_send the hook card calls after sendcan (update_after_send), where the work is done.

The CAN parsers and the target selector run in that second hook, so the car process publishes carState and sends its frames
first. The selector runs once per complete radar cycle, engaged or not (as the car's unit does); its target is held between
cycles. What the car controller step of card step k reads is what the hook of step k-1 left: a new target reaches the law
one card step (10 ms) later than when the work ran in update(), and the input ages and accFaulted lag by one step too.
The law (StockLikeLaw, a port of the study's model of the car's own cruise) runs in the car controller once per sent cruise
frame (50 Hz), engaged or not. One law per card start.

Frame fields from the mode: SCC11 aReqRaw, aReqValue, JerkUpperLimit, JerkLowerLimit, ComfortBandUpper, ComfortBandLower;
SCC12 StopReq and ACC_ObjDist_Ref (the reference distance); SCC14 ObjStatus (0 no target, 1 target seen, 2 followed); with
StockAccParams.cluster_from_selector (on) also the cluster fields SCC12 ACC_ObjDist, SCC14 ACC_ObjRelSpd and ObjValid from
the selector's held target. Every other field is today's.
Display only, with the param HyundaiClusterSideCars: the cars in the neighbor lanes (side_cars.py) in the frames 0x399 / 0x39a.

Camera fusion (Stock+Model only, StockAccParams.fuse_cameras; fusion.py): the selector is a FusedTargetSelector, which also takes the
comma camera's lead (CarControlSP.leadOne, a reference stored by the car controller step and read in the after-send step) and the car
camera's in-lane object as leads. The radar measures; a standing radar track is followed only while a camera confirms it
(StockAccParams.fuse_stand_confirm). The copy never stores or reads the lead.

The network's own command (item 6, Stock+Model only, StockAccParams.net_mode; CarControl.actuators.accel is openpilot's planner request): at every law
step the planner's request is one more upper bound on aReqRaw (the law's net_max, before item 4's soft-stop floor and before the
ramp), the plain minimum. So it only ever lowers the request, never raises it, and the hand-over follows the ramp's jerk limits. A planner
request that is NaN or inf is no bound (logged once). With net_stop_hold the planner's stopping state (longControlState) also sets the stop
hold without a target (law.py). The copy never reads any of it.
Stock+Model is HyundaiStockLikeAcc = 3 (flag STOCK_LIKE_ACC_MODEL). The planner's request is its cruise law alone, or, while its model gate is
open (the model plans a stop, a curve or slow traffic), the lower of the cruise law and the driving model's request (longitudinal_planner.py,
stock_acc_model_gate.py), so the car runs the lower of the tuned law's request and the planner's. The planner side is in longitudinal_planner.py.
Urgent braking (item 8, Stock+Model only, StockAccParams.urgent; planner side: stock_acc_urgency.py): the planner reads the driving model's
hardest planned braking and, when it is hard, lowers its request toward the model's own and sends the urgency u (0 to 1) as
LongitudinalPlanSP.urgency -> CarControlSP.urgency. Here u only makes the fall of the request below 0 faster (law.py: the lower jerk limit,
at most urgent_jl = 4.0 m/s^3). The planner's lowered request reaches the law as the net bound (before the ramp), as any other. The live tune
key "urgent": false switches the whole rule off (the planner reads the same key). Stock Copy never reads u.
Tolerance band (item 9, the tuned controller's bars 3 and 4, StockAccParams.band_*): while the following distance is closer to the bar's own reference
than to the neighbouring bars' (and no sign of a need for more is there: closing, a braking lead, urgency, a lower bound from the network or the
anticipation), the positive request is capped (band_cap) and its rate of rise is lower (band_ju; this also slows the release of a brake). The weight
of the limits rises over band_enter_s and falls at once. There is no limit on the braking side: the band does not act on it directly (through the
carried ramp state a later release can differ slightly).
Live tune keys: band_cap, band_ju ([] = off).
Softer light braking (item 10, the tuned controller's bar 4 only, StockAccParams.decel_soft / brk_k / brk_jl; user decision of 12-20, option "B"):
while the following distance is close to bar 4's reference and nothing asks for more braking (the same kind of weight as the band's, with its own
thresholds: tuning.py brake_weight), a braking request of the law lighter than 1.5 m/s^2 is lowered by up to 30 % (in full up to 0.8), and while the
law's own request is lighter than 0.6 m/s^2 of braking its rate of fall is lowered toward 0.30 m/s^3. The network's request and the anticipation are
never softened, and the fall limit is not on while one of them (or the mode's bound or the soft stop) is the lowest request. Any urgency, a lead that
brakes hard, a fast closing, a request from the network that brakes more: the weight is 0 at once. Bars 1-3, Stock Copy and braking
deeper than 1.5 m/s^2 are as without it. Live tune key: decel_soft (false = the whole item off, the kill switch).
Ease of a hard brake before a stop (item 11, the tuned controller only, StockAccParams.hard_ease_j / hard_ease_d; user decision of 12-21): once the
request reached -3.0 m/s^2 behind a standing target (at or below 1.0 m/s) with the car below 8 m/s, the brake is let go from about 5 m/s on at a planned
rate (hard_ease_j = 1.7 m/s^3, more where the speed left is short) instead of below 3 m/s at the table's 5.0. Above 3 m/s only the law's own request is
eased: the planner's request (also the urgent one) stays the lower bound it is. Below 3 m/s the request is never above item 4's floor. It ends at the stop
hold, when the target is gone or moves, on gas and on disengage. A stop with a lighter brake is as without it. Live tune key: hard_ease_j (0 = off,
the kill switch). Rules: tuning.py hard_ease.
Stops as the car's own unit makes them (item 12, the tuned controller only, all on by default): unit_stop (law.py: StopReq by
the unit's gap and lead-speed rule, items 4 and 11 off, item 5 not at the end of the stop), unit_389 and unit_421_398 (the encoding of three frames, only
while the cruise frames carry a target, and during StopReq only a near one: else every byte is as with the switches off), hold_watch (law.py HoldWatch:
ends a StopReq that does not hold the car, and brakes to the standstill). Live tune keys of the same names (false = off, the kill switches).
The copy decides the go (copy_go, Stock+Model only, off by default; a test version, user decision of 12-30): the law may end its stop hold behind a car
that moves off while the planner still reports a stop. Then the planner's stopping state and its falling request do not count for at most 1.0 s; the
planner sees the start in carOutput and lets go of its stop (stock_acc_model_gate.py). Never for a stop without a target, during a forced deceleration,
urgent braking or with a stale radar. Rules: law.py CopyGo. Live tune key: copy_go (true = on), else the user setting
HyundaiStockAccCopyGo; the planner reads both too (params.py stock_model_params).
The last step before the frame (the tuned controller only; shaping.py): with StockAccParams.release_start aReqValue continues from the car's own
acceleration after an accelerator release, and with raw_to_value the sent aReqRaw is never above the sent aReqValue. Neither changes the law or its
state. Live tune keys: release_start, raw_to_value (false = off, the kill switches).
Never weaker than the tuned law without item 6 (law.py runs a second model of it and outputs the lower request), with one named exception:
on the step where the network's stop hold ends (the planner left stopping, the request is above 0.05), a target hold that the second model
set meanwhile (a car pulled up within 8 m and left) ends too, so the car moves off at the green light; the tuned law alone would keep it
until gas. A target that is still there and keeps the request below 0.05 keeps the hold.

Faults, two classes:
  - software fault: an exception anywhere in the mode (also while building it at card start), a NaN or inf. Latched until
    card restarts: the car controller sends today's frames (its own tuning and lead data) and CarState reports accFaulted,
    so openpilot disengages with an alert and cannot engage again in this drive.
  - input fault: no complete radar cycle, or no valid arrival of one of the 16 radar frames, for radar_fault_s while engaged
    (armed by the first cycle of the drive; before it, radar_fault_s of engaged time). CarState reports accFaulted while it lasts and until the inputs
    were healthy for input_recover_s; then it
    clears by itself and the driver can engage again. The mode keeps sending its own frames (no target and no positive
    request while the radar is stale).
  The radar is stale when its last complete cycle or the last valid arrival (arrived, checksum and counter good) of any one of
  its 16 frames 0x210-0x21F is older than radar_stale_s (RadarFrame.health_age_s). A partly silent radar (0x21F still arrives,
  other frames lost or failing their checksum) thus goes stale and then faults like a silent one. A frame lost for one or two
  cycles is carried by the parser (inputs.py, RADAR_CARRY_CYCLES) and stays below radar_stale_s.

Known behaviors, accepted (second review of 2026-12-18):
  - Engagement with a radar that is already dead: the input fault is armed only while engaged, so the driver can engage; the
    fault then rises on the first engaged frame (radar older than radar_fault_s; between radar_stale_s and radar_fault_s:
    after up to 0.7 s engaged with no target and no positive request), and openpilot disengages with an alert. A fault while
    disengaged ("no entry") would also switch off openpilot's steering, so it is not raised then.
  - Radar stale while braking: the bound of 0 (no positive request) lets a brake request fade at the ramp's jerk; when the
    input fault then disengages openpilot, aReqValue steps to 0.
  - After a software fault the car controller sends today's frames (openpilot's own request) for the 1-3 frames until
    openpilot disengages, so aReqValue can step once.
  - The cluster fields (ACC_ObjDist in whole meters, ACC_ObjRelSpd with the DBC scale 0.1 / -20) are encoded as in today's
    path, not with the unit's own scale (relative speed 0 = code 164, 0.1 m/s per code). item 12's unit_389 / unit_421_398 encode them as the unit.

Known behaviors, accepted (third review of 2026-12-18):
  - On the first one or two engaged frames the set speed the law gets (hudControl.setSpeed) can still be the old one.
    aReqValue stays at or below about +0.04 m/s^2 then, because the ramp starts from 0.
  - A target switch to another object at almost the same distance (within the law's TARGET_JUMP allowance) keeps the lead-speed
    history of the lead-acceleration term, as the reference does.
  - After a stall of the car process of 0.25 s or more, the selector's in-path and out-of-path wait times (T_IN, T_OUT) are
    met in the first radar cycle after it (they count CAN time).
"""
import dataclasses
import math

from opendbc.car import structs
from opendbc.car.carlog import carlog
from opendbc.car.hyundai.values import HyundaiFlags
from opendbc.sunnypilot.car.hyundai.lead_data_ext import CanFdLeadData, CanLeadData, LeadData
from opendbc.sunnypilot.car.hyundai.longitudinal.controller import LongitudinalState
from opendbc.sunnypilot.car.hyundai.stock_acc import get_live_tune, get_user_settings, stock_like_acc_enabled, stock_like_acc_model
from opendbc.sunnypilot.car.hyundai.stock_acc.fusion import FusedTargetSelector, read_comma_lead
from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import CamFrame, Cruise, Ego, RadarFrame, StockAccInputs
from opendbc.sunnypilot.car.hyundai.stock_acc.law import STOP_D, AccLaw, AccOutput, StockLikeLaw
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, StockAccParams, stock_model_params
from opendbc.sunnypilot.car.hyundai.stock_acc.shaping import ReleaseStart, raw_upper_bound, shape_output
from opendbc.sunnypilot.car.hyundai.stock_acc.side_cars import NO_SIDE_CARS, SideCars, pick_side_cars
from opendbc.sunnypilot.car.hyundai.stock_acc.target import NO_TARGET, StockTargetSelector, Target, TargetSelector
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP


LongCtrlState = structs.CarControl.Actuators.LongControlState


def object_gap(d_rel: float, present: bool) -> int:
  # thresholds of LeadDataCarController._update_object_gap, without its hysteresis (the blended frame does not send it)
  if not present or d_rel == 0:
    return 0
  return 2 if d_rel < 20 else 3 if d_rel < 25 else 4 if d_rel < 30 else 5


class StockLikeAcc:
  def __init__(self, CP, selector: TargetSelector | None = None, law: AccLaw | None = None, params: StockAccParams = DEFAULT_PARAMS):
    """selector, law: None = the stock ones (StockTargetSelector, StockLikeLaw). A failure while building the mode (the
    parsers, the selector, the law, the parameters) is a software fault, not a card crash."""
    self.CP = CP
    self.params = params

    # software fault (exception, non-finite value): latched until card restarts, the frames fall back to today's path
    self.faulted = False
    self.fault_reason = ""
    # input fault (radar without complete cycles while engaged): carState.accFaulted while it lasts
    # and until the inputs were healthy for input_recover_s; the mode keeps sending its own frames
    self.input_fault = False
    self.input_fault_reason = ""
    self._healthy_since = 0  # CAN time since which the inputs are healthy during an input fault, 0 = not healthy
    self._enabled_since = 0  # CAN time openpilot was engaged at, 0 = not engaged
    self.selector_target: Target = NO_TARGET  # the selector's output at the latest radar cycle, held between cycles
    # the comma camera's lead (CarControlSP.leadOne) as the car controller step of the latest card step saw it: a reference only
    # (read in the after-send step, on a radar cycle). Only the fused selector (params.fuse_cameras) reads it; the copy never does.
    self.lead_ref = None
    self.net_bound = math.inf  # item 6: the bound the planner's request gave the latest law step
    self.net_stop = False  # the planner is in its stopping state (and net_stop_hold is on)
    self.urgency_ref = None  # item 8: CarControlSP as the car controller step saw it (a reference only; read in the same step, at the law's 50 Hz)
    self.urgency = 0.0  # item 8: the urgency the latest law step used
    self._urgency_missing = False  # CarControlSP has no urgency field (logged once, then not read again)
    self._net_nan_logged = False
    # the step's inputs kept by update() for update_after_send(): (can packets, CarState, car state of the step)
    self._pending: tuple | None = None
    self.target: Target = NO_TARGET  # the held target: the selector's, or none while the radar is stale (cluster fields)
    # the target the law gets: the held target (raw track values; the law's input stage delays and cuts them like the unit's
    # reported values)
    self.law_target: Target = NO_TARGET
    self.output = AccOutput()  # last shaped output
    self.release_start = ReleaseStart() if params.release_start else None  # the start of aReqValue after an accelerator release
    self.radar_stale = True
    # the cars in the neighbor lanes, display only (param HyundaiClusterSideCars; side_cars.py). None of it reaches the law
    self.side_cars_on = False  # set by the car controller
    self.side_cars: SideCars = NO_SIDE_CARS  # the pick at the latest radar cycle, held between cycles

    self.lead_data: LeadData = self._lead_data(NO_TARGET)
    self.unit_target = False  # item 12: the frames of the latest law step may have the unit's content (_update_unit_target, stock_acc_unit_fields)
    self.unit_off = False  # item 12: during this StopReq the content was today's once: it stays so until StopReq ends
    self.tuning = LongitudinalState()

    self.selector = selector
    self.law = law
    self.inputs: StockAccInputs | None = None
    try:
      if selector is None:
        selector = FusedTargetSelector(params) if params.fuse_cameras else StockTargetSelector()
      self.selector = selector
      self.law = law if law is not None else StockLikeLaw(params)
      self.inputs = StockAccInputs(CP)
    except Exception as e:
      carlog.exception("stock-like cruise: start failed")
      self.latch_fault(f"start: {e!r}")

  # *** fault ***
  def latch_fault(self, reason: str) -> None:
    if not self.faulted:
      self.faulted = True
      self.fault_reason = reason
      carlog.error({"event": "stock-like cruise fault", "reason": reason})

  # *** inputs and target selection (card step, from CarInterface.update_after_send) ***
  @property
  def acc_faulted(self) -> bool:
    """carState.accFaulted from the mode: a software fault (latched) or an input fault (while it lasts)"""
    return self.faulted or self.input_fault

  def queue_inputs(self, can_packets, CS, CS_out) -> None:
    """CarInterface.update(): keep the step's CAN packets and car state for update_after_send(). No parsing, no selector.
    The car state is kept by reference. Until the hook runs, card sets only vCruise, vCruiseCluster, canErrorCounter and cumLagMs
    on it and the car controller does not write to it; Ego reads none of these."""
    if self.faulted:
      self._pending = None
      return
    if self._pending is not None:
      # update_after_send() did not run after the previous update (a caller without the hook): do that step's work now
      self.update_after_send()
    self._pending = (can_packets, CS, CS_out)

  def update_after_send(self) -> None:
    """The work of the step's inputs (parsers, target selector), after card has sent its frames. Never raises."""
    pending, self._pending = self._pending, None
    if pending is None:
      return
    try:
      self.update_inputs(*pending)
    except Exception as e:
      carlog.exception("stock-like cruise: after-send exception")
      self.latch_fault(f"after-send exception: {e!r}")

  def update_inputs(self, can_packets, CS=None, CS_out=None) -> None:
    """CS: the CarState object, CS_out: the car state of this step (CarInterface.update has set CS.out to it already;
    passed on its own for callers that have not)."""
    if self.faulted:
      return
    try:
      self.inputs.update(can_packets)
    except Exception as e:
      carlog.exception("stock-like cruise: input parser exception")
      self.latch_fault(f"input exception: {e!r}")
      return
    if CS is None or not self.inputs.new_radar_frames:
      return
    try:
      ego = Ego.from_car_state(CS, CS_out)
      for radar in self.inputs.new_radar_frames:  # normally one; two when a card step is late
        self._select(radar, ego)
        if self.faulted:
          break
    except Exception as e:
      carlog.exception("stock-like cruise: target selector exception")
      self.latch_fault(f"selector exception: {e!r}")
    if self.side_cars_on and not self.faulted:
      self._pick_side_cars(self.inputs.new_radar_frames[-1], ego)

  def _pick_side_cars(self, radar: RadarFrame, ego: Ego) -> None:
    """Display only: an exception here switches the side cars off for this drive, it is no fault of the cruise."""
    try:
      base = getattr(self.selector, "base", self.selector)  # Stock+Model's fused selector holds the stock one in base
      self.side_cars = pick_side_cars(radar, base.yaw_f / max(ego.v_ego, 1.0))
    except Exception:
      carlog.exception("stock-like cruise: side cars exception, side cars off")
      self.side_cars_on = False
      self.side_cars = NO_SIDE_CARS

  def _select(self, radar: RadarFrame, ego: Ego) -> None:
    # once per complete radar cycle (of a CAN backlog of many cycles in one step, the newest RADAR_SNAPSHOTS_PER_UPDATE)
    # (the selectors do not read the cruise state)
    cam = self.inputs.camera_frame
    if cam.age_s > self.params.camera_stale_s:
      cam = CamFrame()  # no camera confirmation from a stale object list
    if isinstance(self.selector, FusedTargetSelector):
      self.selector.comma_lead = read_comma_lead(self.lead_ref)
    target = self.selector.update(radar.t_nanos * 1e-9, radar, cam, ego, Cruise())
    if not (math.isfinite(target.d_rel) and math.isfinite(target.v_rel)):
      self.latch_fault(f"target not finite: {target}")
      return
    self.selector_target = target

  # *** control step (car controller) ***
  def step(self, CC, CS, run_law: bool) -> None:
    if self.faulted:
      return
    try:
      self._step(CC, CS, run_law)
    except Exception as e:
      carlog.exception("stock-like cruise: exception")
      self.latch_fault(f"exception: {e!r}")

  def _step(self, CC, CS, run_law: bool) -> None:
    p = self.params
    t_nanos = self.inputs.t_nanos
    t = t_nanos * 1e-9
    radar: RadarFrame = self.inputs.radar_frame

    self._update_input_fault(t_nanos, radar, bool(CC.enabled))
    self.radar_stale = radar.health_age_s > p.radar_stale_s

    ego = Ego.from_car_state(CS)
    cruise = Cruise.from_car_control(CC, CS)

    target = NO_TARGET if self.radar_stale else self.selector_target
    if target != self.target:
      self.target = target
      self.lead_data = self._lead_data(target)

    if run_law:
      self.law_target = self.target  # no target while the radar is stale
      raw_upper = raw_upper_bound(p, radar_stale=self.radar_stale, force_decel=bool(CC.driverMonitoringEscalation),
                                  planner_accel=float(CC.actuators.accel))
      if p.net_mode:
        # item 6: the law gets the planner's stopping state and its request as a bound (its second model is the tuned law without the item)
        net_bound = max(self._planner_bound(CC), p.accel_min)
        self.urgency = self._read_urgency() if p.urgent else 0.0  # item 8 (the tune's "urgent": false turns it off)
        go = {}
        if p.copy_go:
          go["go_allowed"] = not (CC.driverMonitoringEscalation or self.radar_stale or self.input_fault)
        out = self.law.update(t, self.law_target, ego, cruise, raw_upper, net_stop=self.net_stop, net_bound=net_bound, urgency=self.urgency, **go)
      else:
        out = self.law.update(t, self.law_target, ego, cruise, raw_upper)
      if self.release_start is not None:
        out = self.release_start.update(out, enabled=bool(CC.enabled), long_active=bool(CC.longActive), gas_pressed=bool(CS.out.gasPressed),
                                        a_ego=ego.a_ego, v_ego=ego.v_ego)
      shaped, reset_ramp = shape_output(out, p, long_active=bool(CC.longActive), gas_pressed=bool(CS.out.gasPressed))
      if reset_ramp:
        self.law.reset()
      self.output = shaped
      self._update_unit_target(shaped.stop_req or self.law.no_hold)
      self.tuning = LongitudinalState(desired_accel=shaped.a_req_raw, actual_accel=shaped.a_req_value, accel_last=shaped.a_req_value,
                                      jerk_upper=shaped.jerk_upper, jerk_lower=shaped.jerk_lower,
                                      comfort_band_upper=shaped.comfort_upper, comfort_band_lower=shaped.comfort_lower,
                                      stopping=shaped.stop_req)

  def _update_unit_target(self, stop: bool) -> None:
    """item 12, after every law step (the step that sends 0x421 and 0x389): may the frames have the unit's content (unit_389, unit_421_398)? Only with a
    target. stop: StopReq is sent, or the law brakes in its place (hold_watch). Then the target must also be nearer than STOP_D, because the unit never
    sends StopReq with a far object or none. Once this is not true during a StopReq, the content stays today's until StopReq ends: the content never
    changes to the unit's while the car is held."""
    lead = self.lead_data
    self.unit_off = stop and (self.unit_off or not lead.lead_visible or not lead.lead_distance < STOP_D)
    self.unit_target = lead.lead_visible and not self.unit_off

  def _read_urgency(self) -> float:
    """Item 8: CarControlSP.urgency of this step, clipped to [0, 1]; 0 for anything else (no CarControlSP, no such field, not finite). Never raises."""
    if self._urgency_missing or self.urgency_ref is None:
      return 0.0
    try:
      u = float(self.urgency_ref.urgency)
    except AttributeError:
      self._urgency_missing = True
      carlog.error({"event": "stock-like cruise urgency field missing"})
      return 0.0
    except Exception:
      return 0.0
    return min(u, 1.0) if u > 0.0 else 0.0  # (NaN is not above 0)

  def _planner_bound(self, CC) -> float:
    """Item 6 (net_mode), at every law step: the bound on aReqRaw from the planner's request (math.inf = none), and self.net_stop."""
    p = self.params
    a_net = float(CC.actuators.accel)
    self.net_stop = False
    if not math.isfinite(a_net):  # no bound, no stop hold (once in the log)
      if not self._net_nan_logged:
        self._net_nan_logged = True
        carlog.error({"event": "stock-like cruise net command not finite", "a_net": a_net})
      self.net_bound = math.inf
      return math.inf
    if p.net_stop_hold and bool(CC.longActive) and CC.actuators.longControlState == LongCtrlState.stopping:
      self.net_stop = True
    self.net_bound = a_net  # the plain minimum
    return a_net

  def _update_input_fault(self, t_nanos: int, radar: RadarFrame, engaged: bool) -> None:
    p = self.params
    if not engaged:
      self._enabled_since = 0
    elif self._enabled_since == 0:
      self._enabled_since = t_nanos
    # the radar age is armed by the first complete cycle of the drive; before it, only engaged time counts
    if radar.cycles == 0:
      radar_bad = engaged and (t_nanos - self._enabled_since) * 1e-9 > p.radar_fault_s
      reason = f"radar: no complete track cycle in {p.radar_fault_s} s of engagement"
    else:
      radar_bad = engaged and radar.health_age_s > p.radar_fault_s
      if radar.frames_age_s > radar.age_s:
        reason = f"radar: frame 0x{radar.oldest_frame:x} without a valid arrival for {radar.frames_age_s:.2f} s"
      else:
        reason = f"radar: no complete track cycle for {radar.age_s:.2f} s"
    if radar_bad:
      if not self.input_fault:
        self.input_fault_reason = reason
        carlog.error({"event": "stock-like cruise input fault", "reason": self.input_fault_reason})
      self.input_fault = True
      self._healthy_since = 0
      return
    if not self.input_fault:
      return
    healthy = radar.cycles > 0 and radar.health_age_s <= p.radar_stale_s
    if not healthy:
      self._healthy_since = 0
    elif self._healthy_since == 0:
      self._healthy_since = t_nanos
    elif (t_nanos - self._healthy_since) * 1e-9 >= p.input_recover_s:
      self.input_fault = False
      carlog.error({"event": "stock-like cruise input fault cleared", "reason": self.input_fault_reason})
      self.input_fault_reason = ""
      self._healthy_since = 0

  def _lead_data(self, target: Target) -> LeadData:
    lead_cls = CanFdLeadData if self.CP.flags & HyundaiFlags.CANFD else CanLeadData
    return lead_cls(object_gap(target.d_rel, target.present), target.d_rel, target.v_rel, target.present)


class StockLikeAccCarController:
  """Mix-in of the Hyundai CarController. With the flag off, every method returns today's values."""

  def __init__(self, CP, CP_SP):
    self.stock_acc: StockLikeAcc | None = None
    if stock_like_acc_enabled(CP, CP_SP):
      # Stock Copy (frozen) runs DEFAULT_PARAMS; Stock+Model (the tuned controller) runs TUNED_PARAMS with the live tuning
      # (HyundaiStockAccTune) and the user settings (stock_model_params),
      # and the plain minimum of its own request and the planner's request (in this mode the planner's
      # request is the cruise law, lowered by the driving model's request only while the planner's model gate is open, see
      # longitudinal_planner.py). One target selector and one law per card start (the law keeps the gap-level changes of the drive)
      model = stock_like_acc_model(CP, CP_SP)
      params = DEFAULT_PARAMS
      if model:
        params = stock_model_params(get_live_tune(), get_user_settings())  # (never raises; the planner uses the same function)
      # for the side-by-side comparison of drives: the set of the controller that runs, in the log of this start
      carlog.info({"event": "stock-like cruise start", "controller": "tuned+model" if model else "copy",
                   "params": dataclasses.asdict(params)})
      self.stock_acc = StockLikeAcc(CP, params=params)
    # the cars in the neighbor lanes for the cluster (param HyundaiClusterSideCars), only with the stock-like cruise
    self.side_cars_flag = self.stock_acc is not None and bool(CP_SP.flags & HyundaiFlagsSP.CLUSTER_SIDE_CARS)
    self.side_cars_bit_19 = self.side_cars_flag and bool(CP_SP.flags & HyundaiFlagsSP.CLUSTER_SIDE_CARS_BIT_19)
    if self.side_cars_flag:
      self.stock_acc.side_cars_on = True

  def update_stock_acc(self, CC, CS, CC_SP=None) -> None:
    """Every car controller frame (100 Hz), after the lead data and the tuning state are updated. The law runs on
    the frames that send the cruise frame (50 Hz). CC_SP: CarControlSP (only Stock+Model reads its urgency)."""
    acc = self.stock_acc
    if acc is not None:
      if acc.params.urgent:
        acc.urgency_ref = CC_SP
      if acc.params.fuse_cameras:
        acc.lead_ref = self.lead_one  # the comma camera's lead: stored here, read after sendcan by the fused selector
      acc.step(CC, CS, run_law=self.frame % 2 == 0)

  def stock_acc_frame_data(self) -> tuple[LeadData, LongitudinalState, int | None, float | None]:
    """(lead_data, tuning, ObjStatus, ACC_ObjDist_Ref) for the blended cruise frame; None = today's field. The lead data is
    the selector's with cluster_from_selector (on), else today's."""
    acc = self.stock_acc
    if acc is not None and not acc.faulted:
      out = acc.output
      return (acc.lead_data if acc.params.cluster_from_selector else self.lead_data), acc.tuning, out.status, out.ref_distance
    return self.lead_data, self.tuning, None, None

  def stock_acc_unit_fields(self) -> tuple[bool, bool]:
    """item 12, (unit_389, unit_421_398): the fields of these frames are encoded as the car's own unit encodes them (hyundaican.py,
    hyundaicanfd.py). False, False = today's bytes: the mode or the switches are off, the mode is faulted, or there is no target (during
    StopReq: no near one, _update_unit_target). The unit's content without an object together with StopReq loses the car's hold (route 0000024f). The
    condition is the same for all three frames and is set in the step that sends 0x421 and 0x389 (50 Hz), so a 0x398 sent in between agrees with the last
    pair."""
    acc = self.stock_acc
    if acc is None or acc.faulted or not acc.unit_target:
      return False, False
    return acc.params.unit_389, acc.params.unit_421_398

  def stock_acc_distance_bar(self, hud_control) -> int:
    """The following-distance bar that both frames of the blended cars carry: SCC12 TauGapSet (the car's own bar + 5) and the gap field of the
    emulated radar's 0x398 frame (the car's own 0x45 | bar << 3: 0x4d 0x55 0x5d 0x65), so that the pair is always (n, n + 5) as in the car's own frames.
    Bars 1-3 as sent. Bar 4 only while the stock-like cruise drives (controlsd sends bar 4 only then, and not while the mode is faulted): else 3.
    A level outside 1-4 (not expected: openpilot sends 1-4) is returned as it is."""
    bar = hud_control.leadDistanceBars
    if bar == 4:
      acc = self.stock_acc
      if acc is None or acc.faulted:
        return 3
    return bar

  def stock_acc_side_cars(self, CS) -> SideCars | None:
    """The content of the side frames 0x399 / 0x39a, display only. None = the feature is off: today's frames. The car's own unit fills the
    slots with the cruise main switch on, engaged or not. Main off, a stale or faulted radar or a faulted mode: no cars, bit 19 clear."""
    if not self.side_cars_flag:
      return None
    acc = self.stock_acc
    if acc.acc_faulted or acc.radar_stale or not getattr(CS, "main_cruise_enabled", False):
      return NO_SIDE_CARS
    return SideCars(acc.side_cars.left, acc.side_cars.right, self.side_cars_bit_19)

  def stock_acc_reported_accel(self) -> float:
    """The acceleration reported in carOutput: the aReqValue sent."""
    acc = self.stock_acc
    if acc is not None and not acc.faulted:
      return acc.tuning.actual_accel
    return self.tuning.actual_accel


def update_stock_like_acc_inputs(CC, can_packets, CS_out, CS=None) -> None:
  """Hook of the Hyundai CarInterface.update(): keeps the step's inputs for update_stock_like_acc_after_send (the parsers and
  the target selector are not run here: card has not published carState nor sent its frames yet) and reports a latched
  fault in CarState (the fault state as the latest after-send hook and car controller step left it)."""
  stock_acc = getattr(CC, "stock_acc", None)
  if stock_acc is None:
    return
  stock_acc.queue_inputs(can_packets, CS, CS_out)
  if stock_acc.acc_faulted:
    CS_out.accFaulted = True


def update_stock_like_acc_after_send(CC) -> None:
  """Hook of the Hyundai CarInterface.update_after_send(), called by card every step after sendcan: feeds the mode's parsers
  with the step's CAN packets and runs the target selector on a new radar cycle. Never raises."""
  stock_acc = getattr(CC, "stock_acc", None)
  if stock_acc is None:
    return
  stock_acc.update_after_send()
