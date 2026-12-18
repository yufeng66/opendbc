"""
The stock-like cruise mode: inputs -> target selector -> law -> shaping step -> cruise frame fields.

StockLikeAcc runs inside the Hyundai car controller (card). StockLikeAccCarController is the mix-in of the car
controller; update_stock_like_acc_inputs is the hook of the car interface's update().

Fault path: an exception anywhere in the mode, a NaN or inf, or the radar stale for longer than radar_fault_s while
engaged latches a fault. Then the car controller sends today's frames (its own tuning and lead data) and CarState
reports accFaulted, so openpilot disengages with an alert. The latch holds until card restarts.
"""
import math

from opendbc.car.carlog import carlog
from opendbc.car.hyundai.values import HyundaiFlags
from opendbc.sunnypilot.car.hyundai.lead_data_ext import CanFdLeadData, CanLeadData, LeadData
from opendbc.sunnypilot.car.hyundai.longitudinal.controller import LongitudinalState
from opendbc.sunnypilot.car.hyundai.stock_acc import stock_like_acc_enabled
from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import CamFrame, Cruise, Ego, RadarFrame, StockAccInputs
from opendbc.sunnypilot.car.hyundai.stock_acc.law import AccLaw, AccOutput, PlaceholderLaw
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, StockAccParams
from opendbc.sunnypilot.car.hyundai.stock_acc.shaping import shape_output
from opendbc.sunnypilot.car.hyundai.stock_acc.target import NO_TARGET, PlaceholderTargetSelector, Target, TargetSelector


def object_gap(d_rel: float, present: bool) -> int:
  # thresholds of LeadDataCarController._update_object_gap, without its hysteresis (the blended frame does not send it)
  if not present or d_rel == 0:
    return 0
  return 2 if d_rel < 20 else 3 if d_rel < 25 else 4 if d_rel < 30 else 5


class StockLikeAcc:
  def __init__(self, CP, selector: TargetSelector, law: AccLaw, params: StockAccParams = DEFAULT_PARAMS):
    self.CP = CP
    self.params = params
    self.selector = selector
    self.law = law
    self.inputs = StockAccInputs(CP)

    self.faulted = False
    self.fault_reason = ""
    self.target: Target = NO_TARGET
    self.output = AccOutput()  # last shaped output
    self.radar_stale = True
    self._radar_empty_since = 0  # CAN time the radar-empty condition began, 0 = not active

    self.lead_data: LeadData = self._lead_data(NO_TARGET)
    self.tuning = LongitudinalState()

  # *** fault ***
  def latch_fault(self, reason: str) -> None:
    if not self.faulted:
      self.faulted = True
      self.fault_reason = reason
      carlog.error({"event": "stock-like cruise fault", "reason": reason})

  # *** inputs (card step, from CarInterface.update) ***
  def update_inputs(self, can_packets) -> None:
    if self.faulted:
      return
    try:
      self.inputs.update(can_packets)
    except Exception as e:
      carlog.exception("stock-like cruise: input parser exception")
      self.latch_fault(f"input exception: {e!r}")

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
    cam: CamFrame = self.inputs.camera_frame

    if radar.age_s > p.radar_fault_s and CC.enabled:
      self.latch_fault(f"radar: no complete track cycle for {radar.age_s:.2f} s")
      return
    if self._radar_empty_fault(t_nanos, radar, cam, CC.enabled):
      self.latch_fault(f"radar: no valid track for {p.radar_empty_fault_s} s while the camera reports an object ahead")
      return
    self.radar_stale = radar.age_s > p.radar_stale_s

    ego = Ego.from_car_state(CS)
    cruise = Cruise.from_car_control(CC, CS)

    target = self.selector.update(t, radar, cam, ego, cruise)
    if self.radar_stale:
      target = NO_TARGET
    if not (math.isfinite(target.d_rel) and math.isfinite(target.v_rel)):
      self.latch_fault(f"target not finite: {target}")
      return
    if target != self.target:
      self.target = target
      self.lead_data = self._lead_data(target)

    if run_law:
      out = self.law.update(t, target, ego, cruise)
      shaped, reset_ramp = shape_output(out, p, long_active=bool(CC.longActive), gas_pressed=bool(CS.out.gasPressed),
                                        force_decel=bool(CC.driverMonitoringEscalation), planner_accel=float(CC.actuators.accel),
                                        allow_positive=not self.radar_stale)
      if reset_ramp:
        self.law.reset()
      self.output = shaped
      self.tuning = LongitudinalState(desired_accel=shaped.a_req_raw, actual_accel=shaped.a_req_value, accel_last=shaped.a_req_value,
                                      jerk_upper=shaped.jerk_upper, jerk_lower=shaped.jerk_lower,
                                      comfort_band_upper=shaped.comfort_upper, comfort_band_lower=shaped.comfort_lower,
                                      stopping=shaped.stop_req)

  def _radar_empty_fault(self, t_nanos: int, radar: RadarFrame, cam: CamFrame, engaged: bool) -> bool:
    p = self.params
    if p.radar_empty_fault_s is None:
      return False
    radar_alive_empty = radar.age_s <= p.radar_stale_s and radar.n_valid == 0
    cam_ahead = cam.age_s <= p.camera_stale_s and any(
      abs(o.y_rel) <= p.radar_empty_cam_max_lat_m and 0.0 < o.d_rel <= p.radar_empty_cam_max_dist_m for o in cam.objects)
    if not (radar_alive_empty and cam_ahead):
      self._radar_empty_since = 0
      return False
    if self._radar_empty_since == 0:
      self._radar_empty_since = t_nanos
    return engaged and (t_nanos - self._radar_empty_since) * 1e-9 > p.radar_empty_fault_s

  def _lead_data(self, target: Target) -> LeadData:
    lead_cls = CanFdLeadData if self.CP.flags & HyundaiFlags.CANFD else CanLeadData
    return lead_cls(object_gap(target.d_rel, target.present), target.d_rel, target.v_rel, target.present)


class StockLikeAccCarController:
  """Mix-in of the Hyundai CarController. With the flag off, every method returns today's values."""

  def __init__(self, CP, CP_SP):
    self.stock_acc: StockLikeAcc | None = None
    if stock_like_acc_enabled(CP, CP_SP):
      # placeholders: the target and the request are what today's path computes (behaviour-neutral scaffold)
      self.stock_acc = StockLikeAcc(CP, PlaceholderTargetSelector(lambda: self.lead_data), PlaceholderLaw(lambda: self.tuning))

  @property
  def stock_acc_active(self) -> bool:
    return self.stock_acc is not None and not self.stock_acc.faulted

  def update_stock_acc(self, CC, CS) -> None:
    """Every car controller frame (100 Hz), after the lead data and the tuning state are updated. The law runs on
    the frames that send the cruise frame (50 Hz)."""
    if self.stock_acc is not None:
      self.stock_acc.step(CC, CS, run_law=self.frame % 2 == 0)

  def stock_acc_frame_data(self) -> tuple[LeadData, LongitudinalState]:
    """(lead_data, tuning) for the blended cruise frame."""
    acc = self.stock_acc
    if acc is not None and not acc.faulted:
      return acc.lead_data, acc.tuning
    return self.lead_data, self.tuning

  def stock_acc_reported_accel(self) -> float:
    """The acceleration reported in carOutput: the aReqValue sent."""
    acc = self.stock_acc
    if acc is not None and not acc.faulted:
      return acc.tuning.actual_accel
    return self.tuning.actual_accel


def update_stock_like_acc_inputs(CC, can_packets, CS_out) -> None:
  """Hook of the Hyundai CarInterface.update(): feeds the mode's parsers and reports a latched fault in CarState."""
  stock_acc = getattr(CC, "stock_acc", None)
  if stock_acc is None:
    return
  stock_acc.update_inputs(can_packets)
  if stock_acc.faulted:
    CS_out.accFaulted = True
