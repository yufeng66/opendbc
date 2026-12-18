"""
Control law of the stock-like cruise: the cruise frame's acceleration request for a target.

The real law (identified from logs) replaces PlaceholderLaw. It is called at 50 Hz, the rate of the cruise frames.
"""
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

from opendbc.sunnypilot.car.hyundai.longitudinal.controller import LongitudinalState
from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import Cruise, Ego
from opendbc.sunnypilot.car.hyundai.stock_acc.target import Target


@dataclass(frozen=True, slots=True)
class AccOutput:
  a_req_raw: float = 0.0  # m/s^2, the target value (aReqRaw)
  a_req_value: float = 0.0  # m/s^2, the ramped value (aReqValue)
  jerk_upper: float = 0.0  # m/s^3 (JerkUpperLimit)
  jerk_lower: float = 0.0  # m/s^3 (JerkLowerLimit)
  comfort_upper: float = 0.0  # m/s^2 (ComfortBandUpper)
  comfort_lower: float = 0.0  # m/s^2 (ComfortBandLower)
  stop_req: bool = False  # StopReq

  def finite(self) -> bool:
    return all(math.isfinite(v) for v in (self.a_req_raw, self.a_req_value, self.jerk_upper, self.jerk_lower,
                                          self.comfort_upper, self.comfort_lower))


class AccLaw(ABC):
  @abstractmethod
  def update(self, t: float, target: Target, ego: Ego, cruise: Cruise) -> AccOutput:
    """t: CAN time in s. Called at 50 Hz."""

  def reset(self) -> None:
    """Clear the ramp state. Called whenever the request is forced to zero (not longActive, or gas pressed)."""


class PlaceholderLaw(AccLaw):
  """Behaviour-neutral stand-in: returns today's values (the tuning state of the car controller)."""

  def __init__(self, reference: Callable[[], LongitudinalState]):
    self.reference = reference

  def update(self, t: float, target: Target, ego: Ego, cruise: Cruise) -> AccOutput:
    tuning = self.reference()
    return AccOutput(a_req_raw=tuning.desired_accel, a_req_value=tuning.actual_accel, jerk_upper=tuning.jerk_upper,
                     jerk_lower=tuning.jerk_lower, comfort_upper=tuning.comfort_band_upper,
                     comfort_lower=tuning.comfort_band_lower, stop_req=bool(tuning.stopping))
