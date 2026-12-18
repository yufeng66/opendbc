"""
Target selection of the stock-like cruise: which radar track or camera object the car follows.

The real selector (identified from logs) replaces PlaceholderTargetSelector. It is called once per card step.
"""
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum

from opendbc.sunnypilot.car.hyundai.lead_data_ext import LeadData
from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import CamFrame, Cruise, Ego, RadarFrame


class TargetSource(IntEnum):
  NONE = 0
  RADAR = 1
  CAMERA = 2


@dataclass(frozen=True, slots=True)
class Target:
  present: bool = False  # the car follows this target and the cluster shows a lead
  source: TargetSource = TargetSource.NONE
  track_id: int = -1  # radar slot (0-31) or camera slot (0-3), -1 = none
  d_rel: float = 0.0  # m, sent as the cluster's object distance
  v_rel: float = 0.0  # m/s, sent as the cluster's object relative speed


NO_TARGET = Target()


class TargetSelector(ABC):
  @abstractmethod
  def update(self, t: float, radar: RadarFrame, cam_objects: CamFrame, ego: Ego, cruise: Cruise) -> Target:
    """t: CAN time in s. Returns the target to follow, or a Target with present=False."""

  def reset(self) -> None:
    """Clear internal state (optional)."""


class PlaceholderTargetSelector(TargetSelector):
  """Behaviour-neutral stand-in: returns what today's path sends (the lead_data of the car controller), so the
  scaffold sends the same frames as the path without the mode. d_rel and v_rel follow today's values even while
  present is False (today's lead flag has a hysteresis, its distance has none)."""

  def __init__(self, reference: Callable[[], LeadData]):
    self.reference = reference

  def update(self, t: float, radar: RadarFrame, cam_objects: CamFrame, ego: Ego, cruise: Cruise) -> Target:
    lead = self.reference()
    return Target(present=bool(lead.lead_visible), source=TargetSource.NONE, track_id=-1,
                  d_rel=lead.lead_distance, v_rel=lead.lead_rel_speed)
