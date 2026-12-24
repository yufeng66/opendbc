#!/usr/bin/env python3
from opendbc.can import CANParser
from opendbc.car import Bus, structs
from opendbc.car.carlog import carlog
from opendbc.car.interfaces import RadarInterfaceBase
from opendbc.car.honda.bosch_object_list import BoschObjectList
from opendbc.car.honda.hondacan import CanBus
from opendbc.car.honda.values import DBC, HONDA_BOSCH_OBJECT_LIST_CARS


def _create_nidec_can_parser(car_fingerprint):
  radar_messages = [0x400] + list(range(0x430, 0x43A)) + list(range(0x440, 0x446))
  messages = [(m, 20) for m in radar_messages]
  return CANParser(DBC[car_fingerprint][Bus.radar], messages, 1)


class RadarInterface(RadarInterfaceBase):
  def __init__(self, CP, CP_SP):
    super().__init__(CP, CP_SP)
    self.radar_fault = False
    self.radar_wrong_config = False

    # Bosch: the camera object list on the camera bus, read only (radarUnavailable is cleared only behind the setting
    # HondaCameraObjects). These cars must not get the Nidec parser below.
    self.object_list: BoschObjectList | None = None
    self._object_list_error_frame: int | None = None
    if not CP.radarUnavailable and CP.carFingerprint in HONDA_BOSCH_OBJECT_LIST_CARS:
      self.object_list = BoschObjectList(CanBus(CP).camera)

    # Nidec only. With Bosch radar we're only steering for now, so radard gets no points
    self.rcp = None if CP.radarUnavailable or self.object_list is not None else _create_nidec_can_parser(CP.carFingerprint)
    self.trigger_msg = 0x445

  def update(self, can_strings):
    if self.object_list is None:
      return super().update(can_strings)

    # The list is optional. Read it on every call, but publish at a fixed 20 Hz like the base class, and never set an
    # error flag: a missing, stale or malformed list only removes the points.
    self.frame += 1
    try:
      self.object_list.update(can_strings)
    except Exception:
      # a malformed list must not take card down: drop the points, start over
      if self._object_list_error_frame is None or self.frame - self._object_list_error_frame > 1000:
        carlog.exception("Honda Bosch object list: update failed, points dropped")
        self._object_list_error_frame = self.frame
      self.object_list.reset()
    if self.frame % 5 != 0:
      return None
    ret = structs.RadarData()
    ret.points = self.object_list.points()
    return ret

  def _update(self, rcp, updated_messages):
    ret = structs.RadarData()

    for ii in sorted(updated_messages):
      cpt = rcp.vl[ii]
      if ii == 0x400:
        # check for radar faults
        self.radar_fault = cpt['RADAR_STATE'] != 0x79
        self.radar_wrong_config = cpt['RADAR_STATE'] == 0x69
      elif cpt['LONG_DIST'] < 255:
        if ii not in self.pts or cpt['NEW_TRACK']:
          self.pts[ii] = structs.RadarData.RadarPoint()
          self.pts[ii].trackId = self.track_id
          self.track_id += 1
        self.pts[ii].dRel = cpt['LONG_DIST']  # from front of car
        self.pts[ii].yRel = -cpt['LAT_DIST']  # in car frame's y axis, left is positive
        self.pts[ii].vRel = cpt['REL_SPEED']
      else:
        if ii in self.pts:
          del self.pts[ii]

    if not rcp.can_valid:
      ret.errors.canError = True
    if self.radar_fault:
      ret.errors.radarFault = True
    if self.radar_wrong_config:
      ret.errors.wrongConfig = True

    ret.points = list(self.pts.values())

    return ret
