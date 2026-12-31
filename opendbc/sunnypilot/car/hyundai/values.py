"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

from enum import IntFlag


class RadarType:
  OFF = 0
  LEAD_ONLY = 1
  FULL_RADAR = 2


class HyundaiSafetyFlagsSP:
  DEFAULT = 0
  ESCC = 1
  LONG_MAIN_CRUISE_TOGGLEABLE = 2
  HAS_LDA_BUTTON = 4
  NON_SCC = 8
  CCNC = 16
  # fork-only (pal23sp): the cruise buttons act like the car's own cruise under openpilot longitudinal (safety/modes/hyundai_common.h).
  # At every sync with upstream, check that no upstream flag above has taken this bit; if one has, move this one (C enum too).
  STOCK_CRUISE_BUTTONS = 32


class HyundaiFlagsSP(IntFlag):
  """
    Flags for Hyundai specific quirks within sunnypilot.
  """
  ENHANCED_SCC = 1
  HAS_LFA_BUTTON = 2  # Deprecated in favor of HyundaiFlags.HAS_LDA_BUTTON
  LONGITUDINAL_MAIN_CRUISE_TOGGLEABLE = 2 ** 2
  ENABLE_RADAR_TRACKS_DEPRECATED = 2 ** 3
  LONG_TUNING_DYNAMIC = 2 ** 4
  LONG_TUNING_PREDICTIVE = 2 ** 5
  NON_SCC = 2 ** 6
  NON_SCC_RADAR_FCA = 2 ** 7  # most with FCA come from the camera
  NON_SCC_NO_FCA = 2 ** 8  # not all have FCA
  SPEED_LIMIT_AVAILABLE = 2 ** 9  # platforms with speed limit data available
  HAS_LKAS12 = 2 ** 10
  CCNC = 2 ** 11
  RADAR_LEAD_ONLY = 2 ** 12
  RADAR_FULL_RADAR = 2 ** 13
  # fork-only (pal23sp): a high bit, clear of the flags sunnypilot adds next (CarParamsSP.flags is a UInt32).
  # At every sync with upstream, check that no upstream flag in this class has taken bits 22-30; if one has, move these. Bits 22-30 are all taken.
  STOCK_LIKE_ACC = 2 ** 30  # stock-like cruise: target from the radar + car camera, stock-like law (stock_acc/)
  STOCK_LIKE_ACC_MODEL = 2 ** 28  # with STOCK_LIKE_ACC: Stock+Model, the tuned controller (TUNED_PARAMS + live tuning, never above the
  #                                 planner's request) instead of Stock Copy, the frozen copy
  STOCK_CRUISE_BUTTONS = 2 ** 27  # cruise buttons like the car's own cruise under openpilot longitudinal (param StockCruiseButtons)
  RADAR_RADIUS_SMOOTHING = 2 ** 29  # the path radius sent to the front radar (ADRV_0x51) from a low-passed yaw rate (param HyundaiRadarRadiusSmoothing)
  CLUSTER_SIDE_CARS = 2 ** 26  # the cars in the neighbor lanes in 0x399 / 0x39a for the cluster, display only (param HyundaiClusterSideCars 1 or 2)
  CLUSTER_SIDE_CARS_BIT_19 = 2 ** 25  # with CLUSTER_SIDE_CARS: also bit 19 of 0x399 (param HyundaiClusterSideCars 2)
  ENGINE_RPM = 2 ** 24  # engine speed from EMS_366 in carState.deprecated.engineRpm, display only (param RoundGauges)
  SEND_FCA_IDLE = 2 ** 23  # test: the muted driving unit's idle front collision frame 0x38d on bus 1 (param HyundaiSendFcaIdle)
  SEND_CAMERA_MOTION = 2 ** 22  # test: the motion frame 0x51 also to the front camera on bus 2 (param HyundaiSendCameraMotion)


CAMERA_FAULT_TEST_FLAGS = HyundaiFlagsSP.SEND_FCA_IDLE | HyundaiFlagsSP.SEND_CAMERA_MOTION
