"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import json
import os
import numpy as np
from typing import NamedTuple
from collections.abc import Callable

from opendbc.car import structs
from opendbc.car.can_definitions import CanRecvCallable, CanSendCallable
from opendbc.car.chrysler.values import ChryslerFlags
from opendbc.car.ford.values import FordFlags
from opendbc.car.gm.values import GMFlags
from opendbc.car.honda.values import HondaFlags
from opendbc.car.hyundai.values import CAR as HYUNDAI_CAR, HyundaiFlags
from opendbc.car.subaru.values import SubaruFlags
from opendbc.car.toyota.values import ToyotaFlags, ToyotaSafetyFlags
from opendbc.car.volkswagen.values import VolkswagenFlags
from opendbc.sunnypilot.car.hyundai.enable_radar_tracks import enable_radar_tracks as hyundai_enable_radar_tracks
from opendbc.sunnypilot.car.hyundai.longitudinal.helpers import LongitudinalTuningType
from opendbc.sunnypilot.car.hyundai.stock_acc import MODE_MODEL, PARAM_KEY as HYUNDAI_STOCK_LIKE_ACC_PARAM, \
                                                      TUNE_PARAM_KEY as HYUNDAI_STOCK_ACC_TUNE_PARAM, set_live_tune, stock_like_acc_allowed, \
                                                      stock_like_acc_mode
from opendbc.sunnypilot.car.hyundai.stock_acc.params import user_settings as hyundai_stock_acc_user_settings
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP, HyundaiSafetyFlagsSP, RadarType
from opendbc.sunnypilot.car.rivian.values import RivianFlagsSP
from opendbc.sunnypilot.car.subaru.values_ext import SubaruFlagsSP, SubaruSafetyFlagsSP
from opendbc.sunnypilot.car.tesla.values import MadsScreenButtonType, TeslaFlagsSP, TeslaSafetyFlagsSP
from opendbc.sunnypilot.car.toyota.values import ToyotaFlagsSP, ToyotaSafetyFlagsSP


class LatControlInputs(NamedTuple):
  lateral_acceleration: float
  roll_compensation: float
  vego: float
  aego: float


TorqueFromLateralAccelCallbackTypeTorqueSpace = Callable[[LatControlInputs, structs.CarParams.LateralTorqueTuning, bool], float]


def get_speed_dep_config():
  """Load speed-dependent torque config from toml. Cached after first call."""
  if not hasattr(get_speed_dep_config, '_cache'):
    import os
    import tomllib
    from opendbc.car.common.basedir import BASEDIR
    path = os.path.join(BASEDIR, 'torque_data/speed_dependent.toml')
    with open(path, 'rb') as f:
      get_speed_dep_config._cache = tomllib.load(f)
  return get_speed_dep_config._cache


class CarInterfaceBaseSP:
  @staticmethod
  def torque_from_lateral_accel_linear_in_torque_space(latcontrol_inputs: LatControlInputs, torque_params: structs.CarParams.LateralTorqueTuning,
                                                        gravity_adjusted: bool) -> float:
    # The default is a linear relationship between torque and lateral acceleration (accounting for road roll and steering friction)
    return latcontrol_inputs.lateral_acceleration / float(torque_params.latAccelFactor)

  def torque_from_lateral_accel_in_torque_space(self) -> TorqueFromLateralAccelCallbackTypeTorqueSpace:
    return self.torque_from_lateral_accel_linear_in_torque_space


class NanoFFModel:
  def __init__(self, weights_loc: str, platform: str):
    self.weights_loc = weights_loc
    self.platform = platform
    self.load_weights(platform)

  def load_weights(self, platform: str):
    with open(self.weights_loc) as fob:
      self.weights = {k: np.array(v) for k, v in json.load(fob)[platform].items()}

  def relu(self, x: np.ndarray):
    return np.maximum(0.0, x)

  def forward(self, x: np.ndarray):
    assert x.ndim == 1
    x = (x - self.weights['input_norm_mat'][:, 0]) / (self.weights['input_norm_mat'][:, 1] - self.weights['input_norm_mat'][:, 0])
    x = self.relu(np.dot(x, self.weights['w_1']) + self.weights['b_1'])
    x = self.relu(np.dot(x, self.weights['w_2']) + self.weights['b_2'])
    x = self.relu(np.dot(x, self.weights['w_3']) + self.weights['b_3'])
    x = np.dot(x, self.weights['w_4']) + self.weights['b_4']
    return x

  def predict(self, x: list[float], do_sample: bool = False):
    x = self.forward(np.array(x))
    if do_sample:
      pred = np.random.laplace(x[0], np.exp(x[1]) / self.weights['temperature'])
    else:
      pred = x[0]
    pred = pred * (self.weights['output_norm_mat'][1] - self.weights['output_norm_mat'][0]) + self.weights['output_norm_mat'][0]
    return pred


# upstream detects BSM per brand into each brand's HAS_BSM flag
BSM_FLAGS = {
  "chrysler": ChryslerFlags.HAS_BSM,
  "ford": FordFlags.HAS_BSM,
  "gm": GMFlags.HAS_BSM,
  "honda": HondaFlags.HAS_BSM,
  "hyundai": HyundaiFlags.HAS_BSM,
  "subaru": SubaruFlags.HAS_BSM,
  "toyota": ToyotaFlags.HAS_BSM,
  "volkswagen": VolkswagenFlags.HAS_BSM,
}


def has_bsm(CP: structs.CarParams, CP_SP: structs.CarParamsSP | None) -> bool:
  if CP.brand == "tesla":
    return True
  if CP.brand == "rivian":
    return CP_SP is not None and bool(CP_SP.flags & RivianFlagsSP.LONGITUDINAL_HARNESS_UPGRADE)
  if CP.brand == "toyota" and CP_SP is not None and bool(CP_SP.flags & ToyotaFlagsSP.ENHANCED_BSM):
    return True
  return CP.brand in BSM_FLAGS and bool(CP.flags & BSM_FLAGS[CP.brand])


def setup_interfaces(CI, CP: structs.CarParams, CP_SP: structs.CarParamsSP,
                     params_list: list[dict[str, str]] | None = None,
                     can_recv: CanRecvCallable | None = None, can_send: CanSendCallable | None = None) -> None:
  if params_list is None:
    params_list = []

  params_dict = {k: v for param in params_list for k, v in param.items()}

  _initialize_custom_longitudinal_tuning(CI, CP, CP_SP, params_dict)
  _initialize_radar(CP, CP_SP, params_dict)
  _initialize_hyundai_stock_like_acc(CP, CP_SP, params_dict)
  _initialize_hyundai_stock_cruise_buttons(CP, CP_SP, params_dict)
  _initialize_hyundai_radar_radius_smoothing(CP, CP_SP, params_dict)
  _initialize_hyundai_cluster_side_cars(CP, CP_SP, params_dict)
  _initialize_hyundai_engine_rpm(CP, CP_SP, params_dict)
  _initialize_hyundai_camera_fault_test(CP, CP_SP, params_dict)
  _initialize_coop_steering(CP, CP_SP, params_dict)
  _initialize_tesla_mads_screen_button(CP, CP_SP, params_dict)
  _initialize_radar_tracks(CP, CP_SP, can_recv, can_send)
  _initialize_stop_and_go(CP, CP_SP, params_dict)
  _initialize_toyota(CP, CP_SP, params_dict)


def _initialize_custom_longitudinal_tuning(CI, CP: structs.CarParams, CP_SP: structs.CarParamsSP,
                                           params_dict: dict[str, str]) -> None:

  # Hyundai Custom Longitudinal Tuning
  if CP.brand == 'hyundai':
    hyundai_longitudinal_tuning = int(params_dict.get("HyundaiLongitudinalTuning", 0))
    if hyundai_longitudinal_tuning == LongitudinalTuningType.DYNAMIC:
      CP_SP.flags |= HyundaiFlagsSP.LONG_TUNING_DYNAMIC.value
    if hyundai_longitudinal_tuning == LongitudinalTuningType.PREDICTIVE:
      CP_SP.flags |= HyundaiFlagsSP.LONG_TUNING_PREDICTIVE.value

  _ = CI.get_longitudinal_tuning_sp(CP, CP_SP)


def _initialize_radar(CP: structs.CarParams, CP_SP: structs.CarParamsSP, params_dict: dict[str, str]) -> None:
  if CP.brand == 'hyundai':
    radar_mode = int(params_dict.get("RadarTracks", RadarType.OFF))
    if radar_mode == RadarType.LEAD_ONLY:
      CP_SP.flags |= HyundaiFlagsSP.RADAR_LEAD_ONLY.value
    if radar_mode == RadarType.FULL_RADAR:
      CP_SP.flags |= HyundaiFlagsSP.RADAR_FULL_RADAR.value


def _initialize_hyundai_stock_like_acc(CP: structs.CarParams, CP_SP: structs.CarParamsSP, params_dict: dict[str, str]) -> None:
  # after _initialize_radar: needs the radar mode. The param is ignored unless the car meets the conditions.
  # 0 = off, 1 = Stock Copy (the frozen copy of the car's cruise), 3 = Stock+Model (the tuned controller, never above the planner's
  # request) (a "1" stored as a bool reads as 1; the retired value 2 reads as 0).
  if CP.brand == 'hyundai':
    mode = stock_like_acc_mode(params_dict.get(HYUNDAI_STOCK_LIKE_ACC_PARAM, 0))
    set_live_tune(None)
    if mode and stock_like_acc_allowed(CP, CP_SP):
      CP_SP.flags |= HyundaiFlagsSP.STOCK_LIKE_ACC.value
      if mode == MODE_MODEL:
        CP_SP.flags |= HyundaiFlagsSP.STOCK_LIKE_ACC_MODEL.value
        # only the tuned controller reads the live tuning and the user settings
        set_live_tune(params_dict.get(HYUNDAI_STOCK_ACC_TUNE_PARAM), hyundai_stock_acc_user_settings(params_dict.get))


HYUNDAI_STOCK_CRUISE_BUTTONS_PARAM = "StockCruiseButtons"


def _initialize_hyundai_stock_cruise_buttons(CP: structs.CarParams, CP_SP: structs.CarParamsSP, params_dict: dict[str, str]) -> None:
  # fork (pal23sp): the cruise buttons act like the car's own cruise (main engages at once, pause/resume resumes). Only on the
  # CAN/CAN FD blended car under openpilot longitudinal: sets the flag for openpilot and the bit for the panda safety together.
  try:
    on = int(params_dict.get(HYUNDAI_STOCK_CRUISE_BUTTONS_PARAM, 0)) == 1  # a bool, or "1" / b"1"
  except (TypeError, ValueError):
    on = False
  if on and CP.brand == 'hyundai' and CP.openpilotLongitudinalControl and CP.flags & HyundaiFlags.CAN_CANFD_BLENDED:
    CP_SP.flags |= HyundaiFlagsSP.STOCK_CRUISE_BUTTONS.value
    CP_SP.safetyParam |= HyundaiSafetyFlagsSP.STOCK_CRUISE_BUTTONS


HYUNDAI_RADAR_RADIUS_SMOOTHING_PARAM = "HyundaiRadarRadiusSmoothing"


def _initialize_hyundai_radar_radius_smoothing(CP: structs.CarParams, CP_SP: structs.CarParamsSP, params_dict: dict[str, str]) -> None:
  # fork (pal23sp): the path radius openpilot sends to the front radar (ADRV_0x51) comes from a low-passed yaw rate, as the car's own
  # unit does it. Only on the CAN/CAN FD blended car under openpilot longitudinal. Off = from the raw yaw rate.
  try:
    on = int(params_dict.get(HYUNDAI_RADAR_RADIUS_SMOOTHING_PARAM, 0)) == 1  # a bool, or "1" / b"1"
  except (TypeError, ValueError):
    on = False
  if on and CP.brand == 'hyundai' and CP.openpilotLongitudinalControl and CP.flags & HyundaiFlags.CAN_CANFD_BLENDED:
    CP_SP.flags |= HyundaiFlagsSP.RADAR_RADIUS_SMOOTHING.value


HYUNDAI_CLUSTER_SIDE_CARS_PARAM = "HyundaiClusterSideCars"


def _initialize_hyundai_cluster_side_cars(CP: structs.CarParams, CP_SP: structs.CarParamsSP, params_dict: dict[str, str]) -> None:
  # fork (pal23sp), after _initialize_hyundai_stock_like_acc: the cars in the neighbor lanes in the frames 0x399 / 0x39a for the cluster, display
  # only. 0 = off (the empty frames), 1 = on, 2 = on with bit 19 of 0x399 set. Only with the stock-like cruise (its flag implies the CAN/CAN FD
  # blended car, openpilot longitudinal and the radar's tracks).
  try:
    value = int(params_dict.get(HYUNDAI_CLUSTER_SIDE_CARS_PARAM, 0))
  except (TypeError, ValueError):
    value = 0
  if value in (1, 2) and CP.brand == 'hyundai' and CP_SP.flags & HyundaiFlagsSP.STOCK_LIKE_ACC:
    CP_SP.flags |= HyundaiFlagsSP.CLUSTER_SIDE_CARS.value
    if value == 2:
      CP_SP.flags |= HyundaiFlagsSP.CLUSTER_SIDE_CARS_BIT_19.value


ROUND_GAUGES_PARAM = "RoundGauges"


def _initialize_hyundai_engine_rpm(CP: structs.CarParams, CP_SP: structs.CarParamsSP, params_dict: dict[str, str]) -> None:
  # fork (pal23sp): the engine speed for the round gauges on the driving screen, display only. Only on the platform whose logs prove the message.
  try:
    on = int(params_dict.get(ROUND_GAUGES_PARAM, 0)) == 1  # a bool, or "1" / b"1"
  except (TypeError, ValueError):
    on = False
  if on and CP.carFingerprint == HYUNDAI_CAR.HYUNDAI_PALISADE_2023:
    CP_SP.flags |= HyundaiFlagsSP.ENGINE_RPM.value


HYUNDAI_CAMERA_FAULT_TEST_PARAMS = {
  "HyundaiSendFcaIdle": HyundaiFlagsSP.SEND_FCA_IDLE,
  "HyundaiSendCameraMotion": HyundaiFlagsSP.SEND_CAMERA_MOTION,
}


def _initialize_hyundai_camera_fault_test(CP: structs.CarParams, CP_SP: structs.CarParamsSP, params_dict: dict[str, str]) -> None:
  # fork (pal23sp), test: the front camera goes into a fault state 0.5 s after openpilot mutes the driving unit. Two frames of that unit no longer
  # reach the camera then: 0x38d on bus 1 and 0x51 on bus 2. Each param makes openpilot send one of them. A missing param is off. Independent of each
  # other. Only on the CAN/CAN FD blended car under openpilot longitudinal: otherwise the unit is alive and sends them itself.
  for param, flag in HYUNDAI_CAMERA_FAULT_TEST_PARAMS.items():
    try:
      on = int(params_dict.get(param, 0)) == 1  # a bool, or "1" / b"1"
    except (TypeError, ValueError):
      on = False
    if on and CP.brand == 'hyundai' and CP.openpilotLongitudinalControl and CP.flags & HyundaiFlags.CAN_CANFD_BLENDED:
      CP_SP.flags |= flag.value


def _initialize_coop_steering(CP: structs.CarParams, CP_SP: structs.CarParamsSP,
                              params_dict: dict[str, str]) -> None:
  if CP.brand == 'tesla':
    coop_steering = int(params_dict.get("TeslaCoopSteering", 0)) == 1
    if coop_steering:
      CP_SP.flags |= TeslaFlagsSP.COOP_STEERING.value


def _initialize_tesla_mads_screen_button(CP: structs.CarParams, CP_SP: structs.CarParamsSP,
                                         params_dict: dict[str, str]) -> None:
  if CP.brand == 'tesla' and CP_SP.flags & TeslaFlagsSP.HAS_VEHICLE_BUS:
    selection = int(params_dict.get("TeslaMadsScreenButton", MadsScreenButtonType.OFF))
    if selection == MadsScreenButtonType.THREE_FINGER:
      CP_SP.flags |= TeslaFlagsSP.MADS_SCREEN_BUTTON_3_FINGER.value
      CP_SP.safetyParam |= TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_3_FINGER
    elif selection == MadsScreenButtonType.FOUR_FINGER:
      CP_SP.flags |= TeslaFlagsSP.MADS_SCREEN_BUTTON_4_FINGER.value
      CP_SP.safetyParam |= TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_4_FINGER
    elif selection == MadsScreenButtonType.FIVE_FINGER:
      CP_SP.flags |= TeslaFlagsSP.MADS_SCREEN_BUTTON_5_FINGER.value
      CP_SP.safetyParam |= TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_5_FINGER


def _initialize_radar_tracks(CP: structs.CarParams, CP_SP: structs.CarParamsSP,
                             can_recv: CanRecvCallable | None = None, can_send: CanSendCallable | None = None) -> None:
  if can_recv is None or can_send is None or os.environ.get("REPLAY"):
    return

  if CP.brand == 'hyundai':
    if CP.flags & HyundaiFlags.MANDO_RADAR and (CP.radarUnavailable or CP_SP.flags & HyundaiFlagsSP.ENHANCED_SCC):
      tracks_enabled = hyundai_enable_radar_tracks(can_recv, can_send, bus=0, addr=0x7d0)
      CP.radarUnavailable = not tracks_enabled


def _initialize_stop_and_go(CP: structs.CarParams, CP_SP: structs.CarParamsSP, params_dict: dict[str, str]) -> None:
  if CP.brand == 'subaru' and not CP.flags & (SubaruFlags.GLOBAL_GEN2 | SubaruFlags.HYBRID):
    stop_and_go = int(params_dict.get("SubaruStopAndGo", 0)) == 1
    stop_and_go_manual_parking_brake = int(params_dict.get("SubaruStopAndGoManualParkingBrake", 0)) == 1

    if stop_and_go:
      CP_SP.flags |= SubaruFlagsSP.STOP_AND_GO.value
    if stop_and_go_manual_parking_brake:
      CP_SP.flags |= SubaruFlagsSP.STOP_AND_GO_MANUAL_PARKING_BRAKE.value
    if stop_and_go or stop_and_go_manual_parking_brake:
      CP_SP.safetyParam |= SubaruSafetyFlagsSP.STOP_AND_GO


def _initialize_toyota(CP: structs.CarParams, CP_SP: structs.CarParamsSP, params_dict: dict[str, str]) -> None:
  if CP.brand == 'toyota':
    toyota_stock_long = int(params_dict.get("ToyotaEnforceStockLongitudinal", 0)) == 1
    toyota_stop_and_go_hack = int(params_dict.get("ToyotaStopAndGoHack", 0)) == 1
    toyota_enhanced_bsm = int(params_dict.get("ToyotaEnhancedBsm", 0)) == 1
    toyota_tss2_smooth = int(params_dict.get("ToyotaTSS2Smooth", 0)) == 1

    if toyota_stock_long:
      CP_SP.flags |= ToyotaFlagsSP.STOCK_LONGITUDINAL.value
      CP.alphaLongitudinalAvailable = False
      CP.openpilotLongitudinalControl = False
      CP.safetyConfigs[0].safetyParam |= ToyotaSafetyFlags.STOCK_LONGITUDINAL.value

    if toyota_stop_and_go_hack and CP.openpilotLongitudinalControl:
      CP_SP.flags |= ToyotaFlagsSP.STOP_AND_GO_HACK.value

    if toyota_enhanced_bsm and not CP.flags & ToyotaFlags.SECOC:
      CP_SP.flags |= ToyotaFlagsSP.ENHANCED_BSM.value
      CP_SP.safetyParam |= ToyotaSafetyFlagsSP.ENHANCED_BSM

    if toyota_tss2_smooth and CP.flags & ToyotaFlags.TSS2 and CP.openpilotLongitudinalControl:
      CP_SP.flags |= ToyotaFlagsSP.TSS2_SMOOTH.value
