"""
Stock-like cruise for the CAN-FD blended Hyundai Palisade (fork-only, pal23sp).

The mode picks its target from the front radar's tracks and the car camera's object list only, computes the
acceleration request with a stock-like law and fills the cruise frame (SCC11/12/14 on the blended bus) the way the
car's own unit does. It runs inside the Hyundai car controller (card).

Keep this module light: the planner imports it to read the flag.
"""
from opendbc.car.hyundai.values import HyundaiFlags
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP

PARAM_KEY = "HyundaiStockLikeAcc"  # INT: 0 openpilot's own cruise, 1 the frozen copy of the car's cruise, 2 the tuned controller, 3 tuned + model
TUNE_PARAM_KEY = "HyundaiStockAccTune"  # STRING: JSON object with the live tuning of the tuned controller (params.py)

MODE_OFF, MODE_COPY, MODE_TUNED, MODE_MODEL = 0, 1, 2, 3


def stock_like_acc_mode(value) -> int:
  """The mode of the param value (an int; a "1" or "0" stored when the param was a bool reads as 1 and 0; bytes and str are read
  too). Any other value is 0: the car stays on openpilot's own cruise."""
  try:
    mode = int(value)
  except (TypeError, ValueError):
    return MODE_OFF
  return mode if mode in (MODE_COPY, MODE_TUNED, MODE_MODEL) else MODE_OFF


# The JSON text of the live tuning, handed from setup_interfaces to the car controller of the same process (CarParamsSP has no field
# for it). Set only when the mode is MODE_TUNED or MODE_MODEL; the copy never gets it.
_live_tune: str | None = None


def set_live_tune(text) -> None:
  global _live_tune
  _live_tune = text if isinstance(text, (str, bytes)) else None


def get_live_tune():
  return _live_tune


def stock_like_acc_allowed(CP, CP_SP) -> bool:
  """The car conditions under which the param may set the flag: CAN-FD blended car, openpilot longitudinal control,
  no ESCC board, full radar tracks (the RadarTracks param), and the radar's 0x210-0x21F track frames seen in the
  fingerprint (the card's get_params has run detect_radar_tracks before)."""
  if not (CP.brand == "hyundai" and
          bool(CP.flags & HyundaiFlags.CAN_CANFD_BLENDED) and
          bool(CP.openpilotLongitudinalControl) and
          not CP_SP.flags & HyundaiFlagsSP.ENHANCED_SCC and
          bool(CP_SP.flags & HyundaiFlagsSP.RADAR_FULL_RADAR)):
    return False
  # imported here: the planner imports this module to read the flag
  from opendbc.car.hyundai.radar_interface import RADAR_210_21F, get_detected_radar_tracks
  return any(rt.spec is RADAR_210_21F for rt in get_detected_radar_tracks(CP))


def stock_like_acc_enabled(CP, CP_SP) -> bool:
  """True when the flag is set (read once at start; CarParamsSP.flags bits are brand-specific, so check the brand)."""
  return CP.brand == "hyundai" and bool(CP_SP.flags & HyundaiFlagsSP.STOCK_LIKE_ACC)


def stock_like_acc_tuned(CP, CP_SP) -> bool:
  """True when the mode runs the tuned controller (controller 3) instead of the frozen copy (controller 2)."""
  return stock_like_acc_enabled(CP, CP_SP) and bool(CP_SP.flags & HyundaiFlagsSP.STOCK_LIKE_ACC_TUNED)


def stock_like_acc_model(CP, CP_SP) -> bool:
  """True when the mode runs controller 4: controller 3 with the planner's request as the network's value (the planner outputs its cruise
  law alone, or, while its model gate is open, the lower of the cruise law and the driving model's request; the controller takes the plain
  minimum of its own request and that value)."""
  return stock_like_acc_tuned(CP, CP_SP) and bool(CP_SP.flags & HyundaiFlagsSP.STOCK_LIKE_ACC_MODEL)
