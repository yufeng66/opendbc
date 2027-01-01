"""
Stock-like cruise for the CAN-FD blended Hyundai Palisade (fork-only, pal23sp).

Stock Copy picks its target from the front radar's tracks, confirmed by the car camera's object list; Stock+Model also follows a lead that the
comma camera or the car camera shows and never asks for more than openpilot's planner. The mode computes the acceleration request with a stock-like
law and fills the cruise frame (SCC11/12/14 on the blended bus) the way the
car's own unit does. It runs inside the Hyundai car controller (card).

Keep this module light: the planner imports it to read the flag.
"""
from opendbc.car.hyundai.values import HyundaiFlags
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP

# INT: 0 openpilot's own cruise, 1 Stock Copy (the frozen copy of the car's cruise), 3 Stock+Model (the tuned controller); 2 is retired
PARAM_KEY = "HyundaiStockLikeAcc"
TUNE_PARAM_KEY = "HyundaiStockAccTune"  # STRING: JSON object with the live tuning of the tuned controller (params.py)
# the keys of the live tune that also have a user setting: key -> its param (BOOL). Stock+Model only, read where the live tune is read. Which one counts:
# params.py user_settings() and the functions that take its result
USER_SETTING_PARAMS = {
  "copy_go": "HyundaiStockAccCopyGo",  # the car controller and the planner
  "plan_drop_curve": "HyundaiStockAccCurveSlowdown",  # the planner
}

MODE_OFF, MODE_COPY, MODE_MODEL = 0, 1, 3  # value 2 is retired: a stored 2 reads as MODE_OFF


def stock_like_acc_mode(value) -> int:
  """The mode of the param value (an int; a "1" or "0" stored when the param was a bool reads as 1 and 0; bytes and str are read
  too). Any other value (also the retired 2) is 0: the car stays on openpilot's own cruise."""
  try:
    mode = int(value)
  except (TypeError, ValueError):
    return MODE_OFF
  return mode if mode in (MODE_COPY, MODE_MODEL) else MODE_OFF


# The JSON text of the live tuning and the user settings (params.py user_settings()), handed from setup_interfaces to the car controller of the same
# process (CarParamsSP has no field for them). Set only when the mode is MODE_MODEL; the copy never gets them.
_live_tune: str | None = None
_user_settings: dict[str, bool] = {}


def set_live_tune(text, settings: dict[str, bool] | None = None) -> None:
  global _live_tune, _user_settings
  _live_tune = text if isinstance(text, (str, bytes)) else None
  _user_settings = dict(settings or {})


def get_live_tune():
  return _live_tune


def get_user_settings() -> dict[str, bool]:
  return _user_settings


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


def stock_like_acc_model(CP, CP_SP) -> bool:
  """True when the mode runs Stock+Model, the tuned controller (TUNED_PARAMS + live tuning), instead of Stock Copy, the frozen copy. It takes
  the plain minimum of its own request and the planner's request (the planner outputs its cruise law alone, or, while its model gate is open,
  the lower of the cruise law and the driving model's request)."""
  return stock_like_acc_enabled(CP, CP_SP) and bool(CP_SP.flags & HyundaiFlagsSP.STOCK_LIKE_ACC_MODEL)
