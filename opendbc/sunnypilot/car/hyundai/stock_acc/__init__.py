"""
Stock-like cruise for the CAN-FD blended Hyundai Palisade (fork-only, pal23sp).

The mode picks its target from the front radar's tracks and the car camera's object list only, computes the
acceleration request with a stock-like law and fills the cruise frame (SCC11/12/14 on the blended bus) the way the
car's own unit does. It runs inside the Hyundai car controller (card).

Keep this module light: the planner imports it to read the flag.
"""
from opendbc.car.hyundai.values import HyundaiFlags
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP

PARAM_KEY = "HyundaiStockLikeAcc"


def stock_like_acc_allowed(CP, CP_SP) -> bool:
  """The car conditions under which the param may set the flag: CAN-FD blended car, openpilot longitudinal control,
  no ESCC board, full radar tracks."""
  return (CP.brand == "hyundai" and
          bool(CP.flags & HyundaiFlags.CAN_CANFD_BLENDED) and
          bool(CP.openpilotLongitudinalControl) and
          not CP_SP.flags & HyundaiFlagsSP.ENHANCED_SCC and
          bool(CP_SP.flags & HyundaiFlagsSP.RADAR_FULL_RADAR))


def stock_like_acc_enabled(CP, CP_SP) -> bool:
  """True when the flag is set (read once at start; CarParamsSP.flags bits are brand-specific, so check the brand)."""
  return CP.brand == "hyundai" and bool(CP_SP.flags & HyundaiFlagsSP.STOCK_LIKE_ACC)
