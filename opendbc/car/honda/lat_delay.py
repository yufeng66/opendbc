"""Extra steering look-ahead by speed for the Honda Accord on the angle-loop EPS firmware.

modeld asks the model for the desired curvature at lateralDelay plus a fixed frame delay ahead. On this EPS the real
curvature trails that point more at low speed than the single learned delay covers, so modeld can raise the delay with
this table (lat_delay_with_extra), behind the param HondaLookAheadTable. It changes nothing but the look-ahead. A car
without a table keeps its look-ahead as is.
"""

import math

from opendbc.car.honda.values import CarControllerParams, HondaFlags

# flag -> (reference delay in s, speed breakpoints in m/s, extra look-ahead in s)
HONDA_LAT_DELAY_EXTRA_BY_FLAG = {
  int(HondaFlags.EPS_ANGLE_LOOP_FW): (CarControllerParams.ANGLE_LOOP_LAT_DELAY_EXTRA_REF,
                                     CarControllerParams.ANGLE_LOOP_LAT_DELAY_EXTRA_BP,
                                     CarControllerParams.ANGLE_LOOP_LAT_DELAY_EXTRA_V),
}


def get_lat_delay_extra(CP):
  """The table (ref, bp, v) for brand "honda" with a flag that has one; None for every other car."""
  if CP.brand != "honda":
    return None
  for flag, table in HONDA_LAT_DELAY_EXTRA_BY_FLAG.items():
    if int(CP.flags) & flag:
      return table
  return None


def lat_delay_extra(v_ego, table) -> float:
  """Extra look-ahead in seconds at speed v_ego (m/s), the table lookup alone; 0.0 without a table. Linear between the
  nodes, the end values outside them. A negative or non-finite speed counts as 0 m/s. The result always lies in
  [0, max(0, max(values))]: a negative table value counts as 0."""
  if table is None:
    return 0.0
  _, bp, v = table
  x = float(v_ego)
  if not math.isfinite(x) or x < 0.0:
    x = 0.0
  # Local interpolation so this module stays importable without numpy on the car-port side.
  if x <= bp[0]:
    y = v[0]
  elif x >= bp[-1]:
    y = v[-1]
  else:
    i = 1
    while bp[i] < x:
      i += 1
    if bp[i] == x:
      y = v[i]
    else:
      y = v[i - 1] + (v[i] - v[i - 1]) * (x - bp[i - 1]) / (bp[i] - bp[i - 1])
  return float(min(max(y, 0.0), max(0.0, max(v))))


def lat_delay_with_extra(lat_delay, v_ego, table):
  """The steering delay modeld looks ahead with; the table is a floor relative to its reference delay ref.

  With extra = lat_delay_extra(v_ego, table) > 0 the result is max(lat_delay, min(lat_delay, ref) + extra): at least
  ref + extra when the delay is at or above ref (a larger delay wins), the delay plus extra when it is below ref. It
  never lowers the delay and never raises it by more than extra. With extra = 0 (no table, or a speed outside the
  table), and with a non-finite delay (NaN, +-inf), lat_delay itself comes back unchanged. A negative delay is
  treated like any delay below ref (plain addition). Never raises for a float delay.
  """
  extra = lat_delay_extra(v_ego, table)
  if not extra > 0.0 or not math.isfinite(lat_delay):
    return lat_delay
  return max(lat_delay, min(lat_delay, table[0]) + extra)
