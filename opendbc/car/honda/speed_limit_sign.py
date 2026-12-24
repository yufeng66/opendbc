# The speed limit that the stock camera of the 2019 Honda Accord (HONDA_ACCORD, Bosch) recognises (traffic sign
# recognition), for display only.
#
# The camera sends CAMERA_MESSAGES (0x35E, 8 bytes, 10 Hz) on the powertrain bus (CanBus(CP).pt). Byte 2
# (SPEED_LIMIT_SIGN) holds the sign. The Accord's drives showed 0xC3..0xCD = 15..65 mph; the low
# five bits are the limit / 5, and the rest of 0xC1..0xD1 (5..85 mph) follows that rule. The DBC value table lists
# 0x61..0x71 for the same limits (the 2022 Civic coding), which the same rule covers. 0x7D = no sign, 0x7E = camera
# unavailable (community notes).
#
# The value is the number on the sign, read as mph: right for a US car. The camera does not convert units (commaai/opendbc
# PR #946: "the speed limit does not follow units, only the number seen on the sign"), so a car with km/h signs would
# need a unit rule before it can use this.
#
# Raw 0x00: the DBC value table labels it "STOP_SIGN", but the Accord's logs contradict that: all 36 runs of 0x00 are
# 0.2-0.3 s at each sign change and 4.5-4.7 s after the car starts. The tracker holds the last value for at most 0.5 s,
# then clears it; that is safe under either meaning (a stop sign shows no limit after 0.5 s).
#
# The frames are scanned raw, the way AngleLoopMonitor scans its frames: this message is in no CAN parser, so a camera
# that stops sending it can never change canValid. A missing, stale or malformed frame only clears the value.
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.honda.hondacan import honda_checksum

CAMERA_MESSAGES_ADDR = 0x35E

# decode outcomes other than a limit in mph
SIGN_NONE = 0  # no sign, or a value this code does not know
SIGN_HOLD = -1  # 0x00: keep the value shown before, for at most HOLD_NS

HOLD_NS = 500_000_000  # the longest time a 0x00 holds the last limit
TIMEOUT_NS = 500_000_000  # no valid frame for this long: no limit


def decode_speed_limit_sign(raw: int) -> int:
  """SPEED_LIMIT_SIGN byte -> the limit in mph (5..85 by the low-five-bits rule), SIGN_NONE or SIGN_HOLD."""
  if raw == 0x00:
    return SIGN_HOLD
  if (raw & 0xE0) in (0x60, 0xC0) and 1 <= (raw & 0x1F) <= 17:
    return (raw & 0x1F) * 5
  return SIGN_NONE


class SpeedLimitSignTracker:
  """Keeps the current limit from the raw CAN packets of the car interface. Time is the packets' own time."""

  def __init__(self, bus: int):
    self.bus = bus  # the powertrain bus; the panda's echoes of sent frames come back on bus + 128 / + 192
    self.limit_mph = 0
    self.last_nanos: int | None = None
    self.last_valid_nanos: int | None = None
    self.hold_start_nanos: int | None = None

  def update(self, can_packets) -> None:
    # one (nanos, frames) entry instead of a list of them, as test_models.py and panda_runner.py pass it: wrap it, by
    # the same test as CANParser.update
    if can_packets and not isinstance(can_packets[0], list | tuple):
      can_packets = [can_packets]
    bus = self.bus
    for nanos, frames in can_packets:
      self.last_nanos = nanos
      for address, dat, src in frames:
        if address != CAMERA_MESSAGES_ADDR or src != bus:
          continue
        if len(dat) != 8 or honda_checksum(address, None, dat) != (dat[7] & 0xF):
          continue
        self.last_valid_nanos = nanos
        sign = decode_speed_limit_sign(dat[2])
        if sign == SIGN_HOLD:
          if self.hold_start_nanos is None:
            self.hold_start_nanos = nanos
        else:
          self.hold_start_nanos = None
          self.limit_mph = sign

    now = self.last_nanos
    if now is None:
      return
    # time going backwards (one interface fed two logs, for example) counts as a timeout as well
    if self.last_valid_nanos is None or not 0 <= now - self.last_valid_nanos < TIMEOUT_NS:
      self.limit_mph = 0
      self.hold_start_nanos = None
    elif self.hold_start_nanos is not None and now - self.hold_start_nanos >= HOLD_NS:
      self.limit_mph = 0  # the 0x00 run goes on; hold_start_nanos stays so that it does not hold again

  @property
  def speed_limit(self) -> float:
    """The limit in m/s, 0.0 = no limit."""
    return self.limit_mph * CV.MPH_TO_MS
