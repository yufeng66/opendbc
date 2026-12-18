"""
Decoder of the front radar's track frames (0x210-0x21F) for the stock-like cruise.

It does what the mode's former CANParser (hyundai_radar_210_21f_generated, signals RADAR_SIGNALS) did, for the fields the mode
uses and nothing else, and it does it with the same results:
  - the frame is accepted when its checksum (HKG CAN-FD CRC) and its counter pass: the same rule as MessageState.parse of
    opendbc/can/parser.py, including the counter state (a bad counter rejects a frame only when 5 mismatches are not yet
    made up by matches, MAX_BAD_COUNTER) and a counter that is updated also by a frame that fails its checksum;
  - an accepted frame keeps its CAN time stamp and its bytes; the signals are cut out of the bytes later (RadarTrackParser, once
    per complete cycle, and only for the slots that hold a track), not for every frame that arrives.
The CRC runs in C (binascii.crc_hqx; the CRC-16 of the radar frames is CRC-16/XMODEM, which is crc_hqx with start value 0).
A frame whose length is not 32 bytes (the radar does not send one) takes the generic path: Signal.get_raw_value on the DBC's
signals and hkg_can_fd_checksum, as the CANParser did.
The tests (tests/test_stock_like_acc.py, TestRadarDecoder) hold the decoder equal to the CANParser path on frames with a bad
checksum, a bad counter, a lost frame, a lost cycle and a backlog.
"""
from binascii import crc_hqx

from opendbc.can.dbc import DBC
from opendbc.car.carlog import carlog
from opendbc.car.hyundai.hyundaicanfd import hkg_can_fd_checksum

MAX_BAD_COUNTER = 5  # opendbc/can/parser.py
MAX_FRAME_LEN = 64  # a longer frame is skipped by the CANParser
FRAME_LEN = 32  # RADAR_210_21F.message_size
SLOT_BYTES = 16  # the second slot of a frame starts 16 bytes (128 bits) after the first
CRC_XOR_32 = 0x9F5B  # hkg_can_fd_checksum: end value for a 32-byte frame
# STATE_ALT (compact dialect) mapped to the lifecycle state, as get_radar_track_state of the radar interface does
STATE_FROM_ALT = (0, 1, 3, 4)

# The layout the decoder cuts by hand (start bit, size, little endian, signed, factor, offset), first slot; the second slot
# starts 128 bits later. Checked against the DBC at build time: a changed DBC is a start failure (the mode's software fault),
# not a wrong decode.
SLOT_LAYOUT = {
  "STATE_ALT": (25, 2, False, False, 1.0, 0.0),
  "MOTION_STATE": (29, 3, False, False, 1.0, 0.0),
  "TRACK_QUALITY": (38, 7, False, False, 1.0, 0.0),
  "AGE": (47, 8, False, False, 1.0, 0.0),
  "STATE": (54, 3, False, False, 1.0, 0.0),
  "LONG_DIST": (64, 12, True, False, 0.05, 0.0),
  "LAT_DIST": (76, 12, True, True, 0.05, 0.0),
  "REL_SPEED": (88, 14, True, True, 0.01, 0.0),
  "NEW_SIGNAL_4": (102, 2, True, False, 1.0, 0.0),
}
FRAME_LAYOUT = {"CHECKSUM": (0, 16, True, False, 1.0, 0.0), "COUNTER": (16, 8, True, False, 1.0, 0.0)}


class RadarFrameDecoder:
  """The 16 radar frames of one bus. update() is the CANParser's update for them; slot_state() and slot_values() read the
  signals of the latest accepted frame of an address."""

  def __init__(self, dbc_name: str, start_addr: int, count: int, bus: int):
    self.bus = bus
    self.start_addr = start_addr
    self.count = count
    self.end_addr = start_addr + count - 1
    dbc = DBC(dbc_name)
    self._sigs = []  # per address: the DBC's signals, for the generic path
    for addr in range(start_addr, start_addr + count):
      sigs = dbc.addr_to_msg[addr].sigs
      for prefix, shift in (("", 0), ("1_", 0), ("2_", 128)):
        for name, (start, size, little, signed, factor, offset) in (FRAME_LAYOUT if prefix == "" else SLOT_LAYOUT).items():
          sig = sigs[prefix + name]
          if (sig.start_bit, sig.size, sig.is_little_endian, sig.is_signed, sig.factor, sig.offset) != \
             (start + shift, size, little, signed, factor, offset):
            raise RuntimeError(f"radar DBC layout changed: {hex(addr)} {prefix + name}")
      self._sigs.append(sigs)
    self._long_factor = self._sigs[0]["1_LONG_DIST"].factor
    self._lat_factor = self._sigs[0]["1_LAT_DIST"].factor
    self._speed_factor = self._sigs[0]["1_REL_SPEED"].factor
    self._max_counter = self._sigs[0]["COUNTER"].max_counter
    self._suffix = [bytes((addr & 0xFF, (addr >> 8) & 0xFF)) for addr in range(start_addr, start_addr + count)]

    self.ts = [0] * count  # CAN time of the latest accepted frame of each address, 0 = none yet
    self.dat: list = [b""] * count  # the bytes of that frame
    self._counter = [0] * count
    self._counter_fail = [0] * count
    self._last_warning = [0] * count
    self._oldest: tuple[int, int] | None = None

  def update(self, t: int, frames) -> bool:
    """One CAN packet (time, [(address, bytes, bus), ...]): True when the last frame of the cycle (end address) was accepted.
    Frames of another bus or outside the address range are skipped."""
    end_ok = False
    start, count, bus = self.start_addr, self.count, self.bus
    for addr, dat, src in frames:
      idx = addr - start
      if src != bus or not 0 <= idx < count:
        continue
      n = len(dat)
      if n > MAX_FRAME_LEN:
        continue
      if n == FRAME_LEN:
        received = dat[0] | dat[1] << 8
        expected = crc_hqx(self._suffix[idx], crc_hqx(dat[2:], 0)) ^ CRC_XOR_32
        counter = dat[2]
      else:
        sigs = self._sigs[idx]
        received = sigs["CHECKSUM"].get_raw_value(dat)
        expected = hkg_can_fd_checksum(addr, sigs["CHECKSUM"], bytearray(dat))
        counter = sigs["COUNTER"].get_raw_value(dat)
      # the counter state moves for every frame, also one that fails its checksum (as MessageState.parse)
      fail = self._counter_fail[idx]
      if (self._counter[idx] + 1) % (self._max_counter + 1) != counter:
        fail = min(fail + 1, MAX_BAD_COUNTER)
      elif fail > 0:
        fail -= 1
      self._counter[idx] = counter
      self._counter_fail[idx] = fail
      if received != expected:
        if t - self._last_warning[idx] >= 1_000_000_000:
          carlog.warning(f"radar frame {hex(addr)}: checksum failed: received {hex(received)}, calculated {hex(expected)}")
          self._last_warning[idx] = t
        continue
      if fail >= MAX_BAD_COUNTER:
        continue
      self.ts[idx] = t
      self.dat[idx] = dat
      self._oldest = None
      if addr == self.end_addr:
        end_ok = True
    return end_ok

  def oldest(self) -> tuple[int, int]:
    """(CAN time of the latest accepted frame of the address that was accepted least recently, that address); time 0 = never"""
    if self._oldest is None:
      t_old = min(self.ts)
      self._oldest = (t_old, self.start_addr + self.ts.index(t_old))
    return self._oldest

  def slot_state(self, idx: int, slot: int) -> tuple[int, int]:
    """(STATE, STATE_ALT) of slot 0 or 1 of the latest accepted frame of address index idx"""
    dat = self.dat[idx]
    if len(dat) == FRAME_LEN:
      b = slot * SLOT_BYTES
      return (dat[b + 6] >> 4) & 7, dat[b + 3] & 3
    sigs, prefix = self._sigs[idx], f"{slot + 1}_"
    return int(sigs[prefix + "STATE"].get_raw_value(dat)), int(sigs[prefix + "STATE_ALT"].get_raw_value(dat))

  def slot_values(self, idx: int, slot: int) -> tuple[float, float, float, int, int, int, int]:
    """(LONG_DIST, LAT_DIST, REL_SPEED, AGE, MOTION_STATE, NEW_SIGNAL_4, TRACK_QUALITY) of the slot, scaled as the CANParser"""
    dat = self.dat[idx]
    if len(dat) == FRAME_LEN:
      b = slot * SLOT_BYTES
      lat = (dat[b + 9] >> 4) | dat[b + 10] << 4
      speed = dat[b + 11] | (dat[b + 12] & 0x3F) << 8
      if lat & 0x800:
        lat -= 0x1000
      if speed & 0x2000:
        speed -= 0x4000
      return ((dat[b + 8] | (dat[b + 9] & 0xF) << 8) * self._long_factor + 0.0, lat * self._lat_factor + 0.0,
              speed * self._speed_factor + 0.0, dat[b + 5], (dat[b + 3] >> 3) & 7, dat[b + 12] >> 6, dat[b + 4] & 0x7F)
    sigs, prefix = self._sigs[idx], f"{slot + 1}_"
    raw = {name: sigs[prefix + name].get_raw_value(dat) for name in SLOT_LAYOUT}
    for name in ("LAT_DIST", "REL_SPEED"):
      size = SLOT_LAYOUT[name][1]
      raw[name] -= ((raw[name] >> (size - 1)) & 1) * (1 << size)
    return (raw["LONG_DIST"] * self._long_factor + 0.0, raw["LAT_DIST"] * self._lat_factor + 0.0,
            raw["REL_SPEED"] * self._speed_factor + 0.0, raw["AGE"], raw["MOTION_STATE"], raw["NEW_SIGNAL_4"],
            raw["TRACK_QUALITY"])
