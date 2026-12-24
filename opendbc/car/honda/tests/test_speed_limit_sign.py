"""The stock camera's speed limit sign (0x35E CAMERA_MESSAGES byte 2): the decode, the tracker, and that it changes no car state."""
import math
import unittest

from opendbc.can import CANPacker
from opendbc.car import gen_empty_fingerprint
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.honda.hondacan import CanBus, honda_checksum
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.speed_limit_sign import CAMERA_MESSAGES_ADDR, HOLD_NS, SIGN_HOLD, SIGN_NONE, TIMEOUT_NS, \
                                               SpeedLimitSignTracker, decode_speed_limit_sign
from opendbc.car.honda.values import CAR
from opendbc.testing import parameterized

PT = 1  # the powertrain bus of a Bosch car that is not radarless
CYCLE_NS = 10_000_000  # one card cycle
FRAME_NS = 100_000_000  # 0x35E comes at 10 Hz

# every value seen on the Accord's drives
ACCORD_SEEN = {0xC3: 15, 0xC5: 25, 0xC6: 30, 0xC7: 35, 0xC8: 40, 0xC9: 45, 0xCB: 55, 0xCD: 65}


def sign_frame(raw: int, counter: int = 0, src: int = PT, length: int = 8, bad_checksum: bool = False):
  dat = bytearray(length)
  if length > 2:
    dat[2] = raw
  if length == 8:
    dat[7] = (counter & 0x3) << 4
    checksum = honda_checksum(CAMERA_MESSAGES_ADDR, None, dat)
    dat[7] |= (checksum + 1) & 0xF if bad_checksum else checksum
  elif length > 8:
    # longer than 8 bytes, but with a checksum that is valid for these bytes (honda_checksum reads the whole frame and
    # the high nibble of its last byte; the tracker compares it with the low nibble of byte 7): only the length check
    # can reject it. Search byte 6 and the low nibble of byte 7 for such a frame.
    for dat[6] in range(256):
      for low in range(16):
        dat[7] = ((counter & 0x3) << 4) | low
        if honda_checksum(CAMERA_MESSAGES_ADDR, None, dat) == low:
          return CAMERA_MESSAGES_ADDR, bytes(dat), src
    raise AssertionError("no frame with a valid checksum")
  return CAMERA_MESSAGES_ADDR, bytes(dat), src


class Drive:
  """Feeds a tracker the way card does: one packet per 10 ms cycle, a 0x35E frame every 100 ms."""
  def __init__(self):
    self.tracker = SpeedLimitSignTracker(PT)
    self.t = 1_000_000_000
    self.n = 0

  def cycles(self, n, frame=None):
    """n cycles; `frame(counter)` gives the frame of each 10th cycle (None: no frame). Returns the limit (mph) after each."""
    out = []
    for _ in range(n):
      frames = []
      if frame is not None and self.n % 10 == 0:
        frames.append(frame(self.n // 10))
      self.tracker.update([(self.t, frames)])
      out.append(self.tracker.limit_mph)
      self.t += CYCLE_NS
      self.n += 1
    return out

  def signs(self, raw, n_frames, **kw):
    return self.cycles(10 * n_frames, lambda c: sign_frame(raw, c, **kw))


class TestTracker(unittest.TestCase):
  def test_decode_all_values(self):
    for raw in range(256):
      if raw == 0x00:
        expected = SIGN_HOLD
      elif 0xC1 <= raw <= 0xD1:  # the Accord's coding
        expected = (raw - 0xC0) * 5
      elif 0x61 <= raw <= 0x71:  # the DBC value table (2022 Civic)
        expected = (raw - 0x60) * 5
      else:  # 0x7D no sign, 0x7E camera unavailable, and every value this code does not know
        expected = SIGN_NONE
      assert decode_speed_limit_sign(raw) == expected

  def test_decode_seen_values(self):
    assert {raw: decode_speed_limit_sign(raw) for raw in ACCORD_SEEN} == ACCORD_SEEN
    assert decode_speed_limit_sign(0x7D) == SIGN_NONE
    assert decode_speed_limit_sign(0x7E) == SIGN_NONE
    assert {decode_speed_limit_sign(raw) for raw in range(256)} - {SIGN_NONE, SIGN_HOLD} == set(range(5, 90, 5))

  def test_starts_with_none(self):
    tracker = SpeedLimitSignTracker(PT)
    assert tracker.limit_mph == 0 and tracker.speed_limit == 0.0
    tracker.update([])
    assert tracker.speed_limit == 0.0

  def test_limit_in_ms(self):
    d = Drive()
    d.signs(0xCB, 3)
    assert d.tracker.limit_mph == 55
    assert math.isclose(d.tracker.speed_limit, 55 * 0.44704)
    assert math.isclose(d.tracker.speed_limit, 55 * CV.MPH_TO_MS)

  def test_two_zero_frames_bridge_a_change(self):
    # the camera sends 0x00 for 2 frames at the start of every new sign: the old limit stays on until the new one
    d = Drive()
    assert d.signs(0xC5, 5)[-1] == 25
    assert set(d.signs(0x00, 2)) == {25}
    assert d.signs(0xC7, 1) == [35] * 10

  def test_change_from_one_limit_to_another(self):
    d = Drive()
    assert set(d.signs(0xC6, 3)) == {30}
    assert d.signs(0xCD, 1) == [65] * 10  # at the first frame, no delay

  def test_long_zero_clears_after_the_hold(self):
    d = Drive()
    d.signs(0xCB, 3)
    out = d.signs(0x00, 10)  # 1 s of 0x00
    hold_cycles = HOLD_NS // CYCLE_NS  # the first 0x00 is at cycle 0 of `out`
    assert out[:hold_cycles] == [55] * hold_cycles
    assert out[hold_cycles:] == [0] * (len(out) - hold_cycles)
    # a 0x00 run does not hold again by itself, and a new sign ends it
    assert set(d.signs(0x00, 3)) == {0}
    assert d.signs(0xC9, 1) == [45] * 10

  def test_zero_at_startup_gives_none(self):
    # 0x00 for about 4.5 s after the car starts: there is nothing to hold
    d = Drive()
    assert set(d.signs(0x00, 45)) == {0}
    assert d.signs(0xC8, 1) == [40] * 10

  def test_timeout(self):
    d = Drive()
    d.signs(0xC5, 3)  # frames at cycles 0, 10, 20
    out = d.cycles(100)  # cycles 30 .. 129, other traffic only
    timeout_cycles = TIMEOUT_NS // CYCLE_NS - 10  # counted from the last frame, which came 10 cycles before out[0]
    assert out[:timeout_cycles] == [25] * timeout_cycles
    assert out[timeout_cycles:] == [0] * (len(out) - timeout_cycles)
    assert d.signs(0xC5, 1) == [25] * 10

  def test_timeout_during_a_hold(self):
    d = Drive()
    d.signs(0xC5, 3)
    d.signs(0x00, 1)  # the hold starts at cycle 30, the last valid frame
    out = d.cycles(60)  # cycles 40 .. 99: both the hold and the timeout end at cycle 80
    assert out == [25] * 40 + [0] * 20

  def test_no_sign_after_a_limit(self):
    d = Drive()
    d.signs(0xCB, 3)
    assert d.signs(0x7D, 1) == [0] * 10
    assert d.signs(0x7E, 1) == [0] * 10

  def test_unknown_value_gives_none(self):
    d = Drive()
    d.signs(0xCB, 3)
    assert d.signs(0xD2, 1) == [0] * 10
    d.signs(0xCB, 1)
    assert d.signs(0xE5, 1) == [0] * 10

  def test_bad_checksum_ignored(self):
    d = Drive()
    d.signs(0xC5, 3)
    assert set(d.signs(0xCD, 3, bad_checksum=True)) == {25}
    # a frame with a bad checksum is not a valid frame: the timeout runs on
    assert d.signs(0xCD, 4, bad_checksum=True)[-1] == 0

  @parameterized("length", [0, 3, 7, 9, 64])
  def test_wrong_length_ignored(self, length):
    if length > 8:  # the checksum alone would accept these frames
      _, dat, _ = sign_frame(0xCD, length=length)
      assert len(dat) == length and dat[2] == 0xCD and honda_checksum(CAMERA_MESSAGES_ADDR, None, dat) == dat[7] & 0xF
    d = Drive()
    d.signs(0xC5, 3)
    assert set(d.signs(0xCD, 3, length=length)) == {25}

  @parameterized("src", [0, 2, 3, 1 + 128, 1 + 192, 0 + 128, 2 + 192])
  def test_other_sources_ignored(self, src):
    # wrong bus, or the panda's echo of a sent (bus + 128) or rejected (bus + 192) frame
    d = Drive()
    assert set(d.signs(0xC5, 3, src=src)) == {0}
    d.signs(0xC5, 3)
    assert set(d.signs(0xCD, 3, src=src)) == {25}

  def test_other_address_ignored(self):
    tracker = SpeedLimitSignTracker(PT)
    addr, dat, src = sign_frame(0xC5)
    tracker.update([(1, [(0x35F, dat, src), (0x35D, dat, src)])])
    assert tracker.limit_mph == 0

  def test_several_packets_in_one_update(self):
    # card can drain more than one CAN packet per cycle: the last frame wins, the time is the last packet's
    tracker = SpeedLimitSignTracker(PT)
    tracker.update([(1_000_000_000, [sign_frame(0xC5, 0)]), (1_100_000_000, [sign_frame(0xC7, 1)])])
    assert tracker.limit_mph == 35
    tracker.update([(1_200_000_000, [sign_frame(0x00, 2)]), (1_800_000_000, [])])
    assert tracker.limit_mph == 0

  def test_time_going_backwards_clears(self):
    # one interface fed two logs: a valid frame at t = 100 s, then packets from t = 1 s must not keep the old limit
    tracker = SpeedLimitSignTracker(PT)
    tracker.update([(100_000_000_000, [sign_frame(0xC5)])])
    assert tracker.limit_mph == 25
    tracker.update([(1_000_000_000, [])])
    assert tracker.limit_mph == 0
    tracker.update([(1_010_000_000, [])])
    assert tracker.limit_mph == 0
    tracker.update([(1_100_000_000, [sign_frame(0xC7)])])  # the new log's frames count from their own time
    assert tracker.limit_mph == 35
    tracker.update([(1_590_000_000, [])])
    assert tracker.limit_mph == 35
    tracker.update([(1_600_000_000, [])])
    assert tracker.limit_mph == 0

  def test_one_entry_instead_of_a_list(self):
    # test_models.py passes one (nanos, frames) tuple, panda_runner.py one [nanos, frames] list; card a list of entries
    for packets in ((1_000_000_000, [sign_frame(0xC5)]), [1_000_000_000, [sign_frame(0xC5)]], [(1_000_000_000, [sign_frame(0xC5)])]):
      tracker = SpeedLimitSignTracker(PT)
      tracker.update(packets)
      assert tracker.limit_mph == 25 and tracker.last_nanos == 1_000_000_000
    tracker.update([])
    tracker.update(())
    assert tracker.limit_mph == 25


# --- the car interface ---

def car_interface(candidate):
  fingerprint = gen_empty_fingerprint()
  fingerprint[1][0x1A3] = 8
  CP = CarInterface.get_params(candidate, fingerprint, [], False, False, False)
  return CarInterface(CP, CarInterface.get_params_sp(CP, candidate, fingerprint, [], False, False, False))


def all_parser_frames(ci, packers, n):
  """One cycle of every message the car state's parsers read, with a running counter."""
  frames = []
  for bus_name, cp in ci.can_parsers.items():
    for state in cp.message_states.values():
      values = {"COUNTER": n % 4} if any(s.name == "COUNTER" for s in state.signals) else {}
      frames.append(packers[bus_name].make_can_msg(state.name, cp.bus, values))
  return frames


class TestCarInterface(unittest.TestCase):
  def test_scope(self):
    # the Accord only: the one platform with logs, and the number on the sign is read as mph
    for candidate in sorted(CAR):
      with self.subTest(candidate=candidate):
        ci = car_interface(candidate)
        accord = candidate == CAR.HONDA_ACCORD
        assert (ci.CS.speed_limit_sign is not None) == accord
        _, ret_sp = ci.update([(1_000_000_000, [sign_frame(0xC5, 0, src=CanBus(ci.CP).pt)])])
        assert math.isclose(ret_sp.speedLimit, 25 * CV.MPH_TO_MS if accord else 0.0)
    assert CanBus(car_interface(CAR.HONDA_ACCORD).CP).pt == PT

  def test_car_state_unchanged(self):
    # the same CAN input with the sign tracker and without it: carState is the same in every cycle, canValid included
    with_sign = car_interface(CAR.HONDA_ACCORD)
    without_sign = car_interface(CAR.HONDA_ACCORD)
    without_sign.CS.speed_limit_sign = None
    for ci in (with_sign, without_sign):
      ci.update([])  # the parsers subscribe to their messages on the first read
    packers = {bus_name: CANPacker(cp.dbc_name) for bus_name, cp in with_sign.can_parsers.items()}
    raws = [0x00] * 12 + [0xC5] * 10 + [0x00] * 2 + [0xC7] * 10 + [0x7D] * 5 + [0xCB] * 5
    t = 1_000_000_000
    valid_cycles = 0
    limits = set()
    cycles = 10 * len(raws) + 100
    for n in range(cycles):
      frames = all_parser_frames(with_sign, packers, n)
      if n % 10 == 0 and n // 10 < len(raws):
        raw = raws[n // 10]
        frames += [sign_frame(raw, n // 10), sign_frame(raw, n // 10, src=PT + 128), sign_frame(0xCD, n // 10, src=PT + 192)]
      if n % 7 == 0:
        frames.append(sign_frame(0xC9, n, bad_checksum=True))
      a, a_sp = with_sign.update([(t, frames)])
      b, b_sp = without_sign.update([(t, frames)])
      assert a.to_bytes() == b.to_bytes(), n
      valid_cycles += a.canValid
      limits.add(round(a_sp.speedLimit / CV.MPH_TO_MS))
      assert b_sp.speedLimit == 0.0
      t += CYCLE_NS
    assert valid_cycles > 0.8 * cycles  # the comparison ran on a valid car state
    assert limits == {0, 25, 35, 55}


if __name__ == "__main__":
  unittest.main()
