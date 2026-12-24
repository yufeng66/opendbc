"""Accord on the angle-loop EPS firmware: the extra steering look-ahead by speed (lat_delay.py)."""
import math
import unittest
from types import SimpleNamespace

from opendbc.car.honda.lat_delay import get_lat_delay_extra, lat_delay_extra, lat_delay_with_extra
from opendbc.car.honda.values import CarControllerParams, HondaFlags

P = CarControllerParams
REF, BP, V = P.ANGLE_LOOP_LAT_DELAY_EXTRA_REF, P.ANGLE_LOOP_LAT_DELAY_EXTRA_BP, P.ANGLE_LOOP_LAT_DELAY_EXTRA_V
FLAG = int(HondaFlags.EPS_ANGLE_LOOP_FW)
TABLE = (REF, BP, V)
DELAYS = (0.0, 0.1, 0.2, 0.3, 0.349, 0.35, 0.351, 0.386, 0.4, 0.5, 0.65)
SPEEDS = [k * 0.25 for k in range(101)]  # 0-25 m/s


class TestLatDelay(unittest.TestCase):
  def test_table_shape(self):
    assert len(BP) == len(V)
    assert all(b1 > b0 for b0, b1 in zip(BP, BP[1:], strict=False))
    assert V[0] == 0.0 and V[-1] == 0.0
    assert all(0.0 <= v <= 0.25 for v in V)

  def test_gate(self):
    for brand, flags, active in (("honda", FLAG, True), ("honda", FLAG | int(HondaFlags.BOSCH), True), ("honda", FLAG - 1, False),
                                 ("honda", FLAG << 1, False), ("hyundai", FLAG, False), ("mock", FLAG, False)):
      with self.subTest(brand=brand, flags=flags):
        assert get_lat_delay_extra(SimpleNamespace(brand=brand, flags=flags)) == (TABLE if active else None)

  def test_lookup(self):
    for v_ego, expected in (*zip(BP, V, strict=True), (7.0, 0.10), (10.0, 0.20), (13.5, 0.175), (17.5, 0.075), (20.0, 0.0125),
                            (0.0, 0.0), (4.999, 0.0), (25.0, 0.0), (-1.0, 0.0), (math.nan, 0.0), (math.inf, 0.0)):
      assert math.isclose(lat_delay_extra(v_ego, TABLE), expected, abs_tol=1e-12), v_ego
      assert lat_delay_extra(v_ego, None) == 0.0

  def test_rule(self):
    for v_ego in SPEEDS:
      extra = lat_delay_extra(v_ego, TABLE)
      for ld in DELAYS:
        out = lat_delay_with_extra(ld, v_ego, TABLE)
        assert lat_delay_with_extra(ld, v_ego, None) is ld
        if extra == 0.0:
          assert out is ld  # bit for bit
        else:
          assert out == (max(ld, REF + extra) if ld >= REF else ld + extra)
        assert ld <= out <= ld + extra + 1e-15

  def test_non_finite_delay_comes_back_unchanged(self):
    for ld in (math.nan, math.inf, -math.inf):
      assert lat_delay_with_extra(ld, 10.0, TABLE) is ld


if __name__ == "__main__":
  unittest.main()
