"""
Item 11 of the tuned controller (controller 4): the ease of a hard brake before a stop behind a standing target (user decision of 12-21; the study is in
untracked/c3x_logs_2026-12-21/analysis_smooth/design_C). What it guarantees:
  G1 hard_ease_j = 0 and the copy: as without the item (the frame comparison with the committed tree is in analysis_smooth/build_C)
  G2 armed only behind a standing target, below 8 m/s, with no stop hold, once the request reached -3.0; cleared at the hold, on disengage, on gas, by reset
  G3 below 3 m/s the request is never above item 4's floor
  G4 above 3 m/s only the law's own request is eased, never the planner's
"""
import dataclasses
import math
import unittest

from opendbc.sunnypilot.car.hyundai.stock_acc import tuning as TN
from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import Cruise, Ego
from opendbc.sunnypilot.car.hyundai.stock_acc.law import V_STOPREQ, StockLikeLaw
from opendbc.sunnypilot.car.hyundai.stock_acc.params import DEFAULT_PARAMS, TUNED_PARAMS, apply_live_tune
from opendbc.sunnypilot.car.hyundai.stock_acc.target import NO_TARGET, Target, TargetSource

DT = 0.02
MPH = 0.44704
C4 = dataclasses.replace(TUNED_PARAMS, urgent=True, unit_stop=False)  # item 11 acts only with item 12's unit_stop off (the tune {"unit_stop": false})
OFF = dataclasses.replace(C4, hard_ease_j=0.0)
HARD = (13.4, 50.0)      # m/s, m: a standing target seen late, the request reaches -3.5 and there is room for the ease
ORDINARY = (13.4, 90.0)  # the same speed with room
MEDIUM = (13.4, 62.0)    # in between: the request reaches -2.5 to -2.9, too light to arm the item


def models(law):
  return [m for m in (law.model, law.shadow, law.twin, law.twin_shadow) if m is not None]


class Rig:
  """a law in closed loop with a simple car (0.2 s delay, 0.25 s lag) behind a standing target. followers: laws that get the same inputs"""
  def __init__(self, params, v, d, followers=(), bar=4):
    self.laws = [StockLikeLaw(p) for p in (params, *followers)]
    self.v, self.d, self.bar, self.a, self.t = v, d, bar, 0.0, 0.0
    self.buf = [0.0] * 10
    self.log = []  # (v, d, the outputs, armed of the first law's main model before the step)
    self.run(60, target=False, still=True)

  def step(self, target=True, vl=0.0, net=math.inf, gas=False, enabled=True, still=False):
    ego = Ego(v_ego=self.v, v_wheels_rear=self.v, v_cluster_mph=self.v / MPH, a_long_esp=self.a, gas_pressed=gas)
    cr = Cruise(enabled=enabled, gap=self.bar, main_on=True, set_speed_mph=45.0)
    tgt = Target(True, TargetSource.RADAR, 1, self.d, vl - self.v) if target else NO_TARGET
    bound = net(self.v, self.d) if callable(net) else net
    outs = [law.update(1000.0 + self.t, tgt, ego, cr, 2.0, net_bound=bound) for law in self.laws]
    self.log.append((self.v, self.d, outs))
    self.t += DT
    if not still:
      self.buf.append(outs[0].a_req_value if not outs[0].stop_req else -0.5)
      self.a += (self.buf.pop(0) - self.a) * DT / 0.25
      self.v = max(self.v + self.a * DT, 0.0)
      self.d += (vl - self.v) * DT
    return outs

  def run(self, n, **kw):
    for _ in range(n):
      self.step(**kw)
    return self

  def until(self, cond, n=1500, **kw):
    for _ in range(n):
      self.step(**kw)
      if cond(self):
        return self
    raise AssertionError("condition not reached")

  @property
  def law(self):
    return self.laws[0]


def planner(v, d):
  """a made-up planner request: a little more than the constant deceleration that stops at 4.5 m"""
  return max(-max(v, 0.0) ** 2 / (2.0 * max(d - 4.5, 1.0)) * 1.15, -3.5) if v > 0.3 else -0.5


def armed_rig(**kw):
  return Rig(C4, *HARD, **kw).until(lambda r: r.law.model.hard_armed and r.v < 5.0)


class TestSwitch(unittest.TestCase):
  def test_defaults_and_tune(self):
    self.assertEqual((DEFAULT_PARAMS.hard_ease_j, TUNED_PARAMS.hard_ease_j, TUNED_PARAMS.hard_ease_d), (0.0, 1.7, 6.5))
    self.assertEqual(apply_live_tune(TUNED_PARAMS, '{"hard_ease_j": 0}'), dataclasses.replace(TUNED_PARAMS, hard_ease_j=0.0))
    for text in ('{"hard_ease_j": 1.0}', '{"hard_ease_j": false}', '{"hard_ease_d": 6.5}'):
      self.assertEqual(apply_live_tune(TUNED_PARAMS, text), TUNED_PARAMS, text)

  def test_off_while_unit_stop_is_on(self):
    r = Rig(dataclasses.replace(C4, unit_stop=True), *HARD)
    for _ in range(1000):
      r.step()
      self.assertFalse(r.law.model.hard_armed or r.law.shadow.hard_armed)
    self.assertLess(r.v, 0.05)

  def test_switch_off_is_the_law_without_the_item(self):
    # G1: with the switch at 0 the other field has no effect, no model is ever armed, and a set without the item at all gives the same frames
    without = dataclasses.replace(C4, hard_ease_j=DEFAULT_PARAMS.hard_ease_j, hard_ease_d=DEFAULT_PARAMS.hard_ease_d)
    for scene in (HARD, ORDINARY):
      for net in (math.inf, planner):
        r = Rig(dataclasses.replace(OFF, hard_ease_d=7.5), *scene, followers=(without,))
        for _ in range(900):
          a, b = r.step(net=net)
          self.assertEqual(a, b)
          self.assertFalse(any(m.hard_armed for m in models(r.law)))
        self.assertTrue(any(o[0].stop_req for _, _, o in r.log))

  def test_the_copy_never_arms(self):
    r = Rig(DEFAULT_PARAMS, *HARD)
    for _ in range(900):
      r.step()
      self.assertFalse(r.law.model.hard_armed)
    self.assertLess(min(o[0].a_req_value for _, _, o in r.log), -3.0)


class TestArmed(unittest.TestCase):
  """G2"""
  def test_the_hard_stop_is_eased(self):
    out = {}
    for name, p in (("on", C4), ("off", OFF)):
      r = Rig(p, *HARD).run(900)
      q = [o[0].a_req_value for _, _, o in r.log]
      hold = next(i for i, x in enumerate(r.log) if x[2][0].stop_req)
      out[name] = (max(b - a for a, b in zip(q[:hold - 1], q[1:hold], strict=True)) / DT, r.d, min(q))
    self.assertLess(out["on"][0], 3.6)
    self.assertGreater(out["off"][0], 4.4)
    self.assertLess(out["on"][2], -3.0)
    self.assertGreater(out["on"][1], 5.0)

  def test_an_ordinary_and_a_medium_stop_are_identical(self):
    for scene, net, lo, hi in ((ORDINARY, math.inf, -2.0, -0.8), (ORDINARY, planner, -2.0, -0.8),
                               (MEDIUM, math.inf, -2.9, -2.5), (MEDIUM, planner, -2.9, -2.5)):
      r = Rig(C4, *scene, followers=(OFF,))
      for _ in range(1200):
        a, b = r.step(net=net)
        self.assertEqual(a, b)
        self.assertFalse(any(m.hard_armed for m in models(r.law)))
      self.assertTrue(any(o[0].stop_req for _, _, o in r.log))
      deepest = min(o[0].a_req_value for _, _, o in r.log)
      self.assertTrue(lo <= deepest <= hi, deepest)

  def test_each_condition_of_arming(self):
    def armed(v=6.0, d=20.0, vl=0.0, areq=-3.0, target=True, stopreq=False):
      r = Rig(C4, v, d)
      r.run(5, still=True)
      for m in models(r.law):
        m.areq, m.stopreq = areq, stopreq
      r.step(vl=vl, target=target, still=True)
      return [m.hard_armed for m in models(r.law)]
    self.assertEqual(armed(), [True] * 4)
    for kw in (dict(areq=-2.99), dict(v=8.0), dict(vl=1.4), dict(target=False), dict(stopreq=True)):
      if "vl" in kw:  # (the relative speed passes the input stage's delay)
        r = Rig(C4, 6.0, 20.0)
        r.run(10, still=True, vl=1.4)
        for m in models(r.law):
          m.areq = -3.0
        r.step(vl=1.4, still=True)
        self.assertFalse(any(m.hard_armed for m in models(r.law)), kw)
      else:
        self.assertFalse(any(armed(**kw)), kw)

  def test_cleared(self):
    for name, kw in (("disengage", dict(enabled=False)), ("gas", dict(gas=True)), ("target gone", dict(target=False))):
      r = armed_rig()
      r.step(**kw)
      self.assertFalse(any(m.hard_armed for m in models(r.law)), name)
    r = armed_rig()  # the target moves off
    r.until(lambda r: not any(m.hard_armed for m in models(r.law)), n=10, vl=1.5)
    r = armed_rig()  # the stop hold
    r.until(lambda r: r.log[-1][2][0].stop_req)
    self.assertFalse(r.law.model.hard_armed)

  def test_cleared_by_both_resets(self):
    r = armed_rig()
    self.assertTrue(all(m.hard_armed for m in models(r.law)))
    r.law.reset()
    self.assertFalse(any(m.hard_armed for m in models(r.law)))
    r = armed_rig()
    for m in models(r.law):
      m.reset()
      self.assertFalse(m.hard_armed)

  def test_gas_frame_is_the_law_without_the_item(self):
    r = armed_rig(followers=(OFF,))
    for _ in range(20):
      a, b = r.step(gas=True)
      self.assertEqual(a.a_req_value, 0.0)
      self.assertEqual(a.jerk_upper, b.jerk_upper)


class TestNeverWeaker(unittest.TestCase):
  def test_below_3_not_above_the_floor(self):
    # G3: the two laws on the same inputs (the car follows the law with the item), and the floor itself. Not in the hold
    n = 0
    r = Rig(C4, *HARD, followers=(OFF,))
    for _ in range(900):
      a, b = r.step()
      v, d, _ = r.log[-1]
      if v < C4.stop_soft_v and r.law.model.hard_armed and not a.stop_req:
        n += 1
        self.assertLessEqual(a.a_req_raw, b.a_req_raw)
    self.assertGreater(n, 20)
    for v10 in range(9, 30):  # the floor of the rule with the item, over the whole grid of speed, gap and request
      for d in (3.0, 4.0, 5.0, 6.5, 8.0, 12.0):
        for areq in (-3.5, -2.0, -0.5, 0.0):
          v = v10 / 10.0
          fl = TN.soft_stop_floor(C4, d, -v, v, V_STOPREQ)
          depth, rate = TN.hard_ease(C4, d, -v, v, areq, V_STOPREQ)
          self.assertLessEqual(min(fl, -depth), fl)
          self.assertGreater(depth, 0.0)
          self.assertGreaterEqual(rate, C4.hard_ease_j)

  def test_above_3_the_planner_is_not_eased(self):
    # G4: a planner bound at the panda's limit until 3 m/s: the request there is the one without the item, frame by frame
    r = Rig(C4, *HARD, followers=(OFF,))
    n = 0
    while r.v >= C4.stop_soft_v:
      a, b = r.step(net=-3.5)
      n += r.law.model.hard_armed
      self.assertEqual((a.a_req_raw, a.a_req_value), (b.a_req_raw, b.a_req_value))
    self.assertGreater(n, 20)
    # and while the law's own request IS eased, a planner request below it goes through in full, from the first frame
    r = armed_rig(followers=(OFF,))
    self.assertGreater(r.log[-1][2][0].a_req_raw, r.log[-1][2][1].a_req_raw)
    a, _ = r.step(net=-3.4)
    self.assertLessEqual(a.a_req_raw, -3.4)

  def test_the_field_covers_the_ease(self):
    # while the request is on its way up to a higher target, the JerkUpperLimit sent is the rate of the ease, not the table's 5.0 of either model (the
    # car follows aReqRaw at that field)
    for net in (math.inf, planner):
      r = Rig(C4, *HARD)
      n = 0
      for _ in range(900):
        armed, q0 = r.law.model.hard_armed, r.log[-1][2][0].a_req_value
        o, = r.step(net=net)
        if armed and r.law.model.hard_armed and o.a_req_raw > o.a_req_value + 0.02 and o.a_req_value < 0.0:
          n += 1
          self.assertLess(o.jerk_upper, 3.6)
          self.assertLessEqual(o.a_req_value - q0, o.jerk_upper * DT + 0.011)
      self.assertGreater(n, 5)


if __name__ == "__main__":
  unittest.main()
