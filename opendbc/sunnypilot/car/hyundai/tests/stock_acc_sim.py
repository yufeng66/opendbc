"""
Closed-loop sim for the tests of the tuned controller's law (test_stock_acc_tuning.py): StockLikeLaw + shape_output + the plant of the
stock-cruise study (acceleration = 0.95 x aReqValue, delayed 0.2 s, through a first-order lag of 0.3 s). Under StopReq the car brakes by
itself ('keep': it keeps the deceleration it had when StopReq came, at most -1.2 and at least -0.3; 'fixed': -0.55) until standstill.
The lead is lead(t) -> (x, v) or None; the target is given to the law like a radar cycle (20 Hz).
"""
import dataclasses

import numpy as np

from opendbc.sunnypilot.car.hyundai.stock_acc.inputs import Cruise, Ego
from opendbc.sunnypilot.car.hyundai.stock_acc.law import StockLikeLaw, gap_policy_mix
from opendbc.sunnypilot.car.hyundai.stock_acc.params import TUNED_PARAMS
from opendbc.sunnypilot.car.hyundai.stock_acc.shaping import raw_upper_bound, shape_output
from opendbc.sunnypilot.car.hyundai.stock_acc.target import NO_TARGET, Target, TargetSource

MPH = 0.44704
DT = 0.02
GAIN, DELAY, TAU = 0.95, 10, 0.3


def tuned(**kw):
  return dataclasses.replace(TUNED_PARAMS, **kw)


def ref_gap(v, gap=3, params=TUNED_PARAMS):
  return gap_policy_mix(v, gap, params.gap_mix[gap - 1], 'flat')


def run(params, lead, T, v0, x0=0.0, set_mph=75.0, gap=3, present=None, stop_model='keep', a0=0.0, vclu_gain=1.022, d_take=250.0,
        gain=GAIN, delay=DELAY, tau=TAU):
  """present(t, d) -> bool, default: the lead exists and d <= d_take. Returns a dict of arrays, one value per 20 ms step."""
  law = StockLikeLaw(params)
  cr = Cruise(enabled=True, long_active=True, set_speed=set_mph * MPH, gap=gap, main_on=True, set_speed_mph=float(set_mph))
  n = int(T / DT)
  x, v, a = x0, v0, a0
  buf = [a0 / gain] * delay
  hold = None
  rec = {k: np.zeros(n) for k in ('t', 'x', 'v', 'a', 'areq', 'raw', 'stop', 'xl', 'vl')}
  tgt = NO_TARGET
  nxt = 0.0
  for i in range(n):
    t = i * DT
    lead_now = lead(t) if lead else None
    if t + 1e-9 >= nxt:  # radar cycle 20 Hz
      nxt += 0.05
      if lead_now is not None:
        d = lead_now[0] - x
        rel = lead_now[1] - v
        pr = (d <= d_take) if present is None else present(t, d)
        tgt = Target(True, TargetSource.RADAR, 1, d, rel) if pr else NO_TARGET
      else:
        tgt = NO_TARGET
    ego = Ego(v_ego=v, v_wheels_rear=v, v_cluster_mph=v / MPH * vclu_gain, a_long_esp=a)
    o = law.update(1000.0 + t, tgt, ego, cr, raw_upper_bound(params, radar_stale=False, force_decel=False, planner_accel=0.0))
    o, _ = shape_output(o, params, long_active=True, gas_pressed=False)
    if o.stop_req:
      if hold is None:
        hold = max(min(a, -0.3), -1.2) if stop_model == 'keep' else -0.55
      u = hold / gain if v > 0.0 else 0.0
    else:
      hold = None
      u = o.a_req_value
    buf.append(u)
    uu = buf.pop(0)
    a += (gain * uu - a) * DT / tau
    v += a * DT
    if v <= 0.0:
      v = 0.0
      if a < 0:
        a = 0.0
    x += v * DT
    for k, val in (('t', t), ('x', x), ('v', v), ('a', a), ('areq', o.a_req_value), ('raw', o.a_req_raw), ('stop', o.stop_req),
                   ('xl', lead_now[0] if lead_now else np.nan), ('vl', lead_now[1] if lead_now else np.nan)):
      rec[k][i] = val
  rec['gap'] = rec['xl'] - rec['x']
  return rec


def smooth(x, n):
  return np.convolve(np.pad(x, (n // 2, n - 1 - n // 2), mode='edge'), np.ones(n) / n, mode='valid')


def first_idx(mask):
  k = np.flatnonzero(mask)
  return int(k[0]) if len(k) else -1


def scene_stop(v0, adec, t_brake=5.0):
  """the car follows a lead at its reference distance; at t_brake the lead brakes at adec to a stop"""
  d0 = ref_gap(v0)

  def lead(t):
    if t < t_brake:
      return (d0 + v0 * t, v0)
    tt = t - t_brake
    ts = v0 / adec
    if tt < ts:
      return (d0 + v0 * t_brake + v0 * tt - 0.5 * adec * tt * tt, v0 - adec * tt)
    return (d0 + v0 * t_brake + v0 * ts - 0.5 * adec * ts * ts, 0.0)
  return lead


def stop_metrics(rec):
  """final gap (at the first standstill), the minimum gap up to there, the deceleration at the touch and at 1 m/s, the deepest one"""
  k = first_idx(rec['v'] <= 0.0)
  if k < 0:
    return None
  a = rec['a']
  m = dict(gap_final=float(rec['gap'][k]), gap_min=float(np.nanmin(rec['gap'][:k + 1])), a_touch=float(a[max(k - 1, 0)]),
           amin=float(smooth(a, 15)[:k + 1].min()))
  kv = first_idx(rec['v'][:k + 1] <= 1.0)
  m['a_at_1'] = float(a[kv]) if kv >= 0 else float('nan')
  return m


def stop_scenes():
  """(name, lead, v0, T, present): the lead stops at 1 and 2 m/s2 from 10, 15, 20 m/s; a standing lead at 60 to 190 m"""
  sc = [(f'lead {v0}->0 at {a}', scene_stop(v0, float(a)), v0, 35.0, None) for v0 in (10, 15, 20) for a in (1, 2)]
  for v0, x in ((10, 60.0), (15, 100.0), (20, 130.0), (25, 190.0)):
    sc.append((f'standing {x:.0f} m, ego {v0}', (lambda t, x=x: (x, 0.0)), v0, 40.0, lambda t, d: t >= 1.0))
  return sc


PLANTS = (('base', {}), ('gain 0.85', dict(gain=0.85)), ('gain 0.85, delay 0.26', dict(gain=0.85, delay=13)), ('delay 0.14', dict(delay=7)),
          ('lag x1.3', dict(tau=0.39)), ('lag x0.7', dict(tau=0.21)))  # the plant variants of the review: delay 0.14-0.26 s, lag x0.7-1.3, gain 0.85-1.0


def low_speed_scenes():
  """(name, lead, v0, T, present): the lead stops from 3 m/s; a standing car appears at 6 and 8 m while the car does 2.5 m/s (cut-in or
  late take); a slow car (1 m/s) cuts in 8 m ahead of a car doing 4 m/s"""
  return [('lead 3->0 at 2', scene_stop(3, 2.0, t_brake=8.0), 3.0, 35.0, None),
          ('standing 6 m at 2.5 m/s', (lambda t: (6.0 + 2.5, 0.0)), 2.5, 25.0, lambda t, d: t >= 1.0),
          ('standing 8 m at 2.5 m/s', (lambda t: (8.0 + 2.5, 0.0)), 2.5, 25.0, lambda t, d: t >= 1.0),
          ('cut-in 8 m ahead at 1 m/s, car 4 m/s', (lambda t: (8.0 + 4.0 + 1.0 * t, 1.0)), 4.0, 25.0, lambda t, d: t >= 1.0)]


def run_stop(params, scene, stop_model, **plant):
  _, lead, v0, T, present = scene
  return stop_metrics(run(params, lead, T, v0, set_mph=max(3, round(v0 * 1.3 / MPH)), stop_model=stop_model, present=present, d_take=400.0, **plant))
