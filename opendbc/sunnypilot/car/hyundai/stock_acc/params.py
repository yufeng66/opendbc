"""
Thresholds and limits of the stock-like cruise, in one place.

Two parameter sets exist:
  DEFAULT_PARAMS  the copy of the car's own cruise (HyundaiStockLikeAcc = 1, controller 2). FROZEN: it is not touched again
                  unless a major problem shows up (tests/test_stock_acc_freeze.py pins it and the bytes it sends). One change since the
                  freeze (user decision 12-18): law version 5, hard braking as firm as the car's own unit (hard_brake_v5 below; the
                  freeze test's expected data was made again for it, and only the hard-braking moments differ).
  TUNED_PARAMS    the tuned controller (HyundaiStockLikeAcc = 3, controller 4): the same classes with this set and the live tuning. All
                  tuning goes here and in the new parameters of StockAccParams.

RULE for every tuning feature: it is a new field of StockAccParams whose DEFAULT_PARAMS value switches the feature off, so that the
code path of the copy stays what it was (identity, None, 0, off). TUNED_PARAMS then turns it on. A feature that cannot be written
that way is a change of the copy and needs the user's decision first. A tunable number also gets an entry in TUNABLE with its valid
range, so the live tuning (HyundaiStockAccTune) can set it for the tuned controller only.
"""
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from typing import Any

from opendbc.car.carlog import carlog
from opendbc.car.hyundai.values import CarControllerParams


# gap_mix of the copy: tuned level i uses stock level i alone (row i = the weights over the stock levels 1-4)
IDENTITY_GAP_MIX = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))


@dataclass(frozen=True)
class StockAccParams:
  # front radar: age of the last complete track cycle (0x210-0x21F), or of the last valid arrival of any one of its 16 frames
  # if that is older (RadarFrame.health_age_s), from CAN timestamps
  radar_stale_s: float = 0.3  # older: no valid target and no positive acceleration request
  # older while openpilot is engaged: input fault (carState.accFaulted). Armed by the first complete cycle of the drive;
  # before it, after radar_fault_s of engaged time
  radar_fault_s: float = 1.0
  input_recover_s: float = 2.0  # an input fault clears once the inputs were healthy (radar fresh) this long

  # car camera object list (0x180/0x181): older than this counts as no camera data (no camera confirmation for the
  # target selector, no object ahead for the radar-empty check)
  camera_stale_s: float = 0.3

  # the cluster fields of the cruise frame (object distance, relative speed, object valid) carry the target selector's
  # target (on), or today's lead data of the car controller (off). Display only: the acceleration fields do not depend on it.
  cluster_from_selector: bool = True

  # control law (law.py): hidden states of the car's own unit that no bus signal shows (with the car's "Based on Driving
  # Style" on, the unit learns them). speed_profile: speed-control gain, 'A' (0.07 m/s^2 per 0.5 mph step) or 'B'
  # (0.0625 below 55 mph set speed, 0.055 above). gap3_profile: reference distance of gap level 3, 'auto' (flat until the gap
  # level is changed in the drive, then rise), 'rise' or 'flat'.
  speed_profile: str = 'A'
  gap3_profile: str = 'auto'

  # stop hold without a target (not in the car's unit as modeled): while the law holds the car at a stop (StopReq) and the
  # target is lost (radar frame lost, radar stale, the selector drops it), the hold stays until gas, a target that the law
  # moves off for, or longitudinal control inactive. Off: the reference law (the hold ends when the speed control asks to move).
  hold_without_target: bool = True

  # following distance (law.py gap_policy): per gap level of the driver (row 1-4) the weights over the car's own levels 1-4; the
  # reference distance is the weighted sum of the stock levels' reference distances at the speed (and level 3's profile). The
  # identity is the copy: every level is the stock level. Each row sums to 1.
  gap_mix: tuple[tuple[float, ...], ...] = IDENTITY_GAP_MIX

  # hard braking (law.py version 5): the distance control's request grows with the car's own deceleration once it brakes hard (below
  # -1.5 m/s^2, while the control already asks for -0.5 m/s^2 or more). In 124 hard-braking windows of the 52 stock routes version 4 peaked
  # 0.5 m/s^2 weaker than the car's own cruise unit (lead deceleration of 3 m/s^2 or more); version 5 closes most of the gap and changes
  # nothing outside hard braking. False = version 4 exactly. On in DEFAULT_PARAMS (the copy) and TUNED_PARAMS; a rollback is one line.
  hard_brake_v5: bool = False

  # camera fusion (fusion.py): the target also follows a lead that the comma camera (CarControlSP.leadOne) or the car camera's in-lane
  # object shows. Off = the radar selector alone (the copy). Rule (12-19): a lead is followed only when two of the three sensors (radar,
  # comma camera, car camera) agree on it; a moving radar track in the path is followed on the radar alone.
  # fuse_car_camera: the car camera's object counts as a sensor;
  # fuse_take_s: how long a camera lead must be there before it is taken (s); fuse_far_take_m: how far a fused lead may be taken (the radar
  # selector's own reach stays 120 m); beyond 120 m a lead needs a radar track and fuse_far_sensors sensors in agreement (2 or 3).
  fuse_cameras: bool = False
  fuse_car_camera: bool = False
  fuse_take_s: float = 0.3
  fuse_far_take_m: float = 120.0
  fuse_far_sensors: int = 2
  # fuse_keep_s: how long a taken lead stays on its radar track after the cameras let go. fuse_stand_confirm: the radar selector's
  # takes of a standing radar track (never seen moving) need a camera that confirms an object in the way at its place (comma lead or
  # car camera object, slow or standing, in the lane); off = the copy's takes.
  fuse_keep_s: float = 1.5
  fuse_stand_confirm: bool = False

  # --- tuning of the law (tuning.py); every field's DEFAULT_PARAMS value is off
  # item 2, gradual acceleration: accel_ju_scale multiplies the positive jerk limit while aReqValue >= 0; accel_snap (m/s^4) is the rate
  # at which the jerk of a rising request grows from 0 (and falls back near its target): an S curve; accel_cap: upper bound on the
  # positive request at 0 / 5 / 15 / 30 m/s (linear between), () = none; it acts in speed control only (no target, or the speed law is the
  # lower request), so a lead that pulls away is followed at the law's own rate
  accel_ju_scale: float = 1.0
  accel_snap: float = 0.0
  accel_cap: tuple[float, ...] = ()
  # accel_start_jerk = (j0, a_lo, j1, a_hi) m/s^3, m/s^2, m/s^3, m/s^2: an extra upper bound on the rise rate of a request that is >= 0 and
  # rising (the S curve above; needs accel_snap > 0), by the level of the request: j0 at or below a_lo, j1 at or above a_hi, linear
  # between. It keeps the first second of a climb gentle (the car's transmission downshifts when the request rises fast, not when it is high:
  # untracked/stockacc_build/accel_start). It never touches the reported JerkUpperLimit field, falling requests or the release of a brake
  # (item 5). The bound holds at every step: the rate carried over from a brake release is cut to it when the request crosses 0, and a bound
  # that falls with the level (j1 < j0) takes the rate down with it. () = off. accel_snap = 0 also turns this rule off (and the launch fields
  # below): the bound acts through the S curve, which accel_snap = 0 does not use.
  accel_start_jerk: tuple[float, ...] = ()
  # launch from a stop: a climb of the request that begins at a standstill (v below 0.5 m/s) is exempt from accel_start_jerk while the car is
  # below accel_launch_v (m/s; 0 = no exemption); the bound fades back in over the next 1 m/s of speed (it limits only the rise rate, so the
  # request never steps). The exemption ends at the first falling request, on gas, on disengage and on reset; a climb that begins
  # while rolling is not exempt. accel_launch_snap (m/s^4; 0 = accel_snap) is the S curve's rate of the launch (it fades with the bound).
  accel_launch_v: float = 0.0
  accel_launch_snap: float = 0.0
  # lift-off: while the request is above 0 and falling and the law's own demand (its request, the net bound and the mode's bound; item 3's
  # anticipation not counted) is below -accel_liftoff_need m/s^2 for accel_liftoff_n frames (20 ms each; 1 = at once), the request falls to 0
  # within accel_liftoff_s seconds, like a lift-off from the gas (the rate is level / accel_liftoff_s, set where it starts, at least the
  # table's; the reported JerkLowerLimit is that rate, at most 5.0); below 0 the tables' rate holds. A running lift-off holds while the demand
  # is below -(need - 0.1) (LIFT_HYST in law.py), so a demand hovering at the threshold does not switch between the two rates.
  # Without it the table's 1.0 m/s^3 (raw between -1.5 and 0) takes about 0.1 s for each 0.1 m/s^2 of level, and the raised accel_cap makes
  # that longer. Either of s, need = 0 is off. The lift-off CAN override item 3's gentle fall: the anticipation alone never starts it (it is
  # not in the demand), but when the planner's bound or the law's own request asks for real braking while the anticipation is active, the
  # lift-off wins over ant_jerk (field 0.5 -> the lift-off rate, the request reaches 0 in accel_liftoff_s).
  accel_liftoff_s: float = 0.0
  accel_liftoff_need: float = 0.0
  accel_liftoff_n: int = 1
  # item 3, early gentle braking (anticipation): ant_k > 0 on. Request = -ant_k x the constant deceleration that closes the gap to the
  # reference distance of the lead's speed, from need ant_start up; deepest ant_floor; the distance left counts at least ant_dmin;
  # ant_jerk: the lower jerk limit while this request is the lower one and above -1.2
  ant_k: float = 0.0
  ant_start: float = 0.25
  ant_floor: float = -1.2
  ant_dmin: float = 8.0
  ant_jerk: float = 0.7
  ant_hold_s: float = 0.0
  # item 4, soft stop: stop_end_a > 0 on. While the car comes to a stop behind a standing target (target speed below stop_lead_v) below
  # stop_soft_v, the deepest braking falls linearly from stop_hi_a at stop_soft_v to stop_end_a at the StopReq speed (the release before the
  # stop); it is lifted to stop_plan x the constant deceleration that stops at the stop_d_floor gap when that needs more (safety); the room
  # for that stop is the gap minus stop_d_floor minus stop_lag_s x the closing speed (the car's reaction time).
  # stop_ref_shift: reference distance added behind a standing lead (falls to 0 at the lead speed stop_shift_v), so the car brakes
  # earlier and stops as far back as before. stopreq_v: the speed at which StopReq is set
  stop_end_a: float = 0.0
  stop_hi_a: float = 1.4
  stop_soft_v: float = 3.0
  stop_d_floor: float = 3.0
  stop_lag_s: float = 0.5
  stop_plan: float = 1.2
  stop_lead_v: float = 1.0
  stop_ref_shift: float = 0.0
  stop_shift_v: float = 3.0
  stopreq_v: float = 0.85
  # item 5, smoothness. Neither lever makes braking weaker or later than the law's own ramp (tuning.py).
  # rel_jerk > 0 on (soft release): while the brake is on (aReqValue < 0) and the request rises, the rise rate is at most
  # max(rel_jerk, depth / t) m/s^3, depth = the deepest request of this brake: the unit's own release limit (2.5-5 m/s^3 while the request
  # is still negative) is cut. t = rel_time s while a target is present and the law still asks for 0.3 m/s^2 of braking or more (the brake only
  # eases); t = 1 s otherwise (the lead is gone, or the law asks to accelerate): that release ends within 1 s. It only keeps the brake on longer.
  rel_jerk: float = 0.0
  rel_time: float = 1.0
  # item 6, the network's own command (CC.actuators.accel, openpilot's planner): net_mode 0 off (the copy), 2 plain minimum (controller 4;
  # the value 1 is retired). Mode 2: the planner's request is always one more upper bound on aReqRaw (before the law's ramp, so the hand-over
  # keeps the ramp's jerk limits): the literal minimum. It is a bound, never a floor, so the controller is never weaker than without it. This
  # keeps what only the network does (a slow-down for a curve, a red light, a stop sign).
  # net_stop_hold: while the planner is in its stopping state (v < 0.3 m/s), StopReq is set below stopreq_v with no target and a request
  # below 0, and released when the planner leaves stopping and the request is above 0.05, or on gas.
  net_mode: int = 0
  net_stop_hold: bool = False
  # item 7, the car's limit for the falling request (12-19, user's decision: margin below the car's own unit, whose highest JerkLowerLimit
  # in a hard brake is 4.3, and openpilot's own 5.0): jerk_lower_max > 0 caps every JerkLowerLimit that the law reports AND the real fall rate
  # of the request, on every path (the jerk table, the early gentle braking, the lift-off, urgent braking). The lift-off then takes
  # level / jerk_lower_max seconds to reach 0 where its time is longer than accel_liftoff_s allows (above 1.0 m/s^2 of level at 4.0). 0 = off (the copy).
  jerk_lower_max: float = 0.0
  # item 8, urgent braking (controller 4 only, see openpilot/sunnypilot/selfdrive/controls/lib/stock_acc_urgency.py): the planner sends
  # CarControlSP.urgency u (0 to 1) from the model's hardest planned braking. While u > 0 and the request falls below 0, the lower jerk limit is
  # the table's value raised toward urgent_jl by u (jl = table + u x (urgent_jl - table)); u = 1 gives urgent_jl (at most jerk_lower_max).
  # urgent = False: u is not read at all. Controller 4 starts with it on (controller.py); the live tune key "urgent": false is the kill switch
  # (the planner reads the same key: it does not lower the request and sends u = 0). Controller 2 never gets it (controller.py).
  urgent: bool = False
  urgent_jl: float = 4.0  # m/s^3

  # item 9, extra smoothness inside the tolerance band (controller 4, bars 3-4), on the rise side only. The band of bar b = the following distances
  # that are closer to bar b's reference distance than to the neighbouring bars' (between the midpoints to bars b-1 and b+1 at the speed; bar 4 has
  # no bar 5: its upper edge mirrors its lower half-width). Inside it the request gets two tighter limits (each tuple is per bar 1-4: 0 = off for
  # that bar, () = off, bar 1 always 0): band_cap = highest positive request (m/s^2), band_ju = highest rate of rise of the request (m/s^3; this
  # also slows the release of a brake: the brake stays on a little longer, never shorter). There is no limit on the braking side (user decision of 12-20;
  # a limit there costs 0.4-0.6 m of the smallest gap in a hard stop of the lead): the band does not act on it directly. Through the ramp state that a
  # slowed release leaves behind, a later release of a brake can differ slightly from the law without the band (DESIGN.md section 10).
  # The limits fade in over band_enter_s (a new lead, entering the band, a start, a gas override)
  # and out AT ONCE on any sign of a need for more: the gap outside the band by band_fade x the half-width, closing on the lead (the deceleration
  # that stops the closing before the band's lower edge, against 0.5 m/s^2), the lead braking (acceleration below -0.4, none at -0.9), an ego
  # below 7-10 m/s or a lead below 2-4 m/s, urgent braking (urgency > 0) and any bound (the network's request, the anticipation) that asks for
  # more braking than the law. Bars 1-2, stops and hard braking are as before. Design and numbers: untracked/stockacc_build/smooth_band/DESIGN.md
  band_cap: tuple[float, ...] = ()
  band_ju: tuple[float, ...] = ()
  band_fade: float = 0.25
  band_enter_s: float = 2.0

  # item 10, softer light braking at bar 4 (controller 4, the tuned set only; user decision of 12-20, option "B" of untracked/stockacc_build/decel_band).
  # decel_soft is the master switch (the live tune key "decel_soft": false turns the whole item off). brk_k (per bar, 0 = off, bars 1-3 always 0):
  # a braking request b (= -request) lighter than 1.5 m/s^2 is lowered to b (1 - brk_k w s(b)), s = 1 up to 0.8, falling to 0 at 1.5. brk_jl (per bar, 0 = off,
  # bars 1-3 always 0): the highest rate of fall of the request (m/s^3) while the law's own request is lighter than 0.6 m/s^2 of braking, lowered toward this
  # value by the weight w. w is the band's kind of weight (tuning.py brake_weight): 1 while the car sits close to the bar's reference distance and nothing
  # asks for more braking, 0 at once on any sign of a need (closing, a braking lead, any urgency, a lower request from the network or the anticipation).
  # The network's and the anticipation's own requests are never softened and the fall-rate limit never acts while one of them is the lowest request
  # (law.py); braking deeper than 1.5 m/s^2 is never changed. Design and numbers: untracked/stockacc_build/decel_build/DESIGN.md
  decel_soft: bool = False
  brk_k: tuple[float, ...] = ()
  brk_jl: tuple[float, ...] = ()

  # item 11, the ease of a HARD brake before a stop (the tuned set only; user decision of 12-21). hard_ease_j > 0 on: once the request reached -3.0 m/s^2
  # behind a standing target (below 8 m/s), the brake is let go from a higher speed on and at a planned rate, not at the table's 5.0 m/s^3 below stop_soft_v.
  # hard_ease_j: the rate (m/s^3) that the ease is planned with; hard_ease_d: the gap (m) it aims at. Above stop_soft_v only the law's own request is eased
  # (never the planner's or the urgent rule's), below it the request is never above item 4's floor. Rules and constants: tuning.py hard_ease; numbers:
  # untracked/c3x_logs_2026-12-21/analysis_smooth/design_C. It needs item 4 (stop_end_a > 0).
  hard_ease_j: float = 0.0
  hard_ease_d: float = 6.5

  # the last step before the cruise frame (shaping.py; the tuned set only, decided 12-21). raw_to_value: the sent aReqRaw is never above the sent
  # aReqValue (the car speeds up toward aReqRaw). release_start: after an accelerator release aReqValue continues from the car's own acceleration
  # when the target is above 0. Each is its own kill switch (the live tune keys "raw_to_value", "release_start": false = off).
  raw_to_value: bool = False
  release_start: bool = False

  # limits of the cruise frame fields
  accel_min: float = CarControllerParams.ACCEL_MIN  # m/s^2, also the panda's limit for aReqRaw and aReqValue
  accel_max: float = CarControllerParams.ACCEL_MAX
  jerk_max: float = 12.7  # m/s^3, JerkUpperLimit / JerkLowerLimit field range (7 bits x 0.1)
  comfort_max: float = 1.26  # m/s^2, ComfortBandUpper / ComfortBandLower field range (6 bits x 0.02)


DEFAULT_PARAMS = StockAccParams(hard_brake_v5=True)  # law version 5 (user decision 12-18); hard_brake_v5=False = law version 4, the copy as frozen

# the tuned controller's set (inherits hard_brake_v5 from the copy); the tuning features and their values come here (see the RULE above)
TUNED_PARAMS = replace(
  DEFAULT_PARAMS,
  # following distance (user decision 12-20; 12-19 had 1/3 + 2/3, 1/2 + 1/2 and stock 4 alone for levels 2-4):
  # level 1 = stock 1; level 2 = 44 % stock 1 + 56 % stock 2; level 3 = 36 % stock 2 + 64 % stock 3; level 4 = 50 % stock 3 + 50 % stock 4
  # (time gaps at 25 / 45 / 65 mph, level 3 'flat': 1.48 / 1.37 / 1.35 s, 1.92 / 1.85 / 1.83 s, 2.37 / 2.49 / 2.47 s)
  gap_mix=((1.0, 0.0, 0.0, 0.0), (0.44, 0.56, 0.0, 0.0), (0.0, 0.36, 0.64, 0.0), (0.0, 0.0, 0.5, 0.5)),
  # level 3 always uses stock level 3's "flat" profile (the level-3 distance of the drive's start), also after the driver changed the
  # gap level in the drive (the copy's 'auto' switches to the "rise" profile then)
  gap3_profile='flat',
  # camera fusion on: both cameras, taken after 0.3 s, up to 200 m with the radar and one camera in agreement
  fuse_cameras=True,
  fuse_car_camera=True,
  fuse_far_take_m=200.0,
  fuse_keep_s=1.5,
  fuse_stand_confirm=True,
  # item 2, gradual acceleration: lower positive jerk, an S-curve start, a cap on the request that falls with speed
  accel_ju_scale=0.75,
  accel_snap=0.6,
  accel_cap=(2.0, 1.8, 1.5, 1.3),  # raised 12-19 (was 1.6 / 1.5 / 1.2 / 1.0): the climb is slow now, so it may go higher later
  # rise rate at most 0.22 m/s^3 at every level up to 1.0 (a_lo, a_hi only matter when j1 differs from j0): the request gains about 0.2 m/s^2
  # in the first second and 0.4 in the second. Estimated chance of an engine rev-up in a start: 59 % -> 21 % (6 s window; accel_start_jerk
  # study in untracked/stockacc_build/accel_start). Faster, 23 %: [0.22, 0.5, 0.30, 1.2]
  accel_start_jerk=(0.22, 0.5, 0.22, 1.0),
  accel_launch_v=4.5,  # a launch from a stop is exempt below about 10 mph (user decision 12-19)
  accel_launch_snap=1.2,  # and uses the S curve of before (1.2): the standing start behind a lead is then as it was (10 mph at 6.8 s)
  # lift-off (12-19, the user's decision after the review of the raised cap): when the law's own demand is below -0.5 m/s^2 for 3 law frames
  # (60 ms) while the request is above 0, the request falls to 0 within 0.25 s (rate = level / 0.25, 6 m/s^3 from 1.5; the field says 5.0 at most).
  # Closed loop (28 braking scenes, 8-24 m/s): the request crosses 0 no later than before the raised cap (+0.02 s at most, in 1 scene); the 3 frames
  # cost 0.4 m of minimum gap on average against a lift-off at once (worst scene 0.7 m). Replay of 2.5 h of law frames (1.8 h with long control;
  # untracked/stockacc_build/accel_start/dip_an.py): a demand below -0.5 with a positive request began 13 times with the gated net bound and
  # 13 times in the law's own request; a brake (request below -0.3 within 3 s) followed in 11 and 9. The rest: one 1-frame dip (filtered), dips of
  # 20 and 30 frames (0.4 and 0.6 s) with no brake after them, and two long demands where the request stayed above -0.3. No dip of 2 to 19 frames
  # was recorded; the shortest brake lasted 30 frames.
  accel_liftoff_n=3,
  accel_liftoff_s=0.25,
  accel_liftoff_need=0.5,
  # item 3, early gentle braking
  ant_k=1.0,
  ant_start=0.10,
  ant_floor=-1.2,
  ant_dmin=8.0,
  ant_jerk=0.5,
  ant_hold_s=0.5,
  # item 4, soft stop
  stop_end_a=0.30,
  stop_hi_a=1.8,
  stop_soft_v=3.0,
  stop_d_floor=3.0,
  stop_lag_s=0.65,
  stop_plan=1.8,
  stop_ref_shift=1.0,
  stop_shift_v=3.0,
  # item 5, smoothness
  rel_jerk=0.5,
  rel_time=2.0,
  # item 6, the network's own command: the plain minimum with the planner's request, and the network's stop hold
  net_mode=2,
  net_stop_hold=True,
  # item 7: no JerkLowerLimit and no fall of the request above 4.0 m/s^3 (user decision 12-19: margin below the car's own 4.3). The jerk table's
  # own highest value is 3.7. Urgent braking (item 8) stays off here: controller.py turns it on for controller 4 only.
  jerk_lower_max=4.0,
  urgent_jl=4.0,
  # item 9: extra smoothness in the tolerance band of bars 3 and 4 (controller 4), the rise side only: a cap on the positive request and on its rate
  # of rise / the release of a brake. Bar 3: cap 0.35 m/s^2 (the 89th percentile of the positive request in 8 min of controller 4's bar-3 band),
  # rise rate 0.25 m/s^3 (92nd percentile); bar 4: 0.30 and 0.20 (tighter: 84th and 86th percentile of the bar-3 data; bar 4 has no controller-4 data
  # yet). No limit on the braking side (user decision of 12-20), see untracked/stockacc_build/smooth_band/DESIGN.md.
  band_cap=(0.0, 0.0, 0.35, 0.30),
  band_ju=(0.0, 0.0, 0.25, 0.20),
  # item 10: softer light braking at bar 4 only (option "B", user decision of 12-20): 30 % off a braking request lighter than 0.8 m/s^2, fading out to
  # nothing at 1.5; the fall of the request limited to 0.30 m/s^3 while the law's own request is lighter than 0.6 m/s^2 of braking
  decel_soft=True,
  brk_k=(0.0, 0.0, 0.0, 0.3),
  brk_jl=(0.0, 0.0, 0.0, 0.3),
  # item 11: the ease of a hard brake before a stop, on (user decision of 12-21). 1.7: grid search of the study (the car's jerk comes out at 1.3 to 1.6
  # times this rate); 6.5 m: the grid value whose stops end nearest to those without the item
  hard_ease_j=1.7,
  hard_ease_d=6.5,
  # the last step before the cruise frame (shaping.py)
  raw_to_value=True,
  release_start=True,
)


# *** live tuning (controller 4 only) ***
# The param HyundaiStockAccTune holds a JSON object, for example {"speed_profile": "B", "accel_max": 1.5}. At card start its keys
# replace the fields of TUNED_PARAMS. A key that is not in TUNABLE, has the wrong type or lies outside its range is ignored (the
# built-in value stays) with one error line that names the key. Nothing here can fault the car. The copy (controller 2) never reads it.
# Not tunable: the radar and input fault timing (radar_stale_s, radar_fault_s, input_recover_s): they guard against a
# silent radar and change only with the code; accel_min and jerk_max (below).

def _bool() -> Callable[[Any], bool]:
  def check(v):
    if not isinstance(v, bool):
      raise ValueError("not true or false")
    return v
  return check


def _float(lo: float, hi: float) -> Callable[[Any], float]:
  def check(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
      raise ValueError("not a number")
    if not math.isfinite(v):
      raise ValueError("not finite")
    if not lo <= v <= hi:
      raise ValueError(f"outside [{lo}, {hi}]")
    return float(v)
  return check


def _any_of(*checks: Callable[[Any], float]) -> Callable[[Any], float]:
  def check(v):
    err = ValueError("no check")
    for c in checks:
      try:
        return c(v)
      except ValueError as e:
        err = e
    raise err
  return check


def _choice(*choices: str) -> Callable[[Any], str]:
  def check(v):
    if v not in choices or not isinstance(v, str):
      raise ValueError(f"not one of {list(choices)}")
    return v
  return check


def _int(lo: int, hi: int) -> Callable[[Any], int]:
  def check(v):
    if isinstance(v, bool) or not isinstance(v, int):
      raise ValueError("not a whole number")
    if not lo <= v <= hi:
      raise ValueError(f"outside [{lo}, {hi}]")
    return v
  return check


def _gap_mix() -> Callable[[Any], tuple[tuple[float, ...], ...]]:
  def check(v):
    if not isinstance(v, list) or len(v) != 4 or any(not isinstance(r, list) or len(r) != 4 for r in v):
      raise ValueError("not 4 rows of 4 numbers")
    rows = []
    for row in v:
      w = [_float(0.0, 1.0)(x) for x in row]
      total = sum(w)
      if abs(total - 1.0) > 0.01:
        raise ValueError("a row does not sum to 1")
      rows.append(tuple(x / total for x in w) if abs(total - 1.0) > 1e-9 else tuple(w))
    return tuple(rows)
  return check


def _cap_tuple(lo: float, hi: float) -> Callable[[Any], tuple[float, ...]]:
  """[] (off) or four numbers in [lo, hi], the cap at 0 / 5 / 15 / 30 m/s"""
  def check(x: Any) -> tuple[float, ...]:
    if isinstance(x, str) or not isinstance(x, (list, tuple)):
      raise ValueError("want a list of 4 numbers or []")
    if len(x) == 0:
      return ()
    if len(x) != 4:
      raise ValueError("want 4 numbers (0/5/15/30 m/s) or []")
    return tuple(_float(lo, hi)(v) for v in x)
  return check


def _start_jerk_tuple() -> Callable[[Any], tuple[float, ...]]:
  """[] (off) or (j0, a_lo, j1, a_hi): the rise rate bound at a request of a_lo and below (m/s^3), the request level a_lo (m/s^2), the
  bound at a_hi and above, the level a_hi (a_hi at least 0.1 above a_lo)"""
  def check(x: Any) -> tuple[float, ...]:
    if isinstance(x, str) or not isinstance(x, (list, tuple)):
      raise ValueError("want a list of 4 numbers or []")
    if len(x) == 0:
      return ()
    if len(x) != 4:
      raise ValueError("want 4 numbers (j0, a_lo, j1, a_hi) or []")
    j0, a_lo, j1, a_hi = (_float(lo, hi)(v) for v, (lo, hi) in zip(x, ((0.1, 1.5), (0.0, 1.5), (0.1, 1.5), (0.1, 2.0)), strict=True))
    if a_hi < a_lo + 0.1 - 1e-9:
      raise ValueError("a_hi is below a_lo + 0.1")
    return (j0, a_lo, j1, a_hi)
  return check


def _bar_tuple(lo: float, hi: float) -> Callable[[Any], tuple[float, ...]]:
  """[] (off) or four numbers, one per bar 1-4: 0 (off for the bar) or in [lo, hi]; bar 1 must be 0"""
  def check(x: Any) -> tuple[float, ...]:
    if isinstance(x, str) or not isinstance(x, (list, tuple)):
      raise ValueError("want a list of 4 numbers (bars 1-4) or []")
    if len(x) == 0:
      return ()
    if len(x) != 4:
      raise ValueError("want 4 numbers (bars 1-4) or []")
    out = tuple(_any_of(_float(0.0, 0.0), _float(lo, hi))(v) for v in x)
    if out[0] != 0.0:
      raise ValueError("bar 1 has no band: its entry must be 0")
    return out
  return check


def _bar4_tuple(lo: float, hi: float) -> Callable[[Any], tuple[float, ...]]:
  """[] (off) or four numbers, one per bar 1-4: bars 1-3 must be 0 (item 10 acts at bar 4 only: the analysis showed that bar 3 cannot take it), bar 4
  is 0 (off) or in [lo, hi]"""
  def check(x: Any) -> tuple[float, ...]:
    out = _bar_tuple(lo, hi)(x)
    if any(v != 0.0 for v in out[:3]):
      raise ValueError("only bar 4 can be set: the entries of bars 1-3 must be 0")
    return out
  return check


# field name -> function that returns the checked (and converted) value or raises ValueError with the reason
TUNABLE: dict[str, Callable[[Any], Any]] = {
  "cluster_from_selector": _bool(),
  "speed_profile": _choice("A", "B"),
  "gap3_profile": _choice("auto", "rise", "flat"),
  "hold_without_target": _bool(),
  "hard_brake_v5": _bool(),
  "camera_stale_s": _float(0.2, 1.0),
  "gap_mix": _gap_mix(),
  "fuse_cameras": _bool(),
  "fuse_car_camera": _bool(),
  "fuse_take_s": _float(0.1, 1.0),
  "fuse_far_take_m": _float(120.0, 204.0),  # the radar's range (LONG_DIST 204 m)
  "fuse_far_sensors": _int(2, 3),
  "fuse_keep_s": _float(0.5, 3.0),
  "fuse_stand_confirm": _bool(),
  # accel_min and jerk_max are not tunable: a higher accel_min caps braking (also the driver-monitoring forced deceleration) and
  # leaves the law's ramp deeper than the output; braking changes come as their own features
  "accel_max": _float(0.2, CarControllerParams.ACCEL_MAX),
  # tuning of the law (tuning.py): ranges are the span in which each was simulated and judged safe; a value at a limit is a valid tune
  "accel_ju_scale": _float(0.4, 1.0),
  "accel_snap": _float(0.0, 3.0),  # 0 = off
  "accel_cap": _cap_tuple(0.6, 2.0),
  "accel_start_jerk": _start_jerk_tuple(),  # [] = off; [j0, a_lo, j1, a_hi]
  "accel_launch_v": _any_of(_float(0.0, 0.0), _float(1.0, 8.0)),  # m/s, 0 = no exemption of launches from a stop
  "accel_launch_snap": _any_of(_float(0.0, 0.0), _float(0.3, 3.0)),  # m/s^4, 0 = accel_snap
  "accel_liftoff_s": _any_of(_float(0.0, 0.0), _float(0.15, 1.5)),  # s, 0 = no lift-off
  "accel_liftoff_need": _any_of(_float(0.0, 0.0), _float(0.05, 1.5)),  # m/s^2: the law's own request below minus this starts it, 0 = off
  "accel_liftoff_n": _int(1, 10),  # law frames (20 ms) that the need must hold before the lift-off starts; 1 = at once
  "ant_k": _float(0.0, 1.5),  # 0 = off
  "ant_start": _float(0.05, 0.4),
  "ant_floor": _float(-1.5, -0.3),  # never below the law's own braking: the anticipation is only the minimum of the two
  "ant_dmin": _float(5.0, 20.0),
  "ant_jerk": _float(0.3, 1.0),
  "ant_hold_s": _float(0.0, 0.5),  # the target history of the law is 0.5 s long: more would never be reached
  "stop_end_a": _float(0.0, 0.8),  # 0 = off
  "stop_hi_a": _float(1.4, 2.5),
  "stop_soft_v": _float(1.5, 4.0),
  "stop_d_floor": _float(3.0, 4.0),
  "stop_lag_s": _float(0.3, 0.8),
  "stop_plan": _float(1.0, 2.0),
  "stop_lead_v": _float(0.3, 2.0),
  "stop_ref_shift": _float(0.0, 3.0),  # 4.0 removes the stop hold
  "stop_shift_v": _float(1.5, 10.0),
  "rel_jerk": _any_of(_float(0.0, 0.0), _float(0.1, 3.0)),  # 0 = off, else 0.1 or more
  "rel_time": _float(1.0, 3.0),  # the easing of a brake that the law still asks for takes at least this long; never below 1 s
  "comfort_max": _float(0.0, 1.26),
  # item 6: the network's own command (net_mode is not tunable: controller 4 always takes the plain minimum)
  "net_stop_hold": _bool(),
  # item 7 / 8: jerk_lower_max is not tunable (the 4.0 limit is a rule, not a tuning). urgent is the kill switch of controller 4's urgent braking
  "urgent": _bool(),
  "urgent_jl": _float(1.0, 4.0),
  # item 9: the band's limits per bar (bars 2-4), the fade outside the band, the time to fade the limits in
  "band_cap": _bar_tuple(0.2, 1.0),
  "band_ju": _bar_tuple(0.15, 1.0),
  "band_fade": _float(0.1, 1.0),
  "band_enter_s": _float(0.5, 5.0),
  # item 10: the softer light braking of bar 4. decel_soft is its kill switch; brk_k / brk_jl are for bar 4 only (bars 1-3 must be 0)
  "decel_soft": _bool(),
  "brk_k": _bar4_tuple(0.0, 0.5),
  "brk_jl": _bar4_tuple(0.2, 1.0),
  # item 11: the ease of a hard brake before a stop. hard_ease_j 0 is its kill switch
  "hard_ease_j": _any_of(_float(0.0, 0.0), _float(1.0, 3.0)),
  "hard_ease_d": _float(5.5, 7.5),
  # the last step before the cruise frame (shaping.py): one kill switch each
  "raw_to_value": _bool(),
  "release_start": _bool(),
}


# keys of the live tune that only the planner reads (controller 4's stop-point target and early braking, stock_acc_stop_target.py in the
# superproject): the card side checks their type (an error line for a wrong one) and changes nothing
PLANNER_KEYS: dict[str, Callable[[Any], Any]] = {
  "stop_target": _bool(),
  "early_brake": _bool(),
  "urgent_release": _bool(),  # the hold and the slow rise after urgent braking (stock_acc_urgency.py); "urgent": false switches it off too
  "glide": _bool(),  # the glide before a planned slowdown (stock_acc_glide.py in the superproject)
  "glide_a": _float(0.2, 0.6),  # m/s^2, the level of the glide; a value outside the range gives the default GLIDE_A
  # controller 4's model gate, trigger 'curve drop' (stock_acc_model_gate.py in the superproject). Here only the type: the planner clamps a
  # number outside its range (CURVE_DROP_*_RANGE) and writes the one log line for it
  "curve_drop": _bool(),
  "curve_drop_frac": _float(-math.inf, math.inf),
  "curve_drop_lat": _float(-math.inf, math.inf),
  "curve_lat_only": _bool(),  # TEST mode: the curve drop trigger needs only the lateral acceleration (no planned drop)
  # controller 4's curve speed rule (stock_acc_curve_speed.py in the superproject): type only, the planner clamps (CURVE_SPEED_RANGES)
  "curve_speed": _bool(),
  "curve_speed_lat": _float(-math.inf, math.inf),
  "curve_speed_cap": _float(-math.inf, math.inf),
  "curve_speed_jerk": _float(-math.inf, math.inf),
  "curve_speed_share": _float(-math.inf, math.inf),
  "curve_speed_tol": _float(-math.inf, math.inf),
  "curve_speed_steer": _bool(),  # false = the rule's one fixed limit curve_speed_lat, without the steering table and the allowance
}

GLIDE_A = 0.30  # m/s^2, the level of the glide: about the car's own slowing with the pedals released

# trigger 'curve drop' of the model gate: the defaults and the ranges that the planner clamps a tuned value to
CURVE_DROP_FRAC = 0.08  # the planned drop below the car's speed must exceed this fraction of the speed (and at least 1.0 m/s) ...
CURVE_DROP_LAT = 2.2    # m/s^2, ... while the model's path ahead predicts at least this lateral acceleration
CURVE_DROP_FRAC_RANGE = (0.03, 0.35)
CURVE_DROP_LAT_RANGE = (1.2, 2.8)


def curve_drop_from_tune(text: str | bytes | None) -> tuple[bool, float, float, bool, list[str]]:
  """(on, frac, lat, lat_only, problems) of the model gate's 'curve drop' trigger for this live-tune text: on with the defaults unless the tune
  says otherwise; lat_only ("curve_lat_only", a test mode) is off unless the tune says true. A number outside its range is clamped to it; a value
  of the wrong type, or a tune that is not a JSON object, gives the default.
  problems names each key that was clamped or not readable (the planner logs them in one line). Never raises."""
  on, frac, lat, lat_only, problems = True, CURVE_DROP_FRAC, CURVE_DROP_LAT, False, []
  try:
    if isinstance(text, bytes):
      text = text.decode("utf-8", errors="replace")
    if text is None or not text.strip():
      return on, frac, lat, lat_only, problems
    tune = json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
  except Exception:  # an invalid tune: the defaults (the card's own check writes the error line for the whole text)
    return on, frac, lat, lat_only, problems
  if not isinstance(tune, dict):
    return on, frac, lat, lat_only, problems
  if "curve_drop" in tune:
    if isinstance(tune["curve_drop"], bool):
      on = tune["curve_drop"]
    else:
      problems.append("curve_drop: not true or false, default true")
  if "curve_lat_only" in tune:
    if isinstance(tune["curve_lat_only"], bool):
      lat_only = tune["curve_lat_only"]
    else:
      problems.append("curve_lat_only: not true or false, default false")
  out = {"curve_drop_frac": frac, "curve_drop_lat": lat}
  for key, (lo, hi) in (("curve_drop_frac", CURVE_DROP_FRAC_RANGE), ("curve_drop_lat", CURVE_DROP_LAT_RANGE)):
    if key not in tune:
      continue
    v = tune[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and not math.isfinite(v)):
      problems.append(f"{key}: not a finite number, default {out[key]}")
    elif not lo <= v <= hi:
      out[key] = float(min(max(v, lo), hi))  # (a huge whole number compares without conversion)
      problems.append(f"{key}: outside [{lo}, {hi}], clamped to {out[key]}")
    else:
      out[key] = float(v)
  return on, out["curve_drop_frac"], out["curve_drop_lat"], lat_only, problems


# the curve speed rule: key -> (default, range the planner clamps a tuned value to). lat: the lateral acceleration allowed in a curve (m/s^2),
# cap: the strongest braking the rule asks (m/s^2), jerk: the most its request changes (m/s^3), share: the part of the car's steering (the learned
# lateral acceleration factor at the speed) that a curve ahead may need, tol: the part more that the road right ahead (up to 0.5 s) may need
# (the jerk stops at 1.5: the car controller lets a braking request fall at 1.0 m/s^3 down to 1.5 m/s^2 and at 1.4 to 1.9 below that, so a faster
# planner request would only run ahead of the car)
CURVE_SPEED_RANGES = {"curve_speed_lat": (1.8, (1.4, 2.4)), "curve_speed_cap": (2.0, (0.5, 2.5)), "curve_speed_jerk": (1.0, (0.5, 1.5)),
                      "curve_speed_share": (0.80, (0.60, 0.95)), "curve_speed_tol": (0.10, (0.0, 0.20))}


def curve_speed_from_tune(text: str | bytes | None) -> tuple[bool, float, float, float, float, float, bool, list[str]]:
  """(on, lat, cap, jerk, share, tol, steer, problems) of the curve speed rule for this live-tune text: OFF unless the tune says
  {"curve_speed": true}; steer (the limit by the steering table) is on unless the tune says {"curve_speed_steer": false}; the numbers
  as for curve_drop_from_tune (a number outside its range is clamped, a wrong type gives the default; problems names each). Never raises."""
  on, steer, problems = False, True, []
  out = {key: default for key, (default, _) in CURVE_SPEED_RANGES.items()}
  try:
    if isinstance(text, bytes):
      text = text.decode("utf-8", errors="replace")
    if text is None or not text.strip():
      return on, *out.values(), steer, problems
    tune = json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
  except Exception:  # an invalid tune: the defaults (the card's own check writes the error line for the whole text)
    return on, *out.values(), steer, problems
  if not isinstance(tune, dict):
    return on, *out.values(), steer, problems
  if "curve_speed" in tune:
    if isinstance(tune["curve_speed"], bool):
      on = tune["curve_speed"]
    else:
      problems.append("curve_speed: not true or false, default false")
  if "curve_speed_steer" in tune:
    if isinstance(tune["curve_speed_steer"], bool):
      steer = tune["curve_speed_steer"]
    else:
      problems.append("curve_speed_steer: not true or false, default true")
  for key, (_, (lo, hi)) in CURVE_SPEED_RANGES.items():
    if key not in tune:
      continue
    v = tune[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and not math.isfinite(v)):
      problems.append(f"{key}: not a finite number, default {out[key]}")
    elif not lo <= v <= hi:
      out[key] = float(min(max(v, lo), hi))  # (a huge whole number compares without conversion)
      problems.append(f"{key}: outside [{lo}, {hi}], clamped to {out[key]}")
    else:
      out[key] = float(v)
  return on, *out.values(), steer, problems


def urgent_release_from_tune(text: str | bytes | None) -> bool:
  """Whether the planner holds the request after urgent braking (StockAccUrgentRelease) for this live-tune text: on unless the tune says
  {"urgent_release": false}. An invalid or missing tune, or a value that is not true / false, gives the default (on). Never raises."""
  try:
    if isinstance(text, bytes):
      text = text.decode("utf-8", errors="replace")
    if text is None or not text.strip():
      return True
    tune = json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
  except Exception:  # an invalid tune: the default (the card's own check writes the error line for the whole text)
    return True
  return not (isinstance(tune, dict) and tune.get("urgent_release") is False)


def glide_from_tune(text: str | bytes | None) -> tuple[bool, float]:
  """(on, level in m/s^2) of the planner's glide before a planned slowdown (StockAccGlide) for this live-tune text: on unless the tune says
  {"glide": false}, the level GLIDE_A unless it says {"glide_a": 0.2 to 0.6}. An invalid or missing tune or value gives the default. Never raises."""
  try:
    if isinstance(text, bytes):
      text = text.decode("utf-8", errors="replace")
    if text is None or not text.strip():
      return True, GLIDE_A
    tune = json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
  except Exception:  # an invalid tune: the default (the card's own check writes the error line for the whole text)
    return True, GLIDE_A
  if not isinstance(tune, dict):
    return True, GLIDE_A
  try:
    level = PLANNER_KEYS["glide_a"](tune.get("glide_a", GLIDE_A))
  except Exception:  # not a number, or outside the range (a huge whole number: OverflowError)
    level = GLIDE_A
  return tune.get("glide") is not False, level


def planner_switches_from_tune(text: str | bytes | None) -> tuple[bool, bool]:
  """(stop_target, early_brake) for this live-tune text: both on unless the tune says false for the key. The planner asks this of the param
  HyundaiStockAccTune at its start. An invalid or missing tune, or a value that is not true / false, gives the default (on) for that key."""
  out = {"stop_target": True, "early_brake": True}
  if isinstance(text, bytes):
    text = text.decode("utf-8", errors="replace")
  if text is None or not text.strip():
    return True, True
  try:
    tune = json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
  except Exception:  # RecursionError and others: the default
    return True, True
  if isinstance(tune, dict):
    for key in out:
      if key in tune and isinstance(tune[key], bool):
        out[key] = tune[key]
  return out["stop_target"], out["early_brake"]


def urgent_from_tune(text: str | bytes | None) -> bool:
  """Whether controller 4's urgent braking is on for this live-tune text: on unless the tune says {"urgent": false}. The planner and the car
  controller both ask this of the param HyundaiStockAccTune at their start, so they agree. An invalid or missing tune gives the default (on)."""
  return apply_live_tune(replace(TUNED_PARAMS, urgent=True), text).urgent


def apply_live_tune(base: StockAccParams, text: str | bytes | None) -> StockAccParams:
  """base with the keys of the JSON text that are valid; every other key is ignored with one error line. Never raises: any
  failure (deep nesting, huge numbers, ...) gives base and one error line with key <json>."""
  try:
    return _apply_live_tune(base, text)
  except Exception as e:  # RecursionError, OverflowError, MemoryError ...: the car must start
    carlog.error({"event": "stock-like cruise tune ignored", "key": "<json>", "reason": f"{type(e).__name__}: {str(e)[:100]}"})
    return base


def _apply_live_tune(base: StockAccParams, text: str | bytes | None) -> StockAccParams:
  if isinstance(text, bytes):
    text = text.decode("utf-8", errors="replace")
  if text is None or not text.strip():
    return base

  def reject(constant):  # json accepts NaN / Infinity by default
    raise ValueError(f"not allowed: {constant}")

  try:
    tune = json.loads(text, parse_constant=reject)
    if not isinstance(tune, dict):
      raise ValueError("not a JSON object")
  except ValueError as e:
    carlog.error({"event": "stock-like cruise tune ignored", "key": "<json>", "reason": str(e)})
    return base
  valid = {f.name for f in fields(base)}
  changes = {}
  for key, value in tune.items():
    if key in PLANNER_KEYS:
      try:
        PLANNER_KEYS[key](value)
      except Exception as e:  # a huge int raises OverflowError in math.isfinite (curve_drop_frac / curve_drop_lat)
        carlog.error({"event": "stock-like cruise tune ignored", "key": key, "reason": str(e) if isinstance(e, ValueError) else type(e).__name__})
      continue
    check = TUNABLE.get(key)
    if check is None or key not in valid:
      carlog.error({"event": "stock-like cruise tune ignored", "key": key,
                    "reason": "not tunable" if key in valid else "unknown key"})
      continue
    try:
      changes[key] = check(value)
    except Exception as e:  # a huge int raises OverflowError in math.isfinite
      carlog.error({"event": "stock-like cruise tune ignored", "key": key, "reason": str(e) if isinstance(e, ValueError) else type(e).__name__})
  return replace(base, **changes) if changes else base
