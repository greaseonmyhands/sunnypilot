"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Lead following for Intelligent Cruise Button Management (ICBM).

On cars without openpilot longitudinal control, the planner still runs the long MPC against
radarState leads every cycle; its plan just drives nothing. This turns that plan into an extra
target for ICBM's set speed: the plan speed T_LOOKAHEAD seconds ahead, used only while the plan is
lead-limited. It can only LOWER the target, never raise it above the driver's own set speed. Small changes either way
are absorbed by a deadband (a larger drop still lowers at once, to follow a genuinely slowing lead);
raises past the deadband are rate-limited. A wobbling lead therefore does not make the set speed chatter.

At the floor: the PCM will not hold a set speed below 24 mph, and below CP.minSteerSpeed lateral is
unavailable (K2XX: 40 mph, the EPS ignores LKA below ~38 mph), so the floor is the higher of the two. If the
set speed is already at the floor and the lead-limited plan still wants slower, holding the floor would keep
driving at a slower car, so request a cruise cancel instead (after CANCEL_DEBOUNCE_S, so a one-frame lead flicker does not drop cruise). The driver
re-engages with RES/SET; nothing here resumes cruise.

The would-be target and cancel are always computed while engaged (shadow_v_target, shadow_cancel) so
drive logs show what lead following would have done even with the toggle off.
"""
import math

import numpy as np

from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL

T_LOOKAHEAD = 2.0  # s: plan speed this far ahead becomes the set-speed target
RAISE_RATE = 1.0 * CV.MPH_TO_MS  # m/s per s
RAISE_DEADBAND = 2.0 * CV.MPH_TO_MS  # m/s: smaller increases are held
LOWER_DEADBAND = 1.0 * CV.MPH_TO_MS  # m/s: smaller decreases are held (lead noise); larger ones still lower at once
INACTIVE = math.inf
LEAD_FOLLOW_PARAM = "IntelligentCruiseButtonManagementLeadFollow"
PCM_FLOOR = 24 * CV.MPH_TO_MS  # m/s: the GM PCM will not hold a set speed below this
FLOOR_MARGIN = 0.5 * CV.MPH_TO_MS  # m/s: set speed within this of the floor counts as at it; plan this far below is slower
CANCEL_DEBOUNCE_S = 0.5


def distance_button_sets_personality(openpilot_longitudinal: bool, pcm_cruise_speed: bool, lead_follow_enabled: bool) -> bool:
  """Whether the steering-wheel distance button cycles the following-distance personality.

  Stock: only with openpilot longitudinal. With ICBM lead following on, the long MPC's lead plan (which uses
  the personality for its following gap) drives the set speed, so the distance button sets that gap too.
  """
  icbm_in_use = not openpilot_longitudinal and not pcm_cruise_speed
  return openpilot_longitudinal or (icbm_in_use and lead_follow_enabled)


def lead_follow_floor(min_steer_speed: float) -> float:
  """Set-speed floor for lead following: the PCM floor, or minSteerSpeed if higher."""
  return max(PCM_FLOOR, min_steer_speed)


class IcbmLeadFollow:
  def __init__(self, dt: float = DT_MDL, floor: float = PCM_FLOOR):
    self.dt = dt
    self.floor = floor  # lowest set speed ICBM will tap down to (max of the PCM floor and minSteerSpeed)
    self.cancel_set_speed = floor + FLOOR_MARGIN  # set speed at/below this counts as already at the floor
    self.cancel_below = floor - FLOOR_MARGIN  # plan speed below this means the lead is slower than the floor
    self.shadow_v_target = INACTIVE  # what lead following wants (computed with the toggle off too)
    self.output_v_target = INACTIVE  # what is applied (INACTIVE unless enabled and limiting)
    self.active = False
    self.shadow_cancel = False  # would request a cruise cancel (computed with the toggle off too)
    self.cancel = False  # cancel actually requested (toggle on)
    self._below_floor_frames = 0
    self._cancel_frames = max(1, round(CANCEL_DEBOUNCE_S / dt))

  def reset(self) -> None:
    self.shadow_v_target = INACTIVE
    self.output_v_target = INACTIVE
    self.active = False
    self.shadow_cancel = False
    self.cancel = False
    self._below_floor_frames = 0

  def update(self, enabled: bool, engaged: bool, has_lead: bool, lead_limited: bool,
             plan_t_idxs, plan_speeds, v_cruise: float, set_speed: float = INACTIVE) -> None:
    if not engaged:
      self.reset()
      return

    desired = INACTIVE
    if has_lead and lead_limited and len(plan_speeds):
      desired = float(np.interp(T_LOOKAHEAD, plan_t_idxs, plan_speeds))

    # Hold target inside [out - LOWER_DEADBAND, out + RAISE_DEADBAND] so a wobbling lead does not chatter
    # the set speed. A drop past the lower deadband still applies at once (follow the slowing lead); a rise
    # past the upper deadband is rate-limited. First acquisition (out == inf) lowers straight to the plan.
    out = self.shadow_v_target
    if desired < out - LOWER_DEADBAND:
      out = desired
    elif desired - out > RAISE_DEADBAND:
      out = min(desired, out + RAISE_RATE * self.dt)

    # at or above the driver's own set speed, lead following has nothing to do
    if out >= v_cruise:
      out = INACTIVE

    self.shadow_v_target = out
    self.active = enabled and out < INACTIVE
    self.output_v_target = out if self.active else INACTIVE

    if desired < self.cancel_below and set_speed <= self.cancel_set_speed:
      self._below_floor_frames += 1
    else:
      self._below_floor_frames = 0
    self.shadow_cancel = self._below_floor_frames >= self._cancel_frames
    self.cancel = enabled and self.shadow_cancel
