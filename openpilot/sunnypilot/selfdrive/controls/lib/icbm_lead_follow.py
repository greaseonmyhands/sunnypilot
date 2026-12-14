"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Lead following for Intelligent Cruise Button Management (ICBM).

On cars without openpilot longitudinal control, the planner still runs the long MPC against
radarState leads every cycle; its plan just drives nothing. This turns that plan into an extra
target for ICBM's set speed: the plan speed T_LOOKAHEAD seconds ahead, used only while the plan is
lead-limited. It can only LOWER the target, never raise it above the driver's own set speed.
Lowering applies at once; raising back is rate-limited with a deadband so a wobbling lead does not
make the set speed chatter.

At the floor: the PCM will not hold a set speed below 24 mph. If the set speed is already there and the
lead-limited plan still wants slower, holding 24 would keep driving at a slower car, so request a cruise
cancel instead (after CANCEL_DEBOUNCE_S, so a one-frame lead flicker does not drop cruise). The driver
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
INACTIVE = math.inf
LEAD_FOLLOW_PARAM = "IntelligentCruiseButtonManagementLeadFollow"
CANCEL_SET_SPEED = 24.5 * CV.MPH_TO_MS  # m/s: set speed at/below this counts as "already at the 24 mph floor"
CANCEL_BELOW = 23.5 * CV.MPH_TO_MS  # m/s: plan speed below this means the lead is slower than the floor
CANCEL_DEBOUNCE_S = 0.5


def distance_button_sets_personality(openpilot_longitudinal: bool, pcm_cruise_speed: bool, lead_follow_enabled: bool) -> bool:
  """Whether the steering-wheel distance button cycles the following-distance personality.

  Stock: only with openpilot longitudinal. With ICBM lead following on, the long MPC's lead plan (which uses
  the personality for its following gap) drives the set speed, so the distance button sets that gap too.
  """
  icbm_in_use = not openpilot_longitudinal and not pcm_cruise_speed
  return openpilot_longitudinal or (icbm_in_use and lead_follow_enabled)


class IcbmLeadFollow:
  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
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

    out = self.shadow_v_target
    if desired < out:
      out = desired
    elif desired - out > RAISE_DEADBAND:
      out = min(desired, out + RAISE_RATE * self.dt)

    # at or above the driver's own set speed, lead following has nothing to do
    if out >= v_cruise:
      out = INACTIVE

    self.shadow_v_target = out
    self.active = enabled and out < INACTIVE
    self.output_v_target = out if self.active else INACTIVE

    if desired < CANCEL_BELOW and set_speed <= CANCEL_SET_SPEED:
      self._below_floor_frames += 1
    else:
      self._below_floor_frames = 0
    self.shadow_cancel = self._below_floor_frames >= self._cancel_frames
    self.cancel = enabled and self.shadow_cancel
