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

The would-be target is always computed while engaged (shadow_v_target) so drive logs show what lead
following would have done even with the toggle off.
"""
import math

import numpy as np

from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL

T_LOOKAHEAD = 2.0  # s: plan speed this far ahead becomes the set-speed target
RAISE_RATE = 1.0 * CV.MPH_TO_MS  # m/s per s
RAISE_DEADBAND = 2.0 * CV.MPH_TO_MS  # m/s: smaller increases are held
INACTIVE = math.inf


class IcbmLeadFollow:
  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.shadow_v_target = INACTIVE  # what lead following wants (computed with the toggle off too)
    self.output_v_target = INACTIVE  # what is applied (INACTIVE unless enabled and limiting)
    self.active = False

  def reset(self) -> None:
    self.shadow_v_target = INACTIVE
    self.output_v_target = INACTIVE
    self.active = False

  def update(self, enabled: bool, engaged: bool, has_lead: bool, lead_limited: bool,
             plan_t_idxs, plan_speeds, v_cruise: float) -> None:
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
