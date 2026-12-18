"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import math

from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot.selfdrive.controls.lib.icbm_lead_follow import (
  CANCEL_DEBOUNCE_S, IcbmLeadFollow, LOWER_DEADBAND, RAISE_DEADBAND, RAISE_RATE, T_LOOKAHEAD,
  distance_button_sets_personality, lead_follow_floor,
)

MPH = CV.MPH_TO_MS
V_CRUISE = 70 * MPH


def plan_with_speed_at_lookahead(v):
  """A plan whose speed at T_LOOKAHEAD is v (flat plan)."""
  t_idxs = [0.0, 1.0, T_LOOKAHEAD, 4.0, 10.0]
  return t_idxs, [v] * len(t_idxs)


def step(lf, *, enabled=True, engaged=True, has_lead=True, lead_limited=True, v_plan=50 * MPH, v_cruise=V_CRUISE,
         set_speed=V_CRUISE, n=1):
  t, v = plan_with_speed_at_lookahead(v_plan)
  for _ in range(n):
    lf.update(enabled, engaged, has_lead, lead_limited, t, v, v_cruise, set_speed)
  return lf


class TestIcbmLeadFollow:
  def test_inactive_by_default(self):
    lf = IcbmLeadFollow()
    assert math.isinf(lf.output_v_target)
    assert not lf.active

  def test_lowers_immediately_to_lead_plan(self):
    lf = step(IcbmLeadFollow(), v_plan=50 * MPH)
    assert abs(lf.output_v_target - 50 * MPH) < 1e-6
    assert lf.active

  def test_uses_plan_speed_at_lookahead(self):
    lf = IcbmLeadFollow()
    t_idxs = [0.0, 1.0, T_LOOKAHEAD, 4.0]
    speeds = [60 * MPH, 55 * MPH, 48 * MPH, 40 * MPH]
    lf.update(True, True, True, True, t_idxs, speeds, V_CRUISE)
    assert abs(lf.output_v_target - 48 * MPH) < 1e-6

  def test_never_above_driver_set_speed(self):
    # a lead-limited plan faster than the driver's set speed does nothing
    lf = step(IcbmLeadFollow(), v_plan=V_CRUISE + 5 * MPH)
    assert math.isinf(lf.output_v_target)
    assert not lf.active

  def test_disabled_publishes_shadow_but_does_not_limit(self):
    lf = step(IcbmLeadFollow(), enabled=False, v_plan=50 * MPH)
    assert math.isinf(lf.output_v_target)  # nothing applied
    assert not lf.active
    assert abs(lf.shadow_v_target - 50 * MPH) < 1e-6  # still computed, for the logs

  def test_requires_lead_and_lead_limited(self):
    for kwargs in ({"has_lead": False}, {"lead_limited": False}):
      lf = step(IcbmLeadFollow(), v_plan=50 * MPH, **kwargs)
      assert math.isinf(lf.output_v_target), kwargs

  def test_reset_when_not_engaged(self):
    lf = step(IcbmLeadFollow(), v_plan=50 * MPH)
    step(lf, engaged=False)
    assert math.isinf(lf.output_v_target)
    assert math.isinf(lf.shadow_v_target)

  def test_raise_is_rate_limited(self):
    lf = step(IcbmLeadFollow(), v_plan=50 * MPH)
    step(lf, v_plan=60 * MPH, n=int(1.0 / DT_MDL))  # 1 s
    expected = 50 * MPH + RAISE_RATE * 1.0
    assert abs(lf.output_v_target - expected) < 0.2 * MPH, (lf.output_v_target / MPH, expected / MPH)

  def test_raise_deadband_holds_small_increases(self):
    lf = step(IcbmLeadFollow(), v_plan=50 * MPH)
    step(lf, v_plan=50 * MPH + RAISE_DEADBAND * 0.9, n=100)
    assert abs(lf.output_v_target - 50 * MPH) < 1e-6

  def test_lower_deadband_holds_small_drops(self):
    # an established target does not chase a small dip in the lead plan (the hunting cushion)
    lf = step(IcbmLeadFollow(), v_plan=50 * MPH)
    step(lf, v_plan=50 * MPH - LOWER_DEADBAND * 0.9, n=100)
    assert abs(lf.output_v_target - 50 * MPH) < 1e-6

  def test_lowers_past_deadband(self):
    # a real drop (beyond the deadband) still lowers at once, to follow a genuinely slowing lead
    lf = step(IcbmLeadFollow(), v_plan=50 * MPH)
    target = 50 * MPH - 2 * LOWER_DEADBAND
    step(lf, v_plan=target)
    assert abs(lf.output_v_target - target) < 1e-6

  def test_dithering_lead_does_not_chatter(self):
    lf = step(IcbmLeadFollow(), v_plan=50 * MPH)
    outs = []
    for i in range(200):
      step(lf, v_plan=(50 + (0.8 if i % 2 else -0.8)) * MPH)
      outs.append(round(lf.output_v_target / MPH))
    # lowered once to the dip, then held: at most one whole-mph change
    assert len(set(outs)) <= 2, set(outs)

  def test_lead_leaves_climbs_back_then_releases(self):
    lf = step(IcbmLeadFollow(), v_plan=50 * MPH)
    step(lf, has_lead=False, n=int(10.0 / DT_MDL))  # 10 s at 1 mph/s: 60 mph, still limiting
    assert lf.active and abs(lf.output_v_target - 60 * MPH) < 0.5 * MPH
    step(lf, has_lead=False, n=int(15.0 / DT_MDL))  # past the driver's 70: released
    assert math.isinf(lf.output_v_target)
    assert not lf.active

  def test_toggle_off_mid_follow_releases_immediately(self):
    lf = step(IcbmLeadFollow(), v_plan=50 * MPH)
    step(lf, enabled=False, v_plan=50 * MPH)
    assert math.isinf(lf.output_v_target)


DEBOUNCE_FRAMES = int(round(CANCEL_DEBOUNCE_S / DT_MDL))


class TestIcbmLeadFollowCancelAtFloor:
  def test_cancels_when_at_floor_and_lead_slower(self):
    lf = step(IcbmLeadFollow(), v_plan=18 * MPH, set_speed=24 * MPH, n=DEBOUNCE_FRAMES)
    assert lf.cancel and lf.shadow_cancel

  def test_debounced(self):
    lf = step(IcbmLeadFollow(), v_plan=18 * MPH, set_speed=24 * MPH, n=DEBOUNCE_FRAMES - 1)
    assert not lf.cancel
    step(lf, v_plan=30 * MPH, set_speed=24 * MPH)  # lead speeds back up for one frame: timer restarts
    step(lf, v_plan=18 * MPH, set_speed=24 * MPH, n=DEBOUNCE_FRAMES - 1)
    assert not lf.cancel

  def test_no_cancel_above_floor(self):
    # set speed still walking down: keep tapping, don't cancel yet
    lf = step(IcbmLeadFollow(), v_plan=18 * MPH, set_speed=30 * MPH, n=5 * DEBOUNCE_FRAMES)
    assert not lf.cancel and not lf.shadow_cancel

  def test_no_cancel_when_lead_at_or_above_floor(self):
    lf = step(IcbmLeadFollow(), v_plan=24 * MPH, set_speed=24 * MPH, n=5 * DEBOUNCE_FRAMES)
    assert not lf.cancel

  def test_no_cancel_without_lead_limit(self):
    lf = step(IcbmLeadFollow(), v_plan=18 * MPH, set_speed=24 * MPH, has_lead=False, n=5 * DEBOUNCE_FRAMES)
    assert not lf.cancel
    lf = step(IcbmLeadFollow(), v_plan=18 * MPH, set_speed=24 * MPH, lead_limited=False, n=5 * DEBOUNCE_FRAMES)
    assert not lf.cancel

  def test_toggle_off_shadow_only(self):
    lf = step(IcbmLeadFollow(), enabled=False, v_plan=18 * MPH, set_speed=24 * MPH, n=DEBOUNCE_FRAMES)
    assert lf.shadow_cancel and not lf.cancel

  def test_clears_when_disengaged(self):
    lf = step(IcbmLeadFollow(), v_plan=18 * MPH, set_speed=24 * MPH, n=DEBOUNCE_FRAMES)
    step(lf, engaged=False)
    assert not lf.cancel and not lf.shadow_cancel


class TestIcbmLeadFollowSteerFloor:
  """K2XX: minSteerSpeed 40 mph is above the 24 mph PCM floor, so lead following stops there instead."""
  FLOOR = lead_follow_floor(40 * MPH)

  def test_floor_is_higher_of_pcm_and_min_steer(self):
    assert lead_follow_floor(3.0) == 24 * MPH
    assert self.FLOOR == 40 * MPH

  def test_cancels_at_steer_floor(self):
    lf = step(IcbmLeadFollow(floor=self.FLOOR), v_plan=35 * MPH, set_speed=40 * MPH, n=DEBOUNCE_FRAMES)
    assert lf.cancel

  def test_no_cancel_above_steer_floor(self):
    lf = step(IcbmLeadFollow(floor=self.FLOOR), v_plan=35 * MPH, set_speed=45 * MPH, n=5 * DEBOUNCE_FRAMES)
    assert not lf.cancel

  def test_no_cancel_when_lead_at_steer_floor(self):
    lf = step(IcbmLeadFollow(floor=self.FLOOR), v_plan=40 * MPH, set_speed=40 * MPH, n=5 * DEBOUNCE_FRAMES)
    assert not lf.cancel


class TestDistanceButtonSetsPersonality:
  def test_stock_openpilot_longitudinal(self):
    assert distance_button_sets_personality(True, False, False)

  def test_icbm_with_lead_follow_on(self):
    assert distance_button_sets_personality(False, False, True)

  def test_icbm_with_lead_follow_off(self):
    assert not distance_button_sets_personality(False, False, False)

  def test_pcm_cruise_speed_car_never(self):
    # not an ICBM car: the toggle can't apply even if a stale param is set
    assert not distance_button_sets_personality(False, True, True)
