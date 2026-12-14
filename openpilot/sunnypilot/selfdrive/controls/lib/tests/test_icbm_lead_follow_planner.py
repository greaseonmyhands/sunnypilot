"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

LongitudinalPlannerSP.update_lead_follow: folding the lead-aware plan into ICBM's target.
"""
from types import SimpleNamespace

from openpilot.cereal import custom
from openpilot.common.constants import CV
from openpilot.sunnypilot.selfdrive.controls.lib.icbm_lead_follow import IcbmLeadFollow, T_LOOKAHEAD
from openpilot.sunnypilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlannerSP, LEAD_FOLLOW_PARAM

LongitudinalPlanSource = custom.LongitudinalPlanSP.LongitudinalPlanSource
MPH = CV.MPH_TO_MS
T_IDXS = [0.0, 1.0, T_LOOKAHEAD, 4.0]


class FakeParams:
  def __init__(self, values):
    self.values = values

  def get_bool(self, key):
    return self.values.get(key, False)


def make_planner(icbm_in_use=True, toggle=True, current_target=70 * MPH):
  p = LongitudinalPlannerSP.__new__(LongitudinalPlannerSP)
  p.icbm_in_use = icbm_in_use
  p.lead_follow = IcbmLeadFollow()
  p.lead_follow_params = FakeParams({LEAD_FOLLOW_PARAM: toggle})
  p.lead_follow_enabled = False
  p.lead_follow_frame = 0
  p.output_v_target = current_target
  p.source = LongitudinalPlanSource.cruise
  return p


def make_sm(v_cruise_mph=70, enabled=True, lead=True, set_speed_mph=None):
  set_speed_mph = v_cruise_mph if set_speed_mph is None else set_speed_mph
  return {
    'carState': SimpleNamespace(vCruise=v_cruise_mph * CV.MPH_TO_KPH,
                                cruiseState=SimpleNamespace(speedCluster=set_speed_mph * MPH)),
    'carControl': SimpleNamespace(enabled=enabled),
    'radarState': SimpleNamespace(leadOne=SimpleNamespace(status=lead)),
  }


class TestUpdateLeadFollow:
  def test_lowers_target_and_reports_lead_source(self):
    p = make_planner()
    p.update_lead_follow(make_sm(), T_IDXS, [50 * MPH] * 4, lead_limited=True)
    assert abs(p.output_v_target - 50 * MPH) < 1e-6
    assert p.source == LongitudinalPlanSource.lead

  def test_never_raises_an_existing_lower_target(self):
    # e.g. Smart Cruise Control already wants 40 for a curve: lead following must not raise it
    p = make_planner(current_target=40 * MPH)
    p.update_lead_follow(make_sm(), T_IDXS, [50 * MPH] * 4, lead_limited=True)
    assert abs(p.output_v_target - 40 * MPH) < 1e-6
    assert p.source == LongitudinalPlanSource.cruise

  def test_toggle_off_changes_nothing_but_computes_shadow(self):
    p = make_planner(toggle=False)
    p.update_lead_follow(make_sm(), T_IDXS, [50 * MPH] * 4, lead_limited=True)
    assert p.output_v_target == 70 * MPH
    assert p.source == LongitudinalPlanSource.cruise
    assert abs(p.lead_follow.shadow_v_target - 50 * MPH) < 1e-6

  def test_not_icbm_car_does_nothing(self):
    p = make_planner(icbm_in_use=False)
    p.update_lead_follow(make_sm(), T_IDXS, [50 * MPH] * 4, lead_limited=True)
    assert p.output_v_target == 70 * MPH
    assert p.lead_follow.shadow_v_target == float('inf')

  def test_not_engaged_does_nothing(self):
    p = make_planner()
    p.update_lead_follow(make_sm(enabled=False), T_IDXS, [50 * MPH] * 4, lead_limited=True)
    assert p.output_v_target == 70 * MPH

  def test_no_lead_or_not_lead_limited_does_nothing(self):
    for sm, limited in ((make_sm(lead=False), True), (make_sm(), False)):
      p = make_planner()
      p.update_lead_follow(sm, T_IDXS, [50 * MPH] * 4, lead_limited=limited)
      assert p.output_v_target == 70 * MPH

  def test_cancel_at_floor_reaches_planner_state(self):
    p = make_planner()
    for _ in range(20):
      p.update_lead_follow(make_sm(set_speed_mph=24), T_IDXS, [15 * MPH] * 4, lead_limited=True)
    assert p.lead_follow.cancel
