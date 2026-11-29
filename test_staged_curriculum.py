from staged_obstacle_train import EVAL_SCENARIOS, STAGES, promotion_gate, selected_stages


def test_staged_curriculum_covers_model_fix_order():
    assert [stage["name"] for stage in STAGES] == [
        "fix1_obstacle_avoidance",
        "fix2_hard_contact_recovery",
        "fix3_soft_obstacle_avoidance",
        "fix4_staged_mixed_curriculum",
        "fix5_connected_waypoints",
        "fix6_target_heading_approach",
        "fix7_smoothness_strict_gate",
    ]
    assert all(stage["eval"] in EVAL_SCENARIOS for stage in STAGES)
    assert STAGES[0]["balanced_hard_route_probability"] >= 0.90
    assert STAGES[1]["recovery_start_probability"] >= 0.70
    assert STAGES[2]["pins"]
    assert STAGES[5]["target_heading_probability"] >= 0.50


def test_selected_stages_preserves_order():
    selected = selected_stages("fix2_hard_contact_recovery", "fix4_staged_mixed_curriculum")
    assert [stage["name"] for stage in selected] == [
        "fix2_hard_contact_recovery",
        "fix3_soft_obstacle_avoidance",
        "fix4_staged_mixed_curriculum",
    ]


def test_stage_gate_rejects_bad_contact_candidate():
    stage = STAGES[1]
    baseline = {
        "success_rate": 0.70,
        "score": 100.0,
        "hard_hits_per_segment": 50.0,
        "hard_contact_step_rate": 0.10,
        "max_consecutive_hard_contact_steps": 80.0,
        "soft_penalty_per_segment": 0.0,
        "soft_route_budget_ok_rate": 1.0,
        "target_heading_success_rate": None,
        "avg_action_delta": 0.04,
        "avg_heading_change_drive_rate": 0.10,
    }
    candidate = dict(baseline)
    candidate["success_rate"] = 0.75
    candidate["score"] = 120.0
    candidate["hard_contact_step_rate"] = 0.50

    passed, reason = promotion_gate(stage, baseline, candidate)
    assert not passed
    assert "hard contact step rate" in reason


def test_stage_gate_rejects_heading_regression():
    stage = STAGES[5]
    baseline = {
        "success_rate": 0.70,
        "score": 100.0,
        "hard_hits_per_segment": 50.0,
        "hard_contact_step_rate": 0.10,
        "max_consecutive_hard_contact_steps": 80.0,
        "soft_penalty_per_segment": 0.0,
        "soft_route_budget_ok_rate": 1.0,
        "target_heading_success_rate": 0.65,
        "avg_action_delta": 0.04,
        "avg_heading_change_drive_rate": 0.10,
    }
    candidate = dict(baseline)
    candidate["success_rate"] = 0.72
    candidate["score"] = 130.0
    candidate["target_heading_success_rate"] = 0.20

    passed, reason = promotion_gate(stage, baseline, candidate)
    assert not passed
    assert "heading success" in reason


if __name__ == "__main__":
    test_staged_curriculum_covers_model_fix_order()
    test_selected_stages_preserves_order()
    test_stage_gate_rejects_bad_contact_candidate()
    test_stage_gate_rejects_heading_regression()
