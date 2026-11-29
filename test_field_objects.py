import math

from env import (
    BASE_OBS_SIZE,
    BALANCED_FOCUS_HARD_OBJECTS,
    BALANCED_ROUTE_HARD_OBJECTS,
    FIELD_OBJECTS,
    HARD_COLLISIONS_ENABLED,
    HARD_OBJECTS,
    OBJECT_OBS_START,
    OBS_SIZE,
    MAX_WHEEL_SPEED_IN_S,
    ROBOT_RADIUS_IN,
    ROBOT_WIDTH_IN,
    ROUTE_HINT_OBS_SIZE,
    REVERSE_PROGRESS_WEIGHT,
    SOFT_CONTACT_PENALTY,
    SOFT_ROUTE_DETOUR_BUDGET_IN,
    SOFT_OBJECTS,
    START_OBJECT_CLEARANCE_IN,
    TARGET_HEADING_TOLERANCE_RAD,
    TARGET_OBJECT_CLEARANCE_IN,
    HARD_COLLISION_PENALTY,
    HARD_CONTACT_DURATION_PENALTY,
    HARD_CONTACT_PUSH_PENALTY,
    STUCK_PUSH_PENALTY,
    DiffDriveWaypointEnv,
    field_to_screen,
    segment_intersects_inflated_rect,
    has_field_object_clearance,
    has_balanced_route_endpoint_clearance,
    impact_penalty,
    object_clearance,
    robot_collides_with_object,
)


def by_name(name):
    for obj in FIELD_OBJECTS:
        if obj["name"] == name:
            return obj
    raise AssertionError(f"missing object {name}")


def assert_close(actual, expected):
    assert abs(actual - expected) < 1e-6, (actual, expected)


def test_field_geometry():
    assert HARD_COLLISIONS_ENABLED
    assert len(HARD_OBJECTS) == 13
    assert len(SOFT_OBJECTS) == 36
    assert OBS_SIZE == BASE_OBS_SIZE + ROUTE_HINT_OBS_SIZE + len(FIELD_OBJECTS) * 6
    assert OBJECT_OBS_START == BASE_OBS_SIZE + ROUTE_HINT_OBS_SIZE

    center_goal = by_name("goal_0")
    assert (center_goal["cx"], center_goal["cy"]) == (0.0, 0.0)
    assert (center_goal["width"], center_goal["height"], center_goal["kind"]) == (6.0, 6.0, "hard")

    loader = by_name("match_loader_top_60")
    assert (loader["cx"], loader["cy"]) == (60.0, 69.0)
    assert (loader["width"], loader["height"], loader["kind"]) == (7.0, 6.0, "hard")

    wall_stack = by_name("wall_cups_top_24")
    assert (wall_stack["cx"], wall_stack["cy"]) == (24.0, 70.75)
    assert (wall_stack["width"], wall_stack["height"], wall_stack["kind"]) == (7.5, 2.5, "soft")

    plus_pin = by_name("plus_0_top_pin")
    assert_close(plus_pin["cx"], 24.0)
    assert_close(plus_pin["cy"], 28.25)
    assert (plus_pin["width"], plus_pin["height"], plus_pin["kind"]) == (2.5, 6.0, "soft")


def test_replay_coordinate_orientation():
    center_x, center_y = field_to_screen(0.0, 0.0)
    right_x, _ = field_to_screen(10.0, 0.0)
    _, top_y = field_to_screen(0.0, 10.0)
    assert right_x > center_x
    assert top_y < center_y


def test_hard_collision_blocks_and_slides():
    env = DiffDriveWaypointEnv()
    blocked_x, blocked_y, hit_wall, hit_hard, severity, blocker_name = env._apply_motion_with_slide(-8.5, 0.0, -7.0, 0.0)
    assert (blocked_x, blocked_y) == (-8.5, 0.0)
    assert not hit_wall
    assert hit_hard
    assert blocker_name == "goal_0"
    assert severity > 0.99

    slide_x, slide_y, hit_wall, hit_hard, severity, blocker_name = env._apply_motion_with_slide(-8.5, -8.5, -7.0, -6.5)
    assert not hit_wall
    assert hit_hard
    assert blocker_name == "goal_0"
    assert math.hypot(slide_x + 8.5, slide_y + 8.5) == 0.0
    assert severity > 0.99


def test_hard_collision_allows_backing_out_of_contact():
    env = DiffDriveWaypointEnv()
    escape_x, escape_y, hit_wall, hit_hard, severity, blocker_name = env._apply_motion_with_slide(-7.6, 0.0, -7.7, 0.0)
    assert escape_x == -7.7
    assert escape_y == 0.0
    assert not hit_wall
    assert hit_hard
    assert blocker_name == "goal_0"
    assert severity == 0.0


def test_hard_collision_matches_visible_robot_footprint():
    goal = by_name("goal_0")
    side_gap_y = goal["height"] / 2.0 + ROBOT_WIDTH_IN / 2.0 + 0.05
    assert not robot_collides_with_object(0.0, side_gap_y, 0.0, goal)
    assert robot_collides_with_object(0.0, side_gap_y - 0.10, 0.0, goal)

    env = DiffDriveWaypointEnv()
    env.x = 0.0
    env.y = side_gap_y
    env.theta = 0.0
    assert env._is_motion_clear(env.x, env.y, env.theta)


def test_route_hint_marks_blocked_direct_routes():
    env = DiffDriveWaypointEnv(hard_obstacles_enabled=True, pins_enabled=False)
    env.x = -24.0
    env.y = 0.0
    env.theta = 0.0
    env.target_x = 24.0
    env.target_y = 0.0
    blocked_hint = env._route_hint_features()
    assert blocked_hint[0] == 1.0
    assert blocked_hint[1] > 0.0
    assert abs(blocked_hint[2]) < 1e-6
    assert blocked_hint[5] > 0.0
    assert blocked_hint[7] < 0.0

    env.target_x = -24.0
    env.target_y = 30.0
    clear_hint = env._route_hint_features()
    assert clear_hint == [0.0] * ROUTE_HINT_OBS_SIZE


def test_route_hint_marks_soft_direct_routes():
    env = DiffDriveWaypointEnv(hard_obstacles_enabled=False, pins_enabled=True)
    env.x = -24.0
    env.y = 0.0
    env.theta = math.pi / 2.0
    env.target_x = -24.0
    env.target_y = 30.0

    hint = env._route_hint_features()
    assert hint[0:8] == [0.0] * 8
    assert hint[8] == 1.0
    assert hint[9] > 0.0
    assert abs(hint[10]) < 1e-6
    assert hint[12] == 2.5
    assert hint[13] == 2.5
    detour_extra = env._soft_route_detour_extra()
    assert detour_extra is not None
    assert detour_extra <= SOFT_ROUTE_DETOUR_BUDGET_IN


def test_reverse_progress_gets_explicit_credit():
    assert REVERSE_PROGRESS_WEIGHT > 0.0
    env = DiffDriveWaypointEnv(hard_obstacles_enabled=False, pins_enabled=False)
    env.x = 0.0
    env.y = 0.0
    env.theta = 0.0
    env.target_x = -40.0
    env.target_y = 0.0
    env.prev_distance = env._distance()

    _, _, _, _, info = env.step([-1.0, -1.0])
    assert info["is_reversing_intent"]
    assert info["progress"] > 0.0
    assert info["reverse_target_alignment"] > 0.99
    assert info["reverse_progress_reward"] > 0.0


def test_blocked_route_has_side_subgoal():
    env = DiffDriveWaypointEnv(hard_obstacles_enabled=True)
    env.x = -24.0
    env.y = 0.0
    env.theta = 0.0
    env.target_x = 24.0
    env.target_y = 0.0

    subgoal = env._route_subgoal_point()
    assert subgoal is not None
    assert subgoal[0] > -8.0
    assert abs(subgoal[1]) > 8.0


def test_blocked_route_sampler_prefers_blocked_targets():
    env = DiffDriveWaypointEnv(hard_obstacles_enabled=True, blocked_route_probability=1.0)
    env.reset(seed=2026)
    assert env._direct_route_blocked(env.x, env.y, env.target_x, env.target_y)


def test_balanced_hard_route_sampler_covers_each_goal():
    assert [obj["name"] for obj in BALANCED_ROUTE_HARD_OBJECTS] == [f"goal_{index}" for index in range(9)]

    for index, obj in enumerate(BALANCED_ROUTE_HARD_OBJECTS):
        env = DiffDriveWaypointEnv(
            hard_obstacles_enabled=True,
            pins_enabled=True,
            balanced_hard_route_probability=1.0,
        )
        env.balanced_hard_object_index = index
        env.reset(seed=100 + index)

        assert segment_intersects_inflated_rect(
            env.x,
            env.y,
            env.target_x,
            env.target_y,
            obj,
            ROBOT_RADIUS_IN + 1.0,
        ), obj["name"]
        assert env._first_route_blocker()[0]["name"] == obj["name"]


def test_balanced_hard_focus_sampler_covers_all_hard_objects():
    assert [obj["name"] for obj in BALANCED_FOCUS_HARD_OBJECTS] == [obj["name"] for obj in HARD_OBJECTS]

    for index, obj in enumerate(BALANCED_FOCUS_HARD_OBJECTS):
        env = DiffDriveWaypointEnv(
            hard_obstacles_enabled=True,
            pins_enabled=True,
            balanced_hard_focus_probability=1.0,
        )
        env.balanced_hard_focus_index = index
        assert env._sample_balanced_hard_focus_pose(), obj["name"]
        assert has_balanced_route_endpoint_clearance(env.x, env.y, START_OBJECT_CLEARANCE_IN)
        assert object_clearance(env.x, env.y, obj) <= 36.0, obj["name"]

        env.balanced_hard_focus_index = index
        target = env._sample_balanced_hard_focus_target_from(-60.0, -60.0, 24.0)
        assert target is not None, obj["name"]
        assert has_balanced_route_endpoint_clearance(target[0], target[1], TARGET_OBJECT_CLEARANCE_IN)
        assert object_clearance(target[0], target[1], obj) <= 36.0, obj["name"]


def test_random_start_and_target_keep_object_clearance():
    env = DiffDriveWaypointEnv(hard_obstacles_enabled=True, pins_enabled=True, blocked_route_probability=0.5)

    for seed in range(20):
        env.reset(seed=seed)
        assert has_field_object_clearance(env.x, env.y, START_OBJECT_CLEARANCE_IN)
        assert has_field_object_clearance(env.target_x, env.target_y, TARGET_OBJECT_CLEARANCE_IN)


def test_direct_wall_hit_penalizes_more_than_glance():
    env = DiffDriveWaypointEnv()
    *_, direct_severity, _ = env._apply_motion_with_slide(67.0, 0.0, 69.0, 0.0)
    *_, glance_severity, _ = env._apply_motion_with_slide(67.0, 0.0, 69.0, 10.0)
    assert direct_severity > glance_severity
    assert direct_severity > 0.5
    assert glance_severity < 0.25
    assert impact_penalty(100.0, direct_severity) > 5.0 * impact_penalty(100.0, glance_severity)


def test_hard_contact_rewards_are_strict():
    assert HARD_COLLISION_PENALTY >= 400.0
    assert HARD_CONTACT_PUSH_PENALTY >= 40.0
    assert HARD_CONTACT_DURATION_PENALTY >= 5.0
    assert STUCK_PUSH_PENALTY >= 60.0


def test_hard_contact_duration_penalty_scales_while_touching():
    env = DiffDriveWaypointEnv()
    env.x = -8.5
    env.y = 0.0
    env.theta = 0.0
    env.target_x = 30.0
    env.target_y = 0.0
    env.prev_distance = env._distance()

    _, _, _, _, first = env.step([1.0, 1.0])
    _, _, _, _, second = env.step([1.0, 1.0])

    assert first["hit_hard_blocker"]
    assert second["hit_hard_blocker"]
    assert second["hard_contact_duration_steps"] > first["hard_contact_duration_steps"]
    assert second["hard_contact_duration_penalty"] > first["hard_contact_duration_penalty"]


def test_robot_speed_limit_matches_requested_max():
    assert abs(MAX_WHEEL_SPEED_IN_S - 64.8) < 1e-6


def test_hard_proximity_is_capped_and_local():
    env = DiffDriveWaypointEnv()
    env.x = -60.0
    env.y = 0.0
    assert env._hard_proximity_penalty() == 0.0

    env.x = -10.5
    env.y = 0.0
    near_penalty = env._hard_proximity_penalty()
    assert 0.0 < near_penalty < 1.0


def test_soft_contacts_penalize_once():
    env = DiffDriveWaypointEnv(pins_enabled=True)
    soft = by_name("vertical_pin_cup_0")
    env.x = soft["cx"]
    env.y = soft["cy"]

    penalty, new_contacts, contacts, proximity = env._soft_obstacle_penalty()
    assert penalty >= SOFT_CONTACT_PENALTY
    assert new_contacts == 1
    assert contacts == 1
    assert proximity == 0.0


def test_training_environment_includes_obstacles():
    env = DiffDriveWaypointEnv(pins_enabled=True)
    obs, _ = env.reset(seed=123)

    assert env.pins_enabled
    assert env.observation_space.shape == (OBS_SIZE,)
    assert obs.shape == (OBS_SIZE,)
    assert len(FIELD_OBJECTS) == 49

    # Force a hard-object interaction and a soft-object interaction through
    # the same environment methods used by PPO training.
    env.x = -8.5
    env.y = 0.0
    env.theta = 0.0
    env.target_x = 30.0
    env.target_y = 0.0
    env.prev_distance = env._distance()
    _, _, _, _, hard_info = env.step([1.0, 1.0])
    assert hard_info["hit_hard_blocker"]
    assert not hard_info["hard_impact_failure"]

    env = DiffDriveWaypointEnv(pins_enabled=True)
    soft = by_name("vertical_pin_cup_0")
    env.x = soft["cx"]
    env.y = soft["cy"]
    env.theta = 0.0
    env.target_x = soft["cx"] + 24.0
    env.target_y = soft["cy"]
    env.prev_distance = env._distance()
    _, _, _, _, soft_info = env.step([0.0, 0.0])
    assert soft_info["new_soft_contacts"] == 1
    assert soft_info["pin_penalty"] >= SOFT_CONTACT_PENALTY

    penalty, new_contacts, contacts, proximity = env._soft_obstacle_penalty()
    assert penalty == 0.0
    assert new_contacts == 0
    assert contacts == 0
    assert proximity == 0.0


def test_target_heading_required_for_success():
    env = DiffDriveWaypointEnv(
        hard_obstacles_enabled=False,
        pins_enabled=False,
        target_heading_probability=1.0,
    )
    env.reset(seed=7)
    env.target_x = env.x
    env.target_y = env.y
    env.has_target_heading = True
    env.target_heading = env.theta + math.pi / 2.0
    env.prev_distance = env._distance()

    _, _, terminated, _, info = env.step([0.0, 0.0])
    assert not info["is_success"]
    assert not terminated
    assert not info["target_heading_satisfied"]
    assert info["target_heading_abs_error"] > TARGET_HEADING_TOLERANCE_RAD

    env.theta = env.target_heading
    env.prev_distance = env._distance()
    _, _, terminated, _, info = env.step([0.0, 0.0])
    assert info["is_success"]
    assert terminated
    assert info["target_heading_satisfied"]


def test_connected_route_can_use_outgoing_tangent_heading():
    env = DiffDriveWaypointEnv(
        hard_obstacles_enabled=False,
        pins_enabled=False,
        connected_probability=1.0,
        target_heading_probability=1.0,
    )
    env.reset(seed=9)
    assert env.connected_mode
    assert env.has_target_heading

    expected = math.atan2(
        env.next_target_y - env.target_y,
        env.next_target_x - env.target_x,
    )
    assert abs(math.sin(env.target_heading - expected)) < 1e-6
    assert abs(math.cos(env.target_heading - expected) - 1.0) < 1e-6


if __name__ == "__main__":
    test_field_geometry()
    test_replay_coordinate_orientation()
    test_hard_collision_blocks_and_slides()
    test_hard_collision_allows_backing_out_of_contact()
    test_hard_collision_matches_visible_robot_footprint()
    test_route_hint_marks_blocked_direct_routes()
    test_route_hint_marks_soft_direct_routes()
    test_reverse_progress_gets_explicit_credit()
    test_blocked_route_has_side_subgoal()
    test_blocked_route_sampler_prefers_blocked_targets()
    test_balanced_hard_route_sampler_covers_each_goal()
    test_balanced_hard_focus_sampler_covers_all_hard_objects()
    test_random_start_and_target_keep_object_clearance()
    test_direct_wall_hit_penalizes_more_than_glance()
    test_hard_contact_rewards_are_strict()
    test_hard_contact_duration_penalty_scales_while_touching()
    test_robot_speed_limit_matches_requested_max()
    test_hard_proximity_is_capped_and_local()
    test_soft_contacts_penalize_once()
    test_training_environment_includes_obstacles()
    test_target_heading_required_for_success()
    test_connected_route_can_use_outgoing_tangent_heading()
