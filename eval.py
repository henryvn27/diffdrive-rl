import argparse
from collections import Counter
import json
import math

import numpy as np
import torch

from env import (
    DiffDriveWaypointEnv,
    DT,
    FIELD_OBJECTS,
    HARD_COLLISIONS_ENABLED,
    HARD_OBJECTS,
    MAX_ANGULAR_SPEED_RAD_S,
    MAX_WHEEL_SPEED_IN_S,
    OBS_SIZE,
    SOFT_OBJECTS,
    TARGET_HEADING_TOLERANCE_RAD,
    TARGET_RADIUS_IN,
    clamp,
    object_clearance,
    wrap_angle,
)
from train_ppo import Policy, load_policy_compatible, mean_policy_action, set_symmetric_policy
from route_io import apply_route_target, load_route_file


def safe_mean(values):
    return float(np.mean(values)) if values else None


def safe_median(values):
    return float(np.median(values)) if values else None


def safe_percentile(values, percentile):
    return float(np.percentile(values, percentile)) if values else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="runs/replay/latest.pt")
    parser.add_argument("--episodes", type=int, default=64)
    parser.set_defaults(pins=True)
    parser.add_argument("--pins", action="store_true", dest="pins", help="Enable soft pin/cup penalties")
    parser.add_argument("--no-pins", action="store_false", dest="pins", help="Disable soft pin/cup penalties")
    parser.set_defaults(hard_obstacles=True)
    parser.add_argument("--hard-obstacles", action="store_true", dest="hard_obstacles", help="Enable hard obstacle collisions")
    parser.add_argument("--no-hard-obstacles", action="store_false", dest="hard_obstacles", help="Disable hard obstacle collisions")
    parser.add_argument("--hard-collision-probability", type=float, default=1.0, help="Fraction of episodes with physical hard-object blocking")
    parser.add_argument("--blocked-route-probability", type=float, default=0.0)
    parser.add_argument("--balanced-hard-route-probability", type=float, default=0.0)
    parser.add_argument("--balanced-hard-focus-probability", type=float, default=0.0)
    parser.add_argument("--recovery-start-probability", type=float, default=0.0)
    parser.add_argument("--connected-probability", type=float, default=0.0)
    parser.add_argument("--connected-min-segments", type=int, default=2)
    parser.add_argument("--connected-max-segments", type=int, default=5)
    parser.add_argument("--target-heading-probability", type=float, default=0.0)
    parser.add_argument("--connected-tangent-heading-probability", type=float, default=None)
    parser.add_argument("--symmetric-policy", action="store_true", help="Evaluate using left-right symmetric policy output")
    parser.add_argument("--route-file", default=None, help="Evaluate a RouteLabPrototype JSON route")
    parser.add_argument("--failure-samples", type=int, default=12, help="Number of failed route samples to include in output")
    parser.add_argument("--output-json", default=None, help="Write the evaluation report JSON to a file")
    parser.add_argument("--rollout-sample-stride", type=int, default=4, help="Record every Nth step from episode 0 in the report")
    parser.add_argument("--no-rollout-samples", action="store_true", help="Do not include rollout samples in the report")
    args = parser.parse_args()
    set_symmetric_policy(args.symmetric_policy)

    env = DiffDriveWaypointEnv(
        render_mode=None,
        max_steps=900,
        pins_enabled=args.pins,
        hard_obstacles_enabled=args.hard_obstacles,
        hard_collision_probability=args.hard_collision_probability,
        blocked_route_probability=args.blocked_route_probability,
        balanced_hard_route_probability=args.balanced_hard_route_probability,
        balanced_hard_focus_probability=args.balanced_hard_focus_probability,
        recovery_start_probability=args.recovery_start_probability,
        connected_probability=args.connected_probability,
        connected_min_segments=args.connected_min_segments,
        connected_max_segments=args.connected_max_segments,
        target_heading_probability=args.target_heading_probability,
        connected_tangent_heading_probability=args.connected_tangent_heading_probability,
    )
    device = torch.device("cpu")

    policy = Policy(env.observation_space, None, env.action_space, device)

    load_policy_compatible(policy, args.checkpoint, device)
    policy.eval()
    loaded_route = load_route_file(args.route_file) if args.route_file else None

    successes = 0
    timeouts = 0
    steps_total = 0
    segments_reached = 0
    returns = []
    final_distances = []
    straight_distances = []
    optimal_distances = []
    path_distances = []
    path_efficiencies = []
    progress_efficiencies = []
    ideal_time_steps = []
    time_ratios = []
    average_speeds = []
    heading_waste_scores = []
    bad_heading_drive_rates = []
    turn_while_moving_scores = []
    heading_change_drive_scores = []
    reverse_drive_rates = []
    reverse_progress_rates = []
    reverse_alignment_scores = []
    reverse_reward_total = 0.0
    reverse_refusal_penalty_total = 0.0
    max_final_distance = 0.0
    wall_hits = 0
    reverse_wall_hits = 0
    hard_hits = 0
    hard_impact_failures = 0
    reverse_hard_hits = 0
    hard_contact_episodes = 0
    max_consecutive_hard_contact_steps = 0
    hard_object_hits = Counter()
    hard_impact_failure_objects = Counter()
    failure_samples = []
    pin_penalty_total = 0.0
    hard_proximity_penalty_total = 0.0
    blocked_route_drive_penalty_total = 0.0
    soft_route_drive_penalty_total = 0.0
    soft_route_detour_extra_values = []
    soft_route_budget_steps = 0
    soft_route_budget_ok_steps = 0
    soft_route_detour_progress_total = 0.0
    soft_route_budget_escape_reward_total = 0.0
    soft_route_excess_detour_penalty_total = 0.0
    blocked_route_detour_progress_total = 0.0
    blocked_route_lateral_escape_progress_total = 0.0
    soft_route_lateral_escape_progress_total = 0.0
    blocked_route_closing_penalty_total = 0.0
    blocked_route_clear_reward_total = 0.0
    blocked_route_risk_penalty_total = 0.0
    blocked_route_risk_reduction_total = 0.0
    route_subgoal_progress_total = 0.0
    reverse_near_obstacle_penalty_total = 0.0
    hard_escape_progress_total = 0.0
    hard_push_penalty_total = 0.0
    contact_progress_penalty_total = 0.0
    hard_contact_duration_penalty_total = 0.0
    stuck_escape_progress_total = 0.0
    stuck_push_penalty_total = 0.0
    jitter_penalty_total = 0.0
    fluid_motion_reward_total = 0.0
    sign_flip_steps = 0
    wheel_reversal_total = 0.0
    recovery_episodes = 0
    turn_command_scores = []
    signed_turn_scores = []
    turn_bias_scores = []
    spin_in_place_scores = []
    unproductive_turn_scores = []
    heading_correction_scores = []
    wrong_turn_scores = []
    directional_wrong_turn_scores = []
    aligned_turn_scores = []
    angular_velocity_scores = []
    left_command_scores = []
    right_command_scores = []
    action_delta_scores = []
    saturated_action_rates = []
    start_hard_clearances = []
    success_start_hard_clearances = []
    failure_start_hard_clearances = []
    blocked_direct_routes = 0
    blocked_direct_successes = 0
    target_heading_episodes = 0
    target_heading_successes = 0
    target_heading_abs_errors = []
    target_heading_progress_reward_total = 0.0
    rollout_samples = []
    record_rollout = not args.no_rollout_samples and args.rollout_sample_stride > 0

    for episode in range(args.episodes):
        obs, _ = env.reset(seed=episode)
        route_targets = []
        route_index = 0
        if loaded_route:
            waypoints = loaded_route["waypoints"]
            if len(waypoints) >= 2:
                start = waypoints[0]
                env.x = float(start["x"])
                env.y = float(start["y"])
                if start.get("heading_deg") is not None:
                    env.theta = math.radians(float(start["heading_deg"]))
                route_targets = waypoints[1:]
            else:
                route_targets = waypoints
            apply_route_target(env, route_targets, route_index)
            obs = env._get_obs()
        episode_return = 0.0
        episode_hard_contact = False
        consecutive_hard_contact_steps = 0
        start_x = env.x
        start_y = env.y
        target_x = env.target_x
        target_y = env.target_y
        has_target_heading = env.has_target_heading
        target_heading = env.target_heading
        if loaded_route:
            target_heading_episodes += sum(1 for waypoint in route_targets if waypoint.get("heading_deg") is not None)
        else:
            target_heading_episodes += int(has_target_heading)
        start_hard_clearance = (
            min(object_clearance(start_x, start_y, obj) for obj in HARD_OBJECTS)
            if args.hard_obstacles and HARD_OBJECTS
            else None
        )
        direct_route_blocked = env._direct_route_blocked(start_x, start_y, target_x, target_y)
        if start_hard_clearance is not None:
            start_hard_clearances.append(start_hard_clearance)
        blocked_direct_routes += int(direct_route_blocked)
        straight_distance = math.hypot(target_x - start_x, target_y - start_y)
        target_angle = math.atan2(target_y - start_y, target_x - start_x)
        initial_heading_error = abs(wrap_angle(target_angle - env.theta))
        min_drive_steps = max(0.0, straight_distance - TARGET_RADIUS_IN) / (
            MAX_WHEEL_SPEED_IN_S * DT
        )
        min_turn_steps = initial_heading_error / (MAX_ANGULAR_SPEED_RAD_S * DT)
        ideal_steps = max(1.0, max(min_drive_steps, min_turn_steps))
        path_distance = 0.0
        heading_waste_total = 0.0
        turn_while_moving_total = 0.0
        heading_change_drive_total = 0.0
        moving_far_steps = 0
        bad_heading_drive_steps = 0
        reverse_drive_steps = 0
        reverse_progress_steps = 0
        reverse_alignment_total = 0.0
        turn_command_total = 0.0
        signed_turn_total = 0.0
        turn_bias_total = 0.0
        spin_in_place_total = 0.0
        unproductive_turn_total = 0.0
        heading_correction_total = 0.0
        wrong_turn_total = 0.0
        directional_wrong_turn_total = 0.0
        aligned_turn_total = 0.0
        angular_velocity_total = 0.0
        left_command_total = 0.0
        right_command_total = 0.0
        action_delta_total = 0.0
        saturated_action_steps = 0
        previous_x = env.x
        previous_y = env.y
        previous_action = None
        episode_steps = 0
        last_hard_object = None
        last_hard_severity = 0.0
        if record_rollout and episode == 0:
            rollout_samples.append({
                "episode": episode,
                "step": 0,
                "segmentIndex": route_index,
                "x": env.x,
                "y": env.y,
                "headingDeg": math.degrees(env.theta),
                "hitHard": False,
                "softPenalty": 0.0,
            })

        for _ in range(env.max_steps):
            distance_before = env._distance()
            target_angle_before = math.atan2(env.target_y - env.y, env.target_x - env.x)
            heading_error_before = wrap_angle(target_angle_before - env.theta)

            action = mean_policy_action(policy, obs)
            if previous_action is not None:
                action_delta_total += float(np.mean(np.abs(action - previous_action)))
            previous_action = action.copy()
            linear_command = 0.5 * (float(action[0]) + float(action[1]))
            is_reversing_command = linear_command < 0.0
            target_alignment_before = max(
                0.0,
                math.cos(heading_error_before) if not is_reversing_command else -math.cos(heading_error_before),
            )
            obs, reward, terminated, truncated, info = env.step(action)

            step_distance = math.hypot(env.x - previous_x, env.y - previous_y)
            path_distance += step_distance
            if distance_before > 10.0 and abs(float(info["linear_velocity"])) > 8.0:
                moving_far_steps += 1
                heading_waste_total += 1.0 - target_alignment_before
                if target_alignment_before < 0.65:
                    bad_heading_drive_steps += 1
                if bool(info.get("is_reversing_intent", is_reversing_command)):
                    reverse_drive_steps += 1
                    reverse_alignment_total += float(info.get("reverse_target_alignment", target_alignment_before))
                    if float(info.get("progress", 0.0)) > 0.0:
                        reverse_progress_steps += 1
            previous_x = env.x
            previous_y = env.y
            episode_steps += 1

            episode_return += reward
            steps_total += 1
            segments_reached += int(info.get("segment_reached", False))
            turn_while_moving_total += float(info.get("turn_while_moving", 0.0))
            heading_change_drive_total += float(info.get("changing_heading_while_driving", False))
            wall_hits += int(info.get("hit_wall", False))
            hit_hard_step = bool(info.get("hit_hard_blocker", False))
            hard_hits += int(hit_hard_step)
            if hit_hard_step:
                episode_hard_contact = True
                consecutive_hard_contact_steps += 1
                max_consecutive_hard_contact_steps = max(
                    max_consecutive_hard_contact_steps,
                    consecutive_hard_contact_steps,
                )
            else:
                consecutive_hard_contact_steps = 0
            hard_impact_failures += int(info.get("hard_impact_failure", False))
            hard_object_name = info.get("hard_blocker_name")
            if hard_object_name:
                last_hard_object = hard_object_name
                last_hard_severity = float(info.get("collision_severity", 0.0))
                hard_object_hits[hard_object_name] += 1
                if info.get("hard_impact_failure", False):
                    hard_impact_failure_objects[hard_object_name] += 1
            if bool(info.get("is_reversing_intent", False)):
                reverse_wall_hits += int(info.get("hit_wall", False))
                reverse_hard_hits += int(info.get("hit_hard_blocker", False))
            reverse_reward_total += float(info.get("reverse_progress_reward", 0.0))
            reverse_reward_total += float(info.get("reverse_alignment_bonus", 0.0))
            reverse_refusal_penalty_total += float(info.get("reverse_refusal_penalty", 0.0))
            pin_penalty_total += float(info.get("pin_penalty", 0.0))
            hard_proximity_penalty_total += float(info.get("hard_proximity_penalty", 0.0))
            blocked_route_drive_penalty_total += float(info.get("blocked_route_drive_penalty", 0.0))
            soft_route_drive_penalty_total += float(info.get("soft_route_drive_penalty", 0.0))
            soft_detour_extra = float(info.get("soft_route_detour_extra", 0.0))
            if soft_detour_extra > 0.0:
                soft_route_detour_extra_values.append(soft_detour_extra)
                soft_route_budget_steps += 1
                if soft_detour_extra <= float(info.get("soft_route_detour_budget_in", 24.0)):
                    soft_route_budget_ok_steps += 1
            soft_route_detour_progress_total += float(info.get("soft_route_detour_progress", 0.0))
            soft_route_budget_escape_reward_total += float(info.get("soft_route_budget_escape_reward", 0.0))
            soft_route_excess_detour_penalty_total += float(info.get("soft_route_excess_detour_penalty", 0.0))
            blocked_route_detour_progress_total += float(info.get("blocked_route_detour_progress", 0.0))
            blocked_route_lateral_escape_progress_total += float(
                info.get("blocked_route_lateral_escape_progress", 0.0)
            )
            soft_route_lateral_escape_progress_total += float(
                info.get("soft_route_lateral_escape_progress", 0.0)
            )
            blocked_route_closing_penalty_total += float(info.get("blocked_route_closing_penalty", 0.0))
            blocked_route_clear_reward_total += float(info.get("blocked_route_clear_reward", 0.0))
            blocked_route_risk_penalty_total += float(info.get("blocked_route_risk_penalty", 0.0))
            blocked_route_risk_reduction_total += float(info.get("blocked_route_risk_reduction", 0.0))
            route_subgoal_progress_total += float(info.get("route_subgoal_progress", 0.0))
            reverse_near_obstacle_penalty_total += float(info.get("reverse_near_obstacle_penalty", 0.0))
            hard_escape_progress_total += float(info.get("hard_escape_progress", 0.0))
            hard_push_penalty_total += float(info.get("hard_push_penalty", 0.0))
            contact_progress_penalty_total += float(info.get("contact_progress_penalty", 0.0))
            hard_contact_duration_penalty_total += float(info.get("hard_contact_duration_penalty", 0.0))
            stuck_escape_progress_total += float(info.get("stuck_escape_progress", 0.0))
            stuck_push_penalty_total += float(info.get("stuck_push_penalty", 0.0))
            jitter_penalty_total += float(info.get("jitter_penalty", 0.0))
            fluid_motion_reward_total += float(info.get("fluid_motion_reward", 0.0))
            sign_flip_steps += int(bool(info.get("sign_flip", False)))
            wheel_reversal_total += float(info.get("wheel_reversal", 0.0))
            recovery_episodes += int(bool(info.get("stuck_recovery_episode", False)) and episode_steps == 1)
            turn_command_total += float(info.get("turn_command_fraction", 0.0))
            signed_turn_total += float(info.get("signed_turn_command", 0.0))
            target_heading_progress_reward_total += float(info.get("target_heading_progress_reward", 0.0))
            turn_bias_total += float(info.get("turn_bias", 0.0))
            spin_in_place_total += float(info.get("spin_in_place", 0.0))
            unproductive_turn_total += float(info.get("unproductive_turn", 0.0))
            heading_correction_total += float(info.get("heading_correction_reward", 0.0))
            wrong_turn_total += float(info.get("wrong_turn", 0.0))
            directional_wrong_turn_total += float(info.get("directional_wrong_turn", 0.0))
            aligned_turn_total += float(info.get("aligned_turn", 0.0))
            angular_velocity_total += abs(float(info.get("angular_velocity", 0.0)))
            left_command_total += abs(float(info.get("left_command", 0.0)))
            right_command_total += abs(float(info.get("right_command", 0.0)))
            if max(abs(float(info.get("left_command", 0.0))), abs(float(info.get("right_command", 0.0)))) > 0.95:
                saturated_action_steps += 1

            if (
                record_rollout
                and episode == 0
                and (episode_steps % args.rollout_sample_stride == 0 or terminated or truncated)
            ):
                rollout_samples.append({
                    "episode": episode,
                    "step": episode_steps,
                    "segmentIndex": route_index,
                    "x": env.x,
                    "y": env.y,
                    "headingDeg": math.degrees(env.theta),
                    "hitHard": bool(info.get("hit_hard_blocker", False) or info.get("hit_wall", False)),
                    "softPenalty": float(info.get("pin_penalty", 0.0)),
                })

            if loaded_route and info.get("segment_reached", False) and route_index + 1 < len(route_targets):
                if info.get("segment_had_target_heading", False) and info.get("segment_target_heading_satisfied", False):
                    target_heading_successes += 1
                route_index += 1
                apply_route_target(env, route_targets, route_index)
                obs = env._get_obs()
                continue

            if (
                not loaded_route
                and info.get("segment_reached", False)
                and not (terminated or truncated)
            ):
                if info.get("segment_had_target_heading", False) and info.get("segment_target_heading_satisfied", False):
                    target_heading_successes += 1
                if env.has_target_heading:
                    target_heading_episodes += 1
                target_heading = env.target_heading

            if terminated or truncated:
                is_success = bool(info["is_success"])
                successes += int(is_success)
                if info.get("segment_had_target_heading", False) and is_success and info.get("segment_target_heading_satisfied", False):
                    target_heading_successes += 1
                if direct_route_blocked:
                    blocked_direct_successes += int(is_success)
                if start_hard_clearance is not None:
                    if is_success:
                        success_start_hard_clearances.append(start_hard_clearance)
                    else:
                        failure_start_hard_clearances.append(start_hard_clearance)
                timeouts += int(truncated and not info["is_success"])
                final_distance = float(info["distance"])
                if env.has_target_heading:
                    target_heading_abs_errors.append(float(info.get("target_heading_abs_error", 0.0)))
                final_distances.append(final_distance)
                straight_distances.append(straight_distance)
                optimal_distance = max(0.0, straight_distance - TARGET_RADIUS_IN)
                optimal_distances.append(optimal_distance)
                path_distances.append(path_distance)
                if optimal_distance > 0.0:
                    path_efficiencies.append(path_distance / optimal_distance)
                if path_distance > 0.0:
                    progress_efficiencies.append(
                        clamp((straight_distance - final_distance) / path_distance, 0.0, 1.0)
                    )
                if episode_steps > 0:
                    ideal_time_steps.append(ideal_steps)
                    time_ratios.append(episode_steps / ideal_steps)
                    average_speeds.append(path_distance / episode_steps)
                if moving_far_steps > 0:
                    heading_waste_scores.append(heading_waste_total / moving_far_steps)
                    bad_heading_drive_rates.append(bad_heading_drive_steps / moving_far_steps)
                    reverse_drive_rates.append(reverse_drive_steps / moving_far_steps)
                if reverse_drive_steps > 0:
                    reverse_progress_rates.append(reverse_progress_steps / reverse_drive_steps)
                    reverse_alignment_scores.append(reverse_alignment_total / reverse_drive_steps)
                if episode_steps > 0:
                    turn_while_moving_scores.append(turn_while_moving_total / episode_steps)
                    heading_change_drive_scores.append(heading_change_drive_total / episode_steps)
                    turn_command_scores.append(turn_command_total / episode_steps)
                    signed_turn_scores.append(signed_turn_total / episode_steps)
                    turn_bias_scores.append(turn_bias_total / episode_steps)
                    spin_in_place_scores.append(spin_in_place_total / episode_steps)
                    unproductive_turn_scores.append(unproductive_turn_total / episode_steps)
                    heading_correction_scores.append(heading_correction_total / episode_steps)
                    wrong_turn_scores.append(wrong_turn_total / episode_steps)
                    directional_wrong_turn_scores.append(directional_wrong_turn_total / episode_steps)
                    aligned_turn_scores.append(aligned_turn_total / episode_steps)
                    angular_velocity_scores.append(angular_velocity_total / episode_steps)
                    left_command_scores.append(left_command_total / episode_steps)
                    right_command_scores.append(right_command_total / episode_steps)
                    action_delta_scores.append(action_delta_total / max(1, episode_steps - 1))
                    saturated_action_rates.append(saturated_action_steps / episode_steps)
                max_final_distance = max(max_final_distance, final_distance)
                if not info["is_success"] and len(failure_samples) < args.failure_samples:
                    if truncated and not info["is_success"]:
                        failure_reason = "timeout"
                    elif info.get("hard_impact_failure", False):
                        failure_reason = "hard_impact"
                    else:
                        failure_reason = "no_progress"
                    failure_samples.append({
                        "episode": episode,
                        "reason": failure_reason,
                        "start": [round(start_x, 2), round(start_y, 2)],
                        "target": [round(target_x, 2), round(target_y, 2)],
                        "target_heading": round(target_heading, 3) if has_target_heading else None,
                        "start_hard_clearance": round(start_hard_clearance, 2) if start_hard_clearance is not None else None,
                        "direct_route_blocked": direct_route_blocked,
                        "final": [round(env.x, 2), round(env.y, 2)],
                        "final_distance": round(final_distance, 2),
                        "steps": episode_steps,
                        "last_hard_object": last_hard_object,
                        "last_hard_severity": round(last_hard_severity, 3),
                        "hard_impact_steps": int(info.get("hard_impact_steps", 0)),
                    })
                break

        hard_contact_episodes += int(episode_hard_contact)
        returns.append(episode_return)

    env.close()
    successful_efficiencies = [
        efficiency
        for efficiency, final_distance in zip(path_efficiencies, final_distances)
        if final_distance <= TARGET_RADIUS_IN
    ]

    report = {
        "checkpoint": args.checkpoint,
        "pins_enabled": args.pins,
        "hard_collisions_enabled": HARD_COLLISIONS_ENABLED,
        "hard_obstacles_enabled": args.hard_obstacles,
        "hard_collision_probability": args.hard_collision_probability,
        "field_object_count": len(FIELD_OBJECTS),
        "hard_object_count": len(HARD_OBJECTS),
        "soft_object_count": len(SOFT_OBJECTS),
        "observation_size": OBS_SIZE,
        "symmetric_policy": args.symmetric_policy,
        "target_heading_probability": args.target_heading_probability,
        "connected_tangent_heading_probability": args.connected_tangent_heading_probability,
        "target_heading_tolerance_rad": TARGET_HEADING_TOLERANCE_RAD,
        "episodes": args.episodes,
        "successes": successes,
        "success_rate": successes / args.episodes,
        "timeouts": timeouts,
        "steps_total": steps_total,
        "segments_reached": segments_reached,
        "avg_steps": steps_total / args.episodes,
        "avg_seconds": (steps_total / args.episodes) * DT,
        "avg_seconds_per_segment": (steps_total / max(1, segments_reached)) * DT,
        "avg_return": safe_mean(returns),
        "avg_final_distance": safe_mean(final_distances),
        "max_final_distance": max_final_distance,
        "avg_ideal_steps": safe_mean(ideal_time_steps),
        "avg_time_ratio": safe_mean(time_ratios),
        "median_time_ratio": safe_median(time_ratios),
        "p90_time_ratio": safe_percentile(time_ratios, 90),
        "avg_straight_distance": safe_mean(straight_distances),
        "avg_optimal_distance": safe_mean(optimal_distances),
        "avg_path_distance": safe_mean(path_distances),
        "avg_path_efficiency": safe_mean(path_efficiencies),
        "median_path_efficiency": safe_median(path_efficiencies),
        "p90_path_efficiency": safe_percentile(path_efficiencies, 90),
        "avg_success_path_efficiency": safe_mean(successful_efficiencies),
        "avg_progress_efficiency": safe_mean(progress_efficiencies),
        "avg_inches_per_step": safe_mean(average_speeds),
        "avg_heading_waste": safe_mean(heading_waste_scores),
        "p90_heading_waste": safe_percentile(heading_waste_scores, 90),
        "avg_bad_heading_drive_rate": safe_mean(bad_heading_drive_rates),
        "p90_bad_heading_drive_rate": safe_percentile(bad_heading_drive_rates, 90),
        "avg_turn_while_moving": safe_mean(turn_while_moving_scores),
        "p90_turn_while_moving": safe_percentile(turn_while_moving_scores, 90),
        "avg_turn_command": safe_mean(turn_command_scores),
        "p90_turn_command": safe_percentile(turn_command_scores, 90),
        "avg_signed_turn_command": safe_mean(signed_turn_scores),
        "median_signed_turn_command": safe_median(signed_turn_scores),
        "p10_signed_turn_command": safe_percentile(signed_turn_scores, 10),
        "p90_signed_turn_command": safe_percentile(signed_turn_scores, 90),
        "avg_turn_bias": safe_mean(turn_bias_scores),
        "p90_turn_bias": safe_percentile(turn_bias_scores, 90),
        "avg_spin_in_place": safe_mean(spin_in_place_scores),
        "p90_spin_in_place": safe_percentile(spin_in_place_scores, 90),
        "avg_unproductive_turn": safe_mean(unproductive_turn_scores),
        "p90_unproductive_turn": safe_percentile(unproductive_turn_scores, 90),
        "avg_heading_correction": safe_mean(heading_correction_scores),
        "p90_heading_correction": safe_percentile(heading_correction_scores, 90),
        "avg_wrong_turn": safe_mean(wrong_turn_scores),
        "p90_wrong_turn": safe_percentile(wrong_turn_scores, 90),
        "avg_directional_wrong_turn": safe_mean(directional_wrong_turn_scores),
        "p90_directional_wrong_turn": safe_percentile(directional_wrong_turn_scores, 90),
        "avg_aligned_turn": safe_mean(aligned_turn_scores),
        "p90_aligned_turn": safe_percentile(aligned_turn_scores, 90),
        "avg_abs_angular_velocity": safe_mean(angular_velocity_scores),
        "avg_abs_left_command": safe_mean(left_command_scores),
        "avg_abs_right_command": safe_mean(right_command_scores),
        "avg_action_delta": safe_mean(action_delta_scores),
        "p90_action_delta": safe_percentile(action_delta_scores, 90),
        "avg_saturated_action_rate": safe_mean(saturated_action_rates),
        "p90_saturated_action_rate": safe_percentile(saturated_action_rates, 90),
        "avg_heading_change_drive_rate": safe_mean(heading_change_drive_scores),
        "p90_heading_change_drive_rate": safe_percentile(heading_change_drive_scores, 90),
        "avg_reverse_drive_rate": safe_mean(reverse_drive_rates) or 0.0,
        "p90_reverse_drive_rate": safe_percentile(reverse_drive_rates, 90) or 0.0,
        "avg_reverse_progress_rate": safe_mean(reverse_progress_rates) or 0.0,
        "avg_reverse_alignment": safe_mean(reverse_alignment_scores) or 0.0,
        "reverse_reward_total": reverse_reward_total,
        "reverse_refusal_penalty_total": reverse_refusal_penalty_total,
        "wall_hits": wall_hits,
        "reverse_wall_hits": reverse_wall_hits,
        "hard_blocker_hits": hard_hits,
        "hard_impact_failures": hard_impact_failures,
        "reverse_hard_blocker_hits": reverse_hard_hits,
        "hard_contact_episodes": hard_contact_episodes,
        "hard_contact_episode_rate": hard_contact_episodes / args.episodes,
        "hard_contact_step_rate": hard_hits / max(1, steps_total),
        "max_consecutive_hard_contact_steps": max_consecutive_hard_contact_steps,
        "top_hard_hit_objects": hard_object_hits.most_common(10),
        "hard_impact_failure_objects": hard_impact_failure_objects.most_common(10),
        "blocked_direct_routes": blocked_direct_routes,
        "blocked_direct_successes": blocked_direct_successes,
        "blocked_direct_success_rate": blocked_direct_successes / blocked_direct_routes if blocked_direct_routes else None,
        "target_heading_episodes": target_heading_episodes,
        "target_heading_successes": target_heading_successes,
        "target_heading_success_rate": target_heading_successes / target_heading_episodes if target_heading_episodes else None,
        "avg_target_heading_abs_error": safe_mean(target_heading_abs_errors),
        "p90_target_heading_abs_error": safe_percentile(target_heading_abs_errors, 90),
        "target_heading_progress_reward_total": target_heading_progress_reward_total,
        "avg_start_hard_clearance": safe_mean(start_hard_clearances),
        "avg_success_start_hard_clearance": safe_mean(success_start_hard_clearances),
        "avg_failure_start_hard_clearance": safe_mean(failure_start_hard_clearances),
        "p10_start_hard_clearance": safe_percentile(start_hard_clearances, 10),
        "failure_samples": failure_samples,
        "hard_proximity_penalty_total": hard_proximity_penalty_total,
        "avg_soft_route_detour_extra": safe_mean(soft_route_detour_extra_values) or 0.0,
        "p90_soft_route_detour_extra": safe_percentile(soft_route_detour_extra_values, 90) or 0.0,
        "soft_route_budget_ok_rate": soft_route_budget_ok_steps / soft_route_budget_steps if soft_route_budget_steps else 1.0,
        "soft_route_budget_steps": soft_route_budget_steps,
        "soft_route_detour_progress_total": soft_route_detour_progress_total,
        "soft_route_budget_escape_reward_total": soft_route_budget_escape_reward_total,
        "soft_route_excess_detour_penalty_total": soft_route_excess_detour_penalty_total,
        "blocked_route_detour_progress_total": blocked_route_detour_progress_total,
        "blocked_route_lateral_escape_progress_total": blocked_route_lateral_escape_progress_total,
        "soft_route_lateral_escape_progress_total": soft_route_lateral_escape_progress_total,
        "blocked_route_closing_penalty_total": blocked_route_closing_penalty_total,
        "blocked_route_clear_reward_total": blocked_route_clear_reward_total,
        "blocked_route_risk_penalty_total": blocked_route_risk_penalty_total,
        "blocked_route_risk_reduction_total": blocked_route_risk_reduction_total,
        "route_subgoal_progress_total": route_subgoal_progress_total,
        "blocked_route_drive_penalty_total": blocked_route_drive_penalty_total,
        "soft_route_drive_penalty_total": soft_route_drive_penalty_total,
        "reverse_near_obstacle_penalty_total": reverse_near_obstacle_penalty_total,
        "hard_escape_progress_total": hard_escape_progress_total,
        "hard_push_penalty_total": hard_push_penalty_total,
        "contact_progress_penalty_total": contact_progress_penalty_total,
        "hard_contact_duration_penalty_total": hard_contact_duration_penalty_total,
        "stuck_escape_progress_total": stuck_escape_progress_total,
        "stuck_push_penalty_total": stuck_push_penalty_total,
        "jitter_penalty_total": jitter_penalty_total,
        "fluid_motion_reward_total": fluid_motion_reward_total,
        "sign_flip_steps": sign_flip_steps,
        "wheel_reversal_total": wheel_reversal_total,
        "recovery_episodes": recovery_episodes,
        "pin_penalty_total": pin_penalty_total,
        "rollout_samples": rollout_samples,
    }

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=2)
            file.write("\n")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
