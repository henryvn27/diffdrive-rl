import math
import os
from pathlib import Path

import gymnasium as gym
import numpy as np
import pygame
from gymnasium import spaces


def reward_float(name, default):
    raw_value = os.environ.get(f"DDRL_{name}")
    if raw_value is None:
        return float(default)
    try:
        return float(raw_value)
    except ValueError:
        return float(default)


FIELD_HALF_IN = 72.0
FIELD_SIZE_IN = 144.0

WINDOW_SIZE = 720

# The PNG includes the white wall border, so field inches must map to
# the inner playable region rather than the full image.
PNG_WALL_PX = 15
PLAYABLE_LEFT_PX = PNG_WALL_PX
PLAYABLE_TOP_PX = PNG_WALL_PX
PLAYABLE_SIZE_PX = WINDOW_SIZE - 2 * PNG_WALL_PX
PX_PER_IN = PLAYABLE_SIZE_PX / FIELD_SIZE_IN

ROBOT_WIDTH_IN = 7.2
ROBOT_LENGTH_IN = 9.6
WHEEL_BASE_IN = 7.2
ROBOT_RADIUS_IN = max(ROBOT_WIDTH_IN, ROBOT_LENGTH_IN) / 2.0

START_CLEARANCE_IN = 14.0
TARGET_CLEARANCE_IN = 14.0
START_OBJECT_CLEARANCE_IN = 6.0
TARGET_OBJECT_CLEARANCE_IN = 4.0
TARGET_RADIUS_IN = 5.0
TARGET_HEADING_TOLERANCE_RAD = 0.25
TARGET_HEADING_APPROACH_RADIUS_IN = 36.0
TARGET_HEADING_APPROACH_WEIGHT = reward_float("TARGET_HEADING_APPROACH_WEIGHT", 2.5)
TARGET_HEADING_FINAL_WEIGHT = reward_float("TARGET_HEADING_FINAL_WEIGHT", 8.0)
TARGET_HEADING_PROGRESS_WEIGHT = reward_float("TARGET_HEADING_PROGRESS_WEIGHT", 6.0)
TARGET_HEADING_WRONG_FINISH_PENALTY = reward_float("TARGET_HEADING_WRONG_FINISH_PENALTY", 4.0)
MIN_START_TARGET_DISTANCE_IN = 24.0
MIN_CONNECTED_TARGET_DISTANCE_IN = 18.0
REVERSE_TARGET_MIN_DISTANCE_IN = 24.0
REVERSE_TARGET_MAX_DISTANCE_IN = 60.0
REVERSE_TARGET_HEADING_NOISE_RAD = 0.45
RECOVERY_START_CLEARANCE_IN = 0.25
RECOVERY_START_TARGET_DISTANCE_IN = 30.0
HARD_FOCUS_MIN_CLEARANCE_IN = 2.0
HARD_FOCUS_MAX_EXTRA_DISTANCE_IN = 24.0

DT = 1.0 / 60.0
MAX_WHEEL_SPEED_IN_S = 64.8
MAX_ANGULAR_SPEED_RAD_S = 5.0
TURN_TRACTION_LINEAR_REDUCTION = 0.85
TURN_TRACTION_DEADBAND = 0.25
FAST_ARC_TURN_GAIN = 1.8
FAST_ARC_MIN_SPEED = 0.20

PROGRESS_WEIGHT = reward_float("PROGRESS_WEIGHT", 5.0)
PATH_LENGTH_WEIGHT = reward_float("PATH_LENGTH_WEIGHT", 0.0)
DISTANCE_WEIGHT = reward_float("DISTANCE_WEIGHT", 0.02)
FACING_ALIGNMENT_WEIGHT = reward_float("FACING_ALIGNMENT_WEIGHT", 1.0)
FACING_ALIGNMENT_DISTANCE_MIN_IN = 8.0
HEADING_USE_WEIGHT = reward_float("HEADING_USE_WEIGHT", 1.2)
HEADING_USE_DISTANCE_MIN_IN = 10.0
REVERSE_INTENT_DEADBAND_IN_S = 4.0
REVERSE_ALIGNMENT_CREDIT = 1.0
REVERSE_FACING_CREDIT = 1.0
REVERSE_PROGRESS_WEIGHT = reward_float("REVERSE_PROGRESS_WEIGHT", 2.0)
REVERSE_ALIGNMENT_BONUS_WEIGHT = reward_float("REVERSE_ALIGNMENT_BONUS_WEIGHT", 0.8)
REVERSE_REFUSAL_WEIGHT = reward_float("REVERSE_REFUSAL_WEIGHT", 0.7)
REVERSE_SAFETY_CLEARANCE_IN = 12.0
REVERSE_NEAR_OBSTACLE_WEIGHT = 0.0
REVERSE_WALL_COLLISION_EXTRA_WEIGHT = 0.0
REVERSE_HARD_COLLISION_EXTRA_WEIGHT = 0.0
TURN_WHILE_MOVING_WEIGHT = reward_float("TURN_WHILE_MOVING_WEIGHT", 0.2)
TURN_WHILE_MOVING_DEADBAND_IN_S = 12.0
TURN_WHILE_MOVING_TURN_DEADBAND = 0.35
DRIVE_HEADING_CHANGE_WEIGHT = reward_float("DRIVE_HEADING_CHANGE_WEIGHT", 0.35)
DRIVE_HEADING_CHANGE_ANGULAR_DEADBAND = 0.06
TURN_COMMAND_WEIGHT = reward_float("TURN_COMMAND_WEIGHT", 0.08)
SPIN_IN_PLACE_WEIGHT = reward_float("SPIN_IN_PLACE_WEIGHT", 1.8)
UNPRODUCTIVE_TURN_WEIGHT = reward_float("UNPRODUCTIVE_TURN_WEIGHT", 0.9)
TURN_BIAS_WEIGHT = reward_float("TURN_BIAS_WEIGHT", 0.04)
HEADING_CORRECTION_WEIGHT = reward_float("HEADING_CORRECTION_WEIGHT", 1.4)
WRONG_TURN_WEIGHT = reward_float("WRONG_TURN_WEIGHT", 0.9)
DIRECTIONAL_TURN_WEIGHT = reward_float("DIRECTIONAL_TURN_WEIGHT", 3.0)
DIRECTIONAL_TURN_HEADING_DEADBAND_RAD = 0.12
DIRECTIONAL_TURN_COMMAND_DEADBAND = 0.04
ALIGNED_TURN_WEIGHT = reward_float("ALIGNED_TURN_WEIGHT", 1.0)
ALIGNED_TURN_HEADING_RAD = 0.35
STRAIGHT_DRIVE_REWARD_WEIGHT = reward_float("STRAIGHT_DRIVE_REWARD_WEIGHT", 1.1)
STRAIGHT_DRIVE_LINEAR_MIN_IN_S = 10.0
STRAIGHT_DRIVE_ANGULAR_MAX_RAD_S = 0.18
FLUID_MOTION_REWARD_WEIGHT = reward_float("FLUID_MOTION_REWARD_WEIGHT", 0.55)
WALL_COLLISION_PENALTY = reward_float("WALL_COLLISION_PENALTY", 250.0)
PROGRESS_CLIP_IN = 4.0
ANGULAR_VELOCITY_WEIGHT = 0

ANGULAR_PENALTY_NEAR = reward_float("ANGULAR_PENALTY_NEAR", 0.6)
ANGULAR_PENALTY_FAR = reward_float("ANGULAR_PENALTY_FAR", 0.03)

TIME_PENALTY = reward_float("TIME_PENALTY", 0.10)

# Proximity shaping: only reward being close when within this radius
PROXIMITY_THRESHOLD_IN = 12.0
# Distance scale for exponential proximity bonus (smaller -> steeper)
DISTANCE_SCALE_IN = 4.0
# Penalty multiplier for negative progress (moving away)
NEG_PROGRESS_PENALTY = reward_float("NEG_PROGRESS_PENALTY", 0.5)


NO_PROGRESS_PENALTY = reward_float("NO_PROGRESS_PENALTY", 1.5)
STUCK_CLEARANCE_IN = 2.0
STUCK_ESCAPE_CLEARANCE_IN = 8.0
STUCK_ESCAPE_PROGRESS_WEIGHT = reward_float("STUCK_ESCAPE_PROGRESS_WEIGHT", 55.0)
STUCK_REVERSE_ESCAPE_WEIGHT = reward_float("STUCK_REVERSE_ESCAPE_WEIGHT", 34.0)
STUCK_PUSH_PENALTY = reward_float("STUCK_PUSH_PENALTY", 70.0)
STUCK_SPEED_PENALTY = reward_float("STUCK_SPEED_PENALTY", 0.7)
SLOW_NEAR_OBSTACLE_WEIGHT = reward_float("SLOW_NEAR_OBSTACLE_WEIGHT", 1.2)
JITTER_SIGN_FLIP_WEIGHT = reward_float("JITTER_SIGN_FLIP_WEIGHT", 5.0)
JITTER_ACTION_REVERSAL_WEIGHT = reward_float("JITTER_ACTION_REVERSAL_WEIGHT", 3.0)
JITTER_LOW_PROGRESS_SCALE = reward_float("JITTER_LOW_PROGRESS_SCALE", 2.0)
LOW_PROGRESS_THRESHOLD_IN = 0.0
HARD_IMPACT_TERMINATE_STEPS = 100000
HARD_IMPACT_SEVERITY_THRESHOLD = 0.01
HARD_IMPACT_TERMINATION_PENALTY = 0.0




STOPPED_LINEAR_THRESHOLD_IN_S = 2.0
STOPPED_ANGULAR_THRESHOLD_RAD_S = 0.25
STOPPED_DISTANCE_THRESHOLD_IN = 8.0
NO_PROGRESS_TERMINATE_STEPS = 180
HARD_RECOVERY_NO_PROGRESS_TERMINATE_STEPS = 600
ACTION_CHANGE_WEIGHT = 0.006
GOAL_REWARD = reward_float("GOAL_REWARD", 200.0)
SMOOTHNESS_WEIGHT = reward_float("SMOOTHNESS_WEIGHT", 0.14)
EFFICIENCY_WEIGHT = reward_float("EFFICIENCY_WEIGHT", 0.2)
TIME_EFFICIENCY_WEIGHT = reward_float("TIME_EFFICIENCY_WEIGHT", 100.0)
HARD_COLLISION_PENALTY = reward_float("HARD_COLLISION_PENALTY", 420.0)
HARD_CONTACT_PROGRESS_PENALTY_WEIGHT = reward_float("HARD_CONTACT_PROGRESS_PENALTY_WEIGHT", 30.0)
HARD_GLANCE_SLIDE_MIN_RATIO = 0.92
HARD_GLANCE_SLIDE_FRACTION = 0.25
HARD_ESCAPE_PROGRESS_WEIGHT = reward_float("HARD_ESCAPE_PROGRESS_WEIGHT", 48.0)
HARD_ESCAPE_PROGRESS_CLIP_IN = 0.75
HARD_CONTACT_PUSH_PENALTY = reward_float("HARD_CONTACT_PUSH_PENALTY", 48.0)
HARD_CONTACT_DURATION_PENALTY = reward_float("HARD_CONTACT_DURATION_PENALTY", 5.0)
HARD_CONTACT_DURATION_SCALE = reward_float("HARD_CONTACT_DURATION_SCALE", 0.18)
HARD_CONTACT_DURATION_CAP = reward_float("HARD_CONTACT_DURATION_CAP", 80.0)
HARD_RECOVERY_MEMORY_STEPS = 90
HARD_PROXIMITY_RADIUS_IN = 8.0
HARD_PROXIMITY_WEIGHT = reward_float("HARD_PROXIMITY_WEIGHT", 0.18)
HARD_PROXIMITY_CAP = 3.0
BLOCKED_ROUTE_DRIVE_WEIGHT = reward_float("BLOCKED_ROUTE_DRIVE_WEIGHT", 8.0)
BLOCKED_ROUTE_DETOUR_PROGRESS_WEIGHT = reward_float("BLOCKED_ROUTE_DETOUR_PROGRESS_WEIGHT", 2.5)
BLOCKED_ROUTE_DETOUR_PROGRESS_CLIP_IN = 3.0
BLOCKED_ROUTE_LATERAL_ESCAPE_WEIGHT = reward_float("BLOCKED_ROUTE_LATERAL_ESCAPE_WEIGHT", 8.0)
BLOCKED_ROUTE_LATERAL_ESCAPE_CLIP_IN = 2.0
BLOCKED_ROUTE_RISK_PENALTY_WEIGHT = reward_float("BLOCKED_ROUTE_RISK_PENALTY_WEIGHT", 3.0)
BLOCKED_ROUTE_RISK_REDUCTION_WEIGHT = reward_float("BLOCKED_ROUTE_RISK_REDUCTION_WEIGHT", 18.0)
BLOCKED_ROUTE_RISK_REDUCTION_CLIP = 0.18
BLOCKED_ROUTE_PROGRESS_RISK_SCALE = 0.65
BLOCKED_ROUTE_CLOSING_WEIGHT = reward_float("BLOCKED_ROUTE_CLOSING_WEIGHT", 3.0)
BLOCKED_ROUTE_TARGET_ALIGNMENT_SCALE = 0.15
BLOCKED_ROUTE_TARGET_BLEND_BASE = reward_float("BLOCKED_ROUTE_TARGET_BLEND_BASE", 0.60)
BLOCKED_ROUTE_TARGET_BLEND_RISK = reward_float("BLOCKED_ROUTE_TARGET_BLEND_RISK", 0.35)
BLOCKED_ROUTE_TURN_PENALTY_SCALE = 0.25
BLOCKED_ROUTE_FORWARD_RADIUS_IN = 48.0
BLOCKED_ROUTE_LATERAL_RADIUS_IN = 14.0
BLOCKED_ROUTE_CLEAR_REWARD = reward_float("BLOCKED_ROUTE_CLEAR_REWARD", 45.0)
ROUTE_SUBGOAL_CLEARANCE_IN = 10.0
ROUTE_SUBGOAL_PROGRESS_WEIGHT = reward_float("ROUTE_SUBGOAL_PROGRESS_WEIGHT", 3.0)
ROUTE_SUBGOAL_PROGRESS_CLIP_IN = 3.0
WALL_PROXIMITY_RADIUS_IN = 6.0
WALL_PROXIMITY_WEIGHT = reward_float("WALL_PROXIMITY_WEIGHT", 0.10)
WALL_PROXIMITY_CAP = 1.5


GOAL_SIZE_IN = 6.0
MATCH_LOADER_WIDTH_IN = 7.0
MATCH_LOADER_DEPTH_IN = 6.0
CUP_SIZE_IN = 2.5
PIN_WIDTH_IN = 2.5
PIN_LENGTH_IN = 6.0
SOFT_CONTACT_PENALTY = reward_float("SOFT_CONTACT_PENALTY", 85.0)
SOFT_PROXIMITY_RADIUS_IN = 11.0
SOFT_PROXIMITY_WEIGHT = reward_float("SOFT_PROXIMITY_WEIGHT", 0.75)
SOFT_PROXIMITY_CAP = 8.0
SOFT_ROUTE_DRIVE_WEIGHT = reward_float("SOFT_ROUTE_DRIVE_WEIGHT", 8.0)
SOFT_ROUTE_FORWARD_RADIUS_IN = 44.0
SOFT_ROUTE_LATERAL_RADIUS_IN = 13.0
SOFT_ROUTE_CLEARANCE_IN = 7.0
SOFT_ROUTE_TARGET_BLEND = reward_float("SOFT_ROUTE_TARGET_BLEND", 0.35)
SOFT_ROUTE_TARGET_BLEND_RISK = reward_float("SOFT_ROUTE_TARGET_BLEND_RISK", 0.25)
SOFT_ROUTE_LATERAL_ESCAPE_WEIGHT = reward_float("SOFT_ROUTE_LATERAL_ESCAPE_WEIGHT", 4.5)
SOFT_ROUTE_LATERAL_ESCAPE_CLIP_IN = 2.0
SOFT_ROUTE_DETOUR_BUDGET_IN = reward_float("SOFT_ROUTE_DETOUR_BUDGET_IN", 24.0)
SOFT_ROUTE_BUDGET_ESCAPE_WEIGHT = reward_float("SOFT_ROUTE_BUDGET_ESCAPE_WEIGHT", 5.0)
SOFT_ROUTE_DETOUR_REDUCTION_WEIGHT = reward_float("SOFT_ROUTE_DETOUR_REDUCTION_WEIGHT", 1.0)
SOFT_ROUTE_EXCESS_DETOUR_WEIGHT = reward_float("SOFT_ROUTE_EXCESS_DETOUR_WEIGHT", 0.05)
SOFT_ROUTE_EXCESS_DETOUR_CAP = reward_float("SOFT_ROUTE_EXCESS_DETOUR_CAP", 2.0)

HARD_COLLISIONS_ENABLED = True
DRAW_OBSTACLES = True


def make_field_object(name, kind, cx, cy, width, height):
    return {
        "name": name,
        "kind": kind,
        "cx": float(cx),
        "cy": float(cy),
        "width": float(width),
        "height": float(height),
    }


def build_hard_objects():
    goals = [
        (0.0, 0.0),
        (-48.0, -24.0),
        (-24.0, -48.0),
        (24.0, -48.0),
        (48.0, -24.0),
        (-48.0, 24.0),
        (-24.0, 48.0),
        (24.0, 48.0),
        (48.0, 24.0),
    ]
    objects = [
        make_field_object(f"goal_{index}", "hard", x, y, GOAL_SIZE_IN, GOAL_SIZE_IN)
        for index, (x, y) in enumerate(goals)
    ]

    for x in (-60.0, 60.0):
        for y in (-69.0, 69.0):
            side = "top" if y > 0.0 else "bottom"
            objects.append(
                make_field_object(
                    f"match_loader_{side}_{int(x)}",
                    "hard",
                    x,
                    y,
                    MATCH_LOADER_WIDTH_IN,
                    MATCH_LOADER_DEPTH_IN,
                )
            )

    return objects


def build_soft_objects():
    objects = []

    stack_width = 3.0 * CUP_SIZE_IN
    stack_center = FIELD_HALF_IN - CUP_SIZE_IN / 2.0
    for x in (-24.0, 24.0):
        objects.append(make_field_object(f"wall_cups_top_{int(x)}", "soft", x, stack_center, stack_width, CUP_SIZE_IN))
        objects.append(make_field_object(f"wall_cups_bottom_{int(x)}", "soft", x, -stack_center, stack_width, CUP_SIZE_IN))
    for y in (-24.0, 24.0):
        objects.append(make_field_object(f"wall_cups_right_{int(y)}", "soft", stack_center, y, CUP_SIZE_IN, stack_width))
        objects.append(make_field_object(f"wall_cups_left_{int(y)}", "soft", -stack_center, y, CUP_SIZE_IN, stack_width))

    vertical_pin_cups = [
        (-48.0, 48.0),
        (-24.0, 24.0),
        (24.0, -24.0),
        (48.0, -48.0),
        (0.0, 24.0),
        (24.0, 0.0),
        (0.0, -24.0),
        (-24.0, 0.0),
    ]
    for index, (x, y) in enumerate(vertical_pin_cups):
        objects.append(make_field_object(f"vertical_pin_cup_{index}", "soft", x, y, CUP_SIZE_IN, CUP_SIZE_IN))

    pin_offset = CUP_SIZE_IN / 2.0 + PIN_LENGTH_IN / 2.0
    for index, (x, y) in enumerate([(24.0, 24.0), (48.0, 48.0), (-24.0, -24.0), (-48.0, -48.0)]):
        objects.append(make_field_object(f"plus_{index}_cup", "soft", x, y, CUP_SIZE_IN, CUP_SIZE_IN))
        objects.append(make_field_object(f"plus_{index}_left_pin", "soft", x - pin_offset, y, PIN_LENGTH_IN, PIN_WIDTH_IN))
        objects.append(make_field_object(f"plus_{index}_right_pin", "soft", x + pin_offset, y, PIN_LENGTH_IN, PIN_WIDTH_IN))
        objects.append(make_field_object(f"plus_{index}_top_pin", "soft", x, y + pin_offset, PIN_WIDTH_IN, PIN_LENGTH_IN))
        objects.append(make_field_object(f"plus_{index}_bottom_pin", "soft", x, y - pin_offset, PIN_WIDTH_IN, PIN_LENGTH_IN))

    return objects


HARD_OBJECTS = build_hard_objects()
BALANCED_ROUTE_HARD_OBJECTS = [obj for obj in HARD_OBJECTS if obj["name"].startswith("goal_")]
BALANCED_FOCUS_HARD_OBJECTS = HARD_OBJECTS
SOFT_OBJECTS = build_soft_objects()
FIELD_OBJECTS = HARD_OBJECTS + SOFT_OBJECTS
HARD_BLOCKERS = HARD_OBJECTS
SOFT_PINS = SOFT_OBJECTS

# Observation layout:
# base 22:
# target_forward, target_left, distance, heading_error,
# next_target_forward, next_target_left, next_target_distance, has_next_target,
# prev_left, prev_right, linear_velocity, angular_velocity,
# hard_clearance, wall_clearance, soft_clearance, nearest_clearance,
# hard_impact_steps, no_progress_steps,
# target_heading_error, has_target_heading,
# next_target_heading_error, has_next_target_heading
#
# route hint 14:
# direct_route_blocked, blocker_forward, blocker_left, blocker_distance,
# left_detour_forward, left_detour_left, right_detour_forward, right_detour_left,
# soft_route_blocked, soft_forward, soft_left, soft_distance, soft_width, soft_height
#
# field objects:
# each object gives forward, left, distance, width, height, hard_flag.
BASE_OBS_SIZE = 22
ROUTE_HINT_OBS_SIZE = 14
OBJECT_FEATURES_PER = 6
OBJECT_OBS_START = BASE_OBS_SIZE + ROUTE_HINT_OBS_SIZE
OBS_SIZE = OBJECT_OBS_START + len(FIELD_OBJECTS) * OBJECT_FEATURES_PER


def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def clamp(value, lower, upper):
    return max(lower, min(upper, value))


def field_to_screen(x_in, y_in):
    sx = PLAYABLE_LEFT_PX + (x_in + FIELD_HALF_IN) * PX_PER_IN
    sy = PLAYABLE_TOP_PX + (FIELD_HALF_IN - y_in) * PX_PER_IN
    return int(sx), int(sy)


def screen_to_field(sx, sy):
    x = (sx - PLAYABLE_LEFT_PX) / PX_PER_IN - FIELD_HALF_IN
    y = FIELD_HALF_IN - (sy - PLAYABLE_TOP_PX) / PX_PER_IN
    return float(x), float(y)


def point_in_rect(px, py, cx, cy, width, height, extra=0.0):
    return (
        abs(px - cx) <= width / 2.0 + extra
        and abs(py - cy) <= height / 2.0 + extra
    )


def rect_clearance(px, py, cx, cy, width, height):
    dx = abs(px - cx) - width / 2.0
    dy = abs(py - cy) - height / 2.0
    outside_x = max(dx, 0.0)
    outside_y = max(dy, 0.0)
    outside_dist = math.hypot(outside_x, outside_y)

    if dx <= 0.0 and dy <= 0.0:
        return max(dx, dy)

    return outside_dist


def object_collides(px, py, obj, extra=ROBOT_RADIUS_IN):
    return point_in_rect(px, py, obj["cx"], obj["cy"], obj["width"], obj["height"], extra=extra)


def object_clearance(px, py, obj):
    return rect_clearance(px, py, obj["cx"], obj["cy"], obj["width"], obj["height"]) - ROBOT_RADIUS_IN


def robot_corners_at(px, py, theta):
    half_length = ROBOT_LENGTH_IN / 2.0
    half_width = ROBOT_WIDTH_IN / 2.0
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    corners = []
    for local_x, local_y in (
        (+half_length, +half_width),
        (+half_length, -half_width),
        (-half_length, -half_width),
        (-half_length, +half_width),
    ):
        corners.append((
            px + local_x * cos_t - local_y * sin_t,
            py + local_x * sin_t + local_y * cos_t,
        ))
    return corners


def object_corners(obj):
    half_width = obj["width"] / 2.0
    half_height = obj["height"] / 2.0
    return [
        (obj["cx"] - half_width, obj["cy"] - half_height),
        (obj["cx"] + half_width, obj["cy"] - half_height),
        (obj["cx"] + half_width, obj["cy"] + half_height),
        (obj["cx"] - half_width, obj["cy"] + half_height),
    ]


def _project_polygon(points, axis_x, axis_y):
    values = [x * axis_x + y * axis_y for x, y in points]
    return min(values), max(values)


def _polygon_axes(points):
    axes = []
    for index, (x1, y1) in enumerate(points):
        x2, y2 = points[(index + 1) % len(points)]
        edge_x = x2 - x1
        edge_y = y2 - y1
        length = math.hypot(edge_x, edge_y)
        if length <= 1e-9:
            continue
        axes.append((-edge_y / length, edge_x / length))
    return axes


def polygons_intersect(poly_a, poly_b):
    for axis_x, axis_y in _polygon_axes(poly_a) + _polygon_axes(poly_b):
        min_a, max_a = _project_polygon(poly_a, axis_x, axis_y)
        min_b, max_b = _project_polygon(poly_b, axis_x, axis_y)
        if max_a < min_b or max_b < min_a:
            return False
    return True


def robot_collides_with_object(px, py, theta, obj):
    return polygons_intersect(robot_corners_at(px, py, theta), object_corners(obj))


def robot_object_clearance(px, py, theta, obj):
    robot_poly = robot_corners_at(px, py, theta)
    obj_poly = object_corners(obj)
    min_overlap = float("inf")
    max_separation = 0.0
    separated = False
    for axis_x, axis_y in _polygon_axes(robot_poly) + _polygon_axes(obj_poly):
        min_robot, max_robot = _project_polygon(robot_poly, axis_x, axis_y)
        min_obj, max_obj = _project_polygon(obj_poly, axis_x, axis_y)
        if max_robot < min_obj:
            separated = True
            max_separation = max(max_separation, min_obj - max_robot)
        elif max_obj < min_robot:
            separated = True
            max_separation = max(max_separation, min_robot - max_obj)
        else:
            min_overlap = min(min_overlap, min(max_robot, max_obj) - max(min_robot, min_obj))
    if separated:
        return max_separation
    return -min_overlap


def collides_with_hard_blocker(px, py, theta=0.0):
    for obj in HARD_BLOCKERS:
        if robot_collides_with_object(px, py, theta, obj):
            return True
    return False


def colliding_hard_blocker(px, py, theta=0.0):
    for obj in HARD_BLOCKERS:
        if robot_collides_with_object(px, py, theta, obj):
            return obj
    return None


def collides_with_field_object(px, py):
    for obj in FIELD_OBJECTS:
        if object_collides(px, py, obj):
            return True
    return False


def has_field_object_clearance(px, py, clearance):
    for obj in FIELD_OBJECTS:
        if object_clearance(px, py, obj) < clearance:
            return False
    return True


def has_balanced_route_endpoint_clearance(px, py, hard_clearance):
    for obj in HARD_OBJECTS:
        if object_clearance(px, py, obj) < hard_clearance:
            return False
    for obj in SOFT_OBJECTS:
        if object_clearance(px, py, obj) < -0.5:
            return False
    return True


def segment_intersects_inflated_rect(x1, y1, x2, y2, obj, extra):
    min_x = obj["cx"] - obj["width"] / 2.0 - extra
    max_x = obj["cx"] + obj["width"] / 2.0 + extra
    min_y = obj["cy"] - obj["height"] / 2.0 - extra
    max_y = obj["cy"] + obj["height"] / 2.0 + extra

    dx = x2 - x1
    dy = y2 - y1
    t0 = 0.0
    t1 = 1.0
    for p, q in (
        (-dx, x1 - min_x),
        (dx, max_x - x1),
        (-dy, y1 - min_y),
        (dy, max_y - y1),
    ):
        if abs(p) < 1e-9:
            if q < 0.0:
                return False
            continue
        ratio = q / p
        if p < 0.0:
            if ratio > t1:
                return False
            t0 = max(t0, ratio)
        else:
            if ratio < t0:
                return False
            t1 = min(t1, ratio)

    return t0 <= t1


def impact_penalty(base_penalty, severity):
    if severity <= 0.0:
        return 0.0
    shaped_severity = 0.05 + 0.95 * severity * severity
    return base_penalty * shaped_severity


class DiffDriveWaypointEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(
        self,
        render_mode=None,
        max_steps=900,
        pins_enabled=True,
        hard_obstacles_enabled=True,
        hard_collision_probability=1.0,
        blocked_route_probability=0.0,
        balanced_hard_route_probability=0.0,
        balanced_hard_focus_probability=0.0,
        reverse_target_probability=0.0,
        recovery_start_probability=0.0,
        connected_probability=0.0,
        connected_min_segments=2,
        connected_max_segments=5,
        target_heading_probability=0.0,
        connected_tangent_heading_probability=None,
    ):
        super().__init__()

        self.render_mode = render_mode
        self.max_steps = max_steps
        self.connected_probability = connected_probability
        self.connected_min_segments = connected_min_segments
        self.connected_max_segments = connected_max_segments
        self.target_heading_probability = clamp(float(target_heading_probability), 0.0, 1.0)
        if connected_tangent_heading_probability is None:
            connected_tangent_heading_probability = target_heading_probability
        self.connected_tangent_heading_probability = clamp(float(connected_tangent_heading_probability), 0.0, 1.0)
        self.pins_enabled = pins_enabled
        self.hard_obstacles_enabled = hard_obstacles_enabled
        self.hard_collision_probability = clamp(float(hard_collision_probability), 0.0, 1.0)
        self.blocked_route_probability = clamp(float(blocked_route_probability), 0.0, 1.0)
        self.balanced_hard_route_probability = clamp(float(balanced_hard_route_probability), 0.0, 1.0)
        self.balanced_hard_focus_probability = clamp(float(balanced_hard_focus_probability), 0.0, 1.0)
        self.reverse_target_probability = clamp(float(reverse_target_probability), 0.0, 1.0)
        self.recovery_start_probability = clamp(float(recovery_start_probability), 0.0, 1.0)
        self.hard_collision_active = self.hard_obstacles_enabled and self.hard_collision_probability >= 1.0

        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-100.0, 100.0, shape=(OBS_SIZE,), dtype=np.float32)

        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0

        self.target_x = 0.0
        self.target_y = 0.0
        self.target_heading = 0.0
        self.has_target_heading = False
        self.next_target_x = 0.0
        self.next_target_y = 0.0
        self.next_target_heading = 0.0
        self.has_next_target_heading = False
        self.has_next_target = False
        self.connected_mode = False
        self.segments_remaining = 1

        self.prev_distance = 0.0
        self.prev_target_heading_abs_error = 0.0
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.prev_linear_command = 0.0

        self.linear_velocity = 0.0
        self.angular_velocity = 0.0

        self.steps = 0
        self.segment_steps = 0
        self.no_progress_steps = 0
        self.hard_impact_steps = 0
        self.hard_contact_duration_steps = 0
        self.stuck_recovery_episode = False
        self.recovery_escape_angle = 0.0

        self.screen = None
        self.clock = None
        self.field_bg = None
        self.extra_waypoints = []
        self.hit_soft_object_names = set()
        self.telemetry_lines = []
        self.balanced_hard_object_index = 0
        self.balanced_hard_focus_index = 0

    def _next_balanced_hard_object(self):
        obj = BALANCED_ROUTE_HARD_OBJECTS[self.balanced_hard_object_index % len(BALANCED_ROUTE_HARD_OBJECTS)]
        self.balanced_hard_object_index += 1
        return obj

    def _next_balanced_focus_object(self):
        obj = BALANCED_FOCUS_HARD_OBJECTS[self.balanced_hard_focus_index % len(BALANCED_FOCUS_HARD_OBJECTS)]
        self.balanced_hard_focus_index += 1
        return obj

    def _sample_pose(self):
        low = -FIELD_HALF_IN + START_CLEARANCE_IN
        high = FIELD_HALF_IN - START_CLEARANCE_IN

        for _ in range(1000):
            x = float(self.np_random.uniform(low, high))
            y = float(self.np_random.uniform(low, high))

            obstacles_enabled = self.hard_obstacles_enabled or self.pins_enabled
            if (not obstacles_enabled) or has_field_object_clearance(x, y, START_OBJECT_CLEARANCE_IN):
                self.x = x
                self.y = y
                self.theta = float(self.np_random.uniform(-math.pi, math.pi))
                return

        self.x = -60.0
        self.y = 0.0
        self.theta = 0.0

    def _sample_recovery_pose(self):
        if not self.hard_obstacles_enabled:
            return False

        candidates = []
        for obj in HARD_OBJECTS:
            for side_x, side_y in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
                clearance = RECOVERY_START_CLEARANCE_IN
                x = obj["cx"] + side_x * (obj["width"] * 0.5 + ROBOT_RADIUS_IN + clearance)
                y = obj["cy"] + side_y * (obj["height"] * 0.5 + ROBOT_RADIUS_IN + clearance)
                if (
                    -FIELD_HALF_IN + ROBOT_RADIUS_IN <= x <= FIELD_HALF_IN - ROBOT_RADIUS_IN
                    and -FIELD_HALF_IN + ROBOT_RADIUS_IN <= y <= FIELD_HALF_IN - ROBOT_RADIUS_IN
                    and not collides_with_hard_blocker(x, y)
                ):
                    candidates.append((x, y, math.atan2(-side_y, -side_x)))

        wall = FIELD_HALF_IN - ROBOT_RADIUS_IN - RECOVERY_START_CLEARANCE_IN
        for x in (-48.0, -24.0, 0.0, 24.0, 48.0):
            candidates.append((x, wall, math.pi / 2.0))
            candidates.append((x, -wall, -math.pi / 2.0))
        for y in (-48.0, -24.0, 0.0, 24.0, 48.0):
            candidates.append((wall, y, 0.0))
            candidates.append((-wall, y, math.pi))

        if not candidates:
            return False

        for _ in range(200):
            x, y, stuck_heading = candidates[int(self.np_random.integers(0, len(candidates)))]
            if self.hard_obstacles_enabled and collides_with_hard_blocker(x, y):
                continue
            if self.pins_enabled and not has_field_object_clearance(x, y, -0.5):
                continue
            self.x = float(x)
            self.y = float(y)
            self.theta = wrap_angle(stuck_heading + float(self.np_random.uniform(-0.25, 0.25)))
            self.recovery_escape_angle = wrap_angle(stuck_heading + math.pi)
            self.stuck_recovery_episode = True
            return True

        return False

    def _sample_recovery_target(self):
        low = -FIELD_HALF_IN + TARGET_CLEARANCE_IN
        high = FIELD_HALF_IN - TARGET_CLEARANCE_IN
        for _ in range(200):
            distance = float(self.np_random.uniform(RECOVERY_START_TARGET_DISTANCE_IN, RECOVERY_START_TARGET_DISTANCE_IN + 28.0))
            angle = self.recovery_escape_angle + float(self.np_random.uniform(-0.35, 0.35))
            tx = self.x + math.cos(angle) * distance
            ty = self.y + math.sin(angle) * distance
            if tx < low or tx > high or ty < low or ty > high:
                continue
            if (self.hard_obstacles_enabled or self.pins_enabled) and not has_field_object_clearance(
                tx,
                ty,
                TARGET_OBJECT_CLEARANCE_IN,
            ):
                continue
            return float(tx), float(ty)

        return self._sample_target_from(
            self.x,
            self.y,
            RECOVERY_START_TARGET_DISTANCE_IN,
            prefer_blocked=False,
        )

    def _sample_clear_point_near_hard_object(self, obj, low, high, object_clearance_in, origin_x=None, origin_y=None, min_distance=0.0):
        directions = []
        center_dx = -obj["cx"]
        center_dy = -obj["cy"]
        center_distance = math.hypot(center_dx, center_dy)
        if center_distance > 1e-6:
            directions.append((center_dx / center_distance, center_dy / center_distance))
        directions.extend(((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)))

        for attempt in range(180):
            if attempt < len(directions):
                ux, uy = directions[attempt]
            else:
                angle = float(self.np_random.uniform(-math.pi, math.pi))
                ux = math.cos(angle)
                uy = math.sin(angle)
            object_radius = 0.5 * (abs(ux) * obj["width"] + abs(uy) * obj["height"])
            distance = (
                object_radius
                + ROBOT_RADIUS_IN
                + max(HARD_FOCUS_MIN_CLEARANCE_IN, object_clearance_in)
                + float(self.np_random.uniform(0.0, HARD_FOCUS_MAX_EXTRA_DISTANCE_IN))
            )
            x = obj["cx"] + ux * distance
            y = obj["cy"] + uy * distance

            if x < low or x > high or y < low or y > high:
                continue
            if origin_x is not None and math.hypot(x - origin_x, y - origin_y) <= min_distance:
                continue
            if not has_balanced_route_endpoint_clearance(x, y, object_clearance_in):
                continue
            return float(x), float(y)

        return None

    def _sample_balanced_hard_focus_pose(self):
        if not self.hard_obstacles_enabled or not BALANCED_FOCUS_HARD_OBJECTS:
            return False

        low = -FIELD_HALF_IN + START_CLEARANCE_IN
        high = FIELD_HALF_IN - START_CLEARANCE_IN
        for object_attempt in range(len(BALANCED_FOCUS_HARD_OBJECTS)):
            obj = self._next_balanced_focus_object()
            attempts = 2 if object_attempt == 0 else 1
            for _ in range(attempts):
                sampled = self._sample_clear_point_near_hard_object(
                    obj,
                    low,
                    high,
                    START_OBJECT_CLEARANCE_IN,
                )
                if sampled is None:
                    continue
                self.x, self.y = sampled
                self.theta = float(self.np_random.uniform(-math.pi, math.pi))
                return True

        return False

    def _sample_balanced_hard_focus_target_from(self, origin_x, origin_y, min_distance):
        if not self.hard_obstacles_enabled or not BALANCED_FOCUS_HARD_OBJECTS:
            return None

        low = -FIELD_HALF_IN + TARGET_CLEARANCE_IN
        high = FIELD_HALF_IN - TARGET_CLEARANCE_IN
        for object_attempt in range(len(BALANCED_FOCUS_HARD_OBJECTS)):
            obj = self._next_balanced_focus_object()
            attempts = 2 if object_attempt == 0 else 1
            for _ in range(attempts):
                sampled = self._sample_clear_point_near_hard_object(
                    obj,
                    low,
                    high,
                    TARGET_OBJECT_CLEARANCE_IN,
                    origin_x=origin_x,
                    origin_y=origin_y,
                    min_distance=min_distance,
                )
                if sampled is not None:
                    return sampled

        return None

    def _sample_balanced_hard_route(self, min_distance):
        if not self.hard_obstacles_enabled or not BALANCED_ROUTE_HARD_OBJECTS:
            return False

        low = -FIELD_HALF_IN + START_CLEARANCE_IN
        high = FIELD_HALF_IN - START_CLEARANCE_IN
        target_low = -FIELD_HALF_IN + TARGET_CLEARANCE_IN
        target_high = FIELD_HALF_IN - TARGET_CLEARANCE_IN

        for object_attempt in range(len(BALANCED_ROUTE_HARD_OBJECTS)):
            obj = self._next_balanced_hard_object()
            attempts = 140 if object_attempt == 0 else 35
            for _ in range(attempts):
                angle = float(self.np_random.uniform(-math.pi, math.pi))
                ux = math.cos(angle)
                uy = math.sin(angle)
                px = -uy
                py = ux

                half_span = 0.5 * (abs(px) * obj["width"] + abs(py) * obj["height"])
                lateral = float(self.np_random.uniform(-0.65 * half_span, 0.65 * half_span))
                center_x = obj["cx"] + px * lateral
                center_y = obj["cy"] + py * lateral

                obstacle_radius_along = 0.5 * (abs(ux) * obj["width"] + abs(uy) * obj["height"])
                start_distance = float(self.np_random.uniform(10.0, 54.0)) + obstacle_radius_along + ROBOT_RADIUS_IN
                target_distance = float(self.np_random.uniform(10.0, 54.0)) + obstacle_radius_along + ROBOT_RADIUS_IN

                x = center_x - ux * start_distance
                y = center_y - uy * start_distance
                tx = center_x + ux * target_distance
                ty = center_y + uy * target_distance

                if not (low <= x <= high and low <= y <= high):
                    continue
                if not (target_low <= tx <= target_high and target_low <= ty <= target_high):
                    continue
                if math.hypot(tx - x, ty - y) <= min_distance:
                    continue
                if not has_balanced_route_endpoint_clearance(x, y, START_OBJECT_CLEARANCE_IN):
                    continue
                if not has_balanced_route_endpoint_clearance(tx, ty, TARGET_OBJECT_CLEARANCE_IN):
                    continue
                if not segment_intersects_inflated_rect(x, y, tx, ty, obj, ROBOT_RADIUS_IN + 1.0):
                    continue

                self.x = float(x)
                self.y = float(y)
                self.theta = wrap_angle(angle + float(self.np_random.uniform(-0.75, 0.75)))
                self.target_x = float(tx)
                self.target_y = float(ty)
                return True

        return False

    def _direct_route_blocked(self, origin_x, origin_y, target_x, target_y):
        if not self.hard_obstacles_enabled:
            return False

        direct_distance = math.hypot(target_x - origin_x, target_y - origin_y)
        if direct_distance <= 1e-6:
            return False

        extra = ROBOT_RADIUS_IN + 1.0
        for obj in HARD_OBJECTS:
            if segment_intersects_inflated_rect(origin_x, origin_y, target_x, target_y, obj, extra):
                return True
        return False

    def _sample_target_from(self, origin_x, origin_y, min_distance, prefer_blocked=False):
        low = -FIELD_HALF_IN + TARGET_CLEARANCE_IN
        high = FIELD_HALF_IN - TARGET_CLEARANCE_IN
        want_blocked = False
        if prefer_blocked and self.hard_obstacles_enabled and self.blocked_route_probability > 0.0:
            want_blocked = self.np_random.random() < self.blocked_route_probability

        if (
            want_blocked
            and self.balanced_hard_route_probability > 0.0
            and self.np_random.random() < self.balanced_hard_route_probability
        ):
            sampled = self._sample_balanced_target_from(origin_x, origin_y, min_distance)
            if sampled is not None:
                return sampled

        if (
            not want_blocked
            and self.balanced_hard_focus_probability > 0.0
            and self.np_random.random() < self.balanced_hard_focus_probability
        ):
            sampled = self._sample_balanced_hard_focus_target_from(origin_x, origin_y, min_distance)
            if sampled is not None:
                return sampled

        for _ in range(3000):
            tx = float(self.np_random.uniform(low, high))
            ty = float(self.np_random.uniform(low, high))

            obstacles_enabled = self.hard_obstacles_enabled or self.pins_enabled
            if obstacles_enabled and not has_field_object_clearance(tx, ty, TARGET_OBJECT_CLEARANCE_IN):
                continue

            if math.hypot(tx - origin_x, ty - origin_y) <= min_distance:
                continue

            if want_blocked and not self._direct_route_blocked(origin_x, origin_y, tx, ty):
                continue

            return tx, ty

        if want_blocked:
            return self._sample_target_from(origin_x, origin_y, min_distance, prefer_blocked=False)

        return 0.0, 36.0

    def _sample_balanced_target_from(self, origin_x, origin_y, min_distance):
        if not self.hard_obstacles_enabled or not BALANCED_ROUTE_HARD_OBJECTS:
            return None

        low = -FIELD_HALF_IN + TARGET_CLEARANCE_IN
        high = FIELD_HALF_IN - TARGET_CLEARANCE_IN
        for object_attempt in range(len(BALANCED_ROUTE_HARD_OBJECTS)):
            obj = self._next_balanced_hard_object()
            attempts = 140 if object_attempt == 0 else 35
            for _ in range(attempts):
                dx = obj["cx"] - origin_x
                dy = obj["cy"] - origin_y
                distance_to_object = math.hypot(dx, dy)
                if distance_to_object < ROBOT_RADIUS_IN + 8.0:
                    continue

                ux = dx / distance_to_object
                uy = dy / distance_to_object
                px = -uy
                py = ux
                half_span = 0.5 * (abs(px) * obj["width"] + abs(py) * obj["height"])
                lateral = float(self.np_random.uniform(-0.55 * half_span, 0.55 * half_span))
                obstacle_radius_along = 0.5 * (abs(ux) * obj["width"] + abs(uy) * obj["height"])
                target_distance = float(self.np_random.uniform(10.0, 58.0)) + obstacle_radius_along + ROBOT_RADIUS_IN

                tx = obj["cx"] + px * lateral + ux * target_distance
                ty = obj["cy"] + py * lateral + uy * target_distance

                if tx < low or tx > high or ty < low or ty > high:
                    continue
                if math.hypot(tx - origin_x, ty - origin_y) <= min_distance:
                    continue
                if not has_balanced_route_endpoint_clearance(tx, ty, TARGET_OBJECT_CLEARANCE_IN):
                    continue
                if not segment_intersects_inflated_rect(origin_x, origin_y, tx, ty, obj, ROBOT_RADIUS_IN + 1.0):
                    continue

                return float(tx), float(ty)

        return None

    def _sample_target(self):
        if self.reverse_target_probability > 0.0 and self.np_random.random() < self.reverse_target_probability:
            sampled = self._sample_reverse_target()
            if sampled is not None:
                self.target_x, self.target_y = sampled
                return

        self.target_x, self.target_y = self._sample_target_from(
            self.x,
            self.y,
            MIN_START_TARGET_DISTANCE_IN,
            prefer_blocked=True,
        )

    def _sample_reverse_target(self):
        low = -FIELD_HALF_IN + TARGET_CLEARANCE_IN
        high = FIELD_HALF_IN - TARGET_CLEARANCE_IN

        for _ in range(300):
            distance = float(
                self.np_random.uniform(
                    REVERSE_TARGET_MIN_DISTANCE_IN,
                    REVERSE_TARGET_MAX_DISTANCE_IN,
                )
            )
            angle = self.theta + math.pi + float(
                self.np_random.uniform(
                    -REVERSE_TARGET_HEADING_NOISE_RAD,
                    REVERSE_TARGET_HEADING_NOISE_RAD,
                )
            )
            tx = self.x + math.cos(angle) * distance
            ty = self.y + math.sin(angle) * distance

            if tx < low or tx > high or ty < low or ty > high:
                continue

            obstacles_enabled = self.hard_obstacles_enabled or self.pins_enabled
            if obstacles_enabled and not has_field_object_clearance(tx, ty, TARGET_OBJECT_CLEARANCE_IN):
                continue

            return float(tx), float(ty)

        return None

    def _sample_next_target(self):
        self.next_target_x, self.next_target_y = self._sample_target_from(
            self.target_x,
            self.target_y,
            MIN_CONNECTED_TARGET_DISTANCE_IN,
            prefer_blocked=True,
        )
        self.next_target_heading, self.has_next_target_heading = self._sample_target_heading()
        self._maybe_assign_connected_tangent_heading()
        self.has_next_target = True

    def _advance_connected_target(self):
        self.target_x = self.next_target_x
        self.target_y = self.next_target_y
        self.target_heading = self.next_target_heading
        self.has_target_heading = self.has_next_target_heading
        self.segments_remaining -= 1
        self.hit_soft_object_names.clear()

        if self.segments_remaining > 1:
            self._sample_next_target()
        else:
            self.next_target_x = self.target_x
            self.next_target_y = self.target_y
            self.next_target_heading = self.target_heading
            self.has_next_target_heading = False
            self.has_next_target = False

        self.prev_distance = self._distance()
        self.initial_distance = self.prev_distance
        self.prev_target_heading_abs_error = abs(self._target_heading_error()) if self.has_target_heading else 0.0
        self.no_progress_steps = 0
        self.segment_steps = 0

    def _sample_target_heading(self):
        if self.target_heading_probability <= 0.0 or self.np_random.random() >= self.target_heading_probability:
            return 0.0, False
        return float(self.np_random.uniform(-math.pi, math.pi)), True

    def _maybe_assign_connected_tangent_heading(self):
        if self.connected_tangent_heading_probability <= 0.0:
            return
        if self.np_random.random() >= self.connected_tangent_heading_probability:
            return
        dx = self.next_target_x - self.target_x
        dy = self.next_target_y - self.target_y
        if math.hypot(dx, dy) <= 1e-6:
            return
        self.target_heading = math.atan2(dy, dx)
        self.has_target_heading = True

    def _target_heading_error(self):
        if not self.has_target_heading:
            return 0.0
        return wrap_angle(self.target_heading - self.theta)

    def _next_target_heading_error(self):
        if not self.has_next_target_heading:
            return 0.0
        return wrap_angle(self.next_target_heading - self.theta)

    def _distance(self):
        drive_x, drive_y = self._drive_target()
        return math.hypot(drive_x - self.x, drive_y - self.y)

    def _target_distance(self):
        return math.hypot(self.target_x - self.x, self.target_y - self.y)

    def fast_arc_action(self):
        distance = self._distance()
        if distance <= TARGET_RADIUS_IN:
            return np.zeros(2, dtype=np.float32)

        drive_x, drive_y = self._drive_target()
        target_angle = math.atan2(drive_y - self.y, drive_x - self.x)
        heading_error = wrap_angle(target_angle - self.theta)

        speed = clamp(distance / 24.0, FAST_ARC_MIN_SPEED, 1.0)
        speed *= max(0.20, math.cos(heading_error))
        turn = clamp(FAST_ARC_TURN_GAIN * heading_error, -1.0, 1.0)

        left = speed - turn
        right = speed + turn
        scale = max(1.0, abs(left), abs(right))
        return np.array([left / scale, right / scale], dtype=np.float32)

    def _robot_frame(self, world_x, world_y):
        dx = world_x - self.x
        dy = world_y - self.y

        cos_t = math.cos(self.theta)
        sin_t = math.sin(self.theta)

        forward = cos_t * dx + sin_t * dy
        left = -sin_t * dx + cos_t * dy
        distance = math.hypot(dx, dy)

        return forward, left, distance

    def _first_route_blocker(self):
        if not self.hard_obstacles_enabled:
            return None

        dx = self.target_x - self.x
        dy = self.target_y - self.y
        direct_distance = math.hypot(dx, dy)
        if direct_distance <= 1e-6:
            return None

        ux = dx / direct_distance
        uy = dy / direct_distance
        extra = ROBOT_RADIUS_IN + 1.0
        blocking = []
        for obj in HARD_OBJECTS:
            if not segment_intersects_inflated_rect(self.x, self.y, self.target_x, self.target_y, obj, extra):
                continue
            along = (obj["cx"] - self.x) * ux + (obj["cy"] - self.y) * uy
            if 0.0 < along < direct_distance:
                blocking.append((along, obj))

        if not blocking:
            return None

        _, blocker = min(blocking, key=lambda item: item[0])
        return blocker, ux, uy

    def _first_route_soft_object(self):
        if not self.pins_enabled:
            return None

        dx = self.target_x - self.x
        dy = self.target_y - self.y
        direct_distance = math.hypot(dx, dy)
        if direct_distance <= 1e-6:
            return None

        ux = dx / direct_distance
        uy = dy / direct_distance
        extra = ROBOT_RADIUS_IN + 0.5
        blocking = []
        for obj in SOFT_OBJECTS:
            if obj["name"] in self.hit_soft_object_names:
                continue
            if not segment_intersects_inflated_rect(self.x, self.y, self.target_x, self.target_y, obj, extra):
                continue
            along = (obj["cx"] - self.x) * ux + (obj["cy"] - self.y) * uy
            if 0.0 < along < direct_distance:
                blocking.append((along, obj))

        if not blocking:
            return None

        _, blocker = min(blocking, key=lambda item: item[0])
        return blocker

    def _route_side_points(self, blocker, ux, uy):
        clearance = max(blocker["width"], blocker["height"]) * 0.5 + ROBOT_RADIUS_IN + ROUTE_SUBGOAL_CLEARANCE_IN
        left_world_x = blocker["cx"] - uy * clearance
        left_world_y = blocker["cy"] + ux * clearance
        right_world_x = blocker["cx"] + uy * clearance
        right_world_y = blocker["cy"] - ux * clearance

        min_coord = -FIELD_HALF_IN + ROBOT_RADIUS_IN + 1.0
        max_coord = FIELD_HALF_IN - ROBOT_RADIUS_IN - 1.0
        left_world_x = clamp(left_world_x, min_coord, max_coord)
        left_world_y = clamp(left_world_y, min_coord, max_coord)
        right_world_x = clamp(right_world_x, min_coord, max_coord)
        right_world_y = clamp(right_world_y, min_coord, max_coord)
        return (left_world_x, left_world_y), (right_world_x, right_world_y)

    def _route_subgoal_point(self):
        blocker_info = self._first_route_blocker()
        if blocker_info is None:
            return None

        blocker, ux, uy = blocker_info
        candidates = self._route_side_points(blocker, ux, uy)
        extra = ROBOT_RADIUS_IN + 1.0

        scored = []
        for wx, wy in candidates:
            score = math.hypot(wx - self.x, wy - self.y) + math.hypot(self.target_x - wx, self.target_y - wy)
            if not has_field_object_clearance(wx, wy, TARGET_OBJECT_CLEARANCE_IN):
                score += 1000.0
            for obj in HARD_OBJECTS:
                if obj is blocker:
                    continue
                if segment_intersects_inflated_rect(self.x, self.y, wx, wy, obj, extra):
                    score += 200.0
                if segment_intersects_inflated_rect(wx, wy, self.target_x, self.target_y, obj, extra):
                    score += 50.0
            scored.append((score, wx, wy))

        _, wx, wy = min(scored, key=lambda item: item[0])
        return wx, wy

    def _soft_route_side_point(self):
        soft_route = self._first_route_soft_object()
        if soft_route is None:
            return None

        dx = self.target_x - self.x
        dy = self.target_y - self.y
        direct_distance = math.hypot(dx, dy)
        if direct_distance <= 1e-6:
            return None

        ux = dx / direct_distance
        uy = dy / direct_distance
        clearance = max(soft_route["width"], soft_route["height"]) * 0.5 + ROBOT_RADIUS_IN + SOFT_ROUTE_CLEARANCE_IN
        candidates = (
            (soft_route["cx"] - uy * clearance, soft_route["cy"] + ux * clearance),
            (soft_route["cx"] + uy * clearance, soft_route["cy"] - ux * clearance),
        )

        min_coord = -FIELD_HALF_IN + ROBOT_RADIUS_IN + 1.0
        max_coord = FIELD_HALF_IN - ROBOT_RADIUS_IN - 1.0
        scored = []
        for wx, wy in candidates:
            wx = clamp(wx, min_coord, max_coord)
            wy = clamp(wy, min_coord, max_coord)
            score = math.hypot(wx - self.x, wy - self.y) + math.hypot(self.target_x - wx, self.target_y - wy)
            if self.hard_obstacles_enabled:
                for obj in HARD_OBJECTS:
                    if segment_intersects_inflated_rect(self.x, self.y, wx, wy, obj, ROBOT_RADIUS_IN + 1.0):
                        score += 250.0
            for obj in SOFT_OBJECTS:
                if obj is soft_route or obj["name"] in self.hit_soft_object_names:
                    continue
                if object_clearance(wx, wy, obj) < SOFT_ROUTE_CLEARANCE_IN:
                    score += 25.0
            scored.append((score, wx, wy))

        _, wx, wy = min(scored, key=lambda item: item[0])
        return wx, wy

    def _soft_route_detour_extra(self):
        soft_point = self._soft_route_side_point()
        if soft_point is None:
            return None

        direct_distance = math.hypot(self.target_x - self.x, self.target_y - self.y)
        routed_distance = math.hypot(soft_point[0] - self.x, soft_point[1] - self.y)
        routed_distance += math.hypot(self.target_x - soft_point[0], self.target_y - soft_point[1])
        return max(0.0, routed_distance - direct_distance)

    def _soft_route_budget_scale(self, detour_extra):
        if detour_extra is None:
            return 0.0
        if SOFT_ROUTE_DETOUR_BUDGET_IN <= 1e-6:
            return 0.0
        return clamp((SOFT_ROUTE_DETOUR_BUDGET_IN - detour_extra) / SOFT_ROUTE_DETOUR_BUDGET_IN, 0.0, 1.0)

    def _route_subgoal_distance(self):
        point = self._route_subgoal_point()
        if point is None:
            return None
        return math.hypot(point[0] - self.x, point[1] - self.y)

    def _drive_target(self):
        target_x = self.target_x
        target_y = self.target_y
        point = self._route_subgoal_point()
        if point is not None:
            hint = self._route_hint_features()
            risk = self._blocked_route_center_risk(hint)
            blend = clamp(
                BLOCKED_ROUTE_TARGET_BLEND_BASE + BLOCKED_ROUTE_TARGET_BLEND_RISK * risk,
                0.45,
                0.95,
            )
            target_x = self.target_x * (1.0 - blend) + point[0] * blend
            target_y = self.target_y * (1.0 - blend) + point[1] * blend

        soft_point = self._soft_route_side_point()
        if soft_point is not None:
            hint = self._route_hint_features()
            soft_forward = hint[9]
            soft_left = abs(hint[10])
            forward_risk = clamp((SOFT_ROUTE_FORWARD_RADIUS_IN - soft_forward) / SOFT_ROUTE_FORWARD_RADIUS_IN, 0.0, 1.0)
            lateral_risk = clamp((SOFT_ROUTE_LATERAL_RADIUS_IN - soft_left) / SOFT_ROUTE_LATERAL_RADIUS_IN, 0.0, 1.0)
            blend = clamp(SOFT_ROUTE_TARGET_BLEND + SOFT_ROUTE_TARGET_BLEND_RISK * forward_risk * lateral_risk, 0.2, 0.6)
            target_x = target_x * (1.0 - blend) + soft_point[0] * blend
            target_y = target_y * (1.0 - blend) + soft_point[1] * blend

        return target_x, target_y

    def _route_hint_features(self):
        soft_route = self._first_route_soft_object()
        if soft_route is None:
            soft_features = [0.0] * 6
        else:
            soft_forward, soft_left, soft_distance = self._robot_frame(soft_route["cx"], soft_route["cy"])
            soft_features = [
                1.0,
                soft_forward,
                soft_left,
                soft_distance,
                soft_route["width"],
                soft_route["height"],
            ]

        if not self.hard_obstacles_enabled:
            return [0.0] * 8 + soft_features

        blocker_info = self._first_route_blocker()
        if blocker_info is None:
            return [0.0] * 8 + soft_features

        blocker, ux, uy = blocker_info
        blocker_forward, blocker_left, blocker_distance = self._robot_frame(blocker["cx"], blocker["cy"])
        (left_world_x, left_world_y), (right_world_x, right_world_y) = self._route_side_points(blocker, ux, uy)

        left_forward, left_left, _ = self._robot_frame(left_world_x, left_world_y)
        right_forward, right_left, _ = self._robot_frame(right_world_x, right_world_y)

        return [
            1.0,
            blocker_forward,
            blocker_left,
            blocker_distance,
            left_forward,
            left_left,
            right_forward,
            right_left,
        ] + soft_features

    def _is_motion_clear(self, x, y, theta=None):
        if theta is None:
            theta = self.theta
        if x < -FIELD_HALF_IN + ROBOT_RADIUS_IN or x > FIELD_HALF_IN - ROBOT_RADIUS_IN:
            return False
        if y < -FIELD_HALF_IN + ROBOT_RADIUS_IN or y > FIELD_HALF_IN - ROBOT_RADIUS_IN:
            return False
        if self.hard_collision_active and HARD_COLLISIONS_ENABLED and collides_with_hard_blocker(x, y, theta):
            return False
        return True

    def _apply_motion_with_slide(self, previous_x, previous_y, desired_x, desired_y, theta=None):
        if theta is None:
            theta = self.theta
        full_x = clamp(desired_x, -FIELD_HALF_IN + ROBOT_RADIUS_IN, FIELD_HALF_IN - ROBOT_RADIUS_IN)
        full_y = clamp(desired_y, -FIELD_HALF_IN + ROBOT_RADIUS_IN, FIELD_HALF_IN - ROBOT_RADIUS_IN)
        attempted_distance = math.hypot(desired_x - previous_x, desired_y - previous_y)
        hit_wall = full_x != desired_x or full_y != desired_y

        if self._is_motion_clear(full_x, full_y, theta):
            moved_distance = math.hypot(full_x - previous_x, full_y - previous_y)
            if attempted_distance <= 1e-6:
                severity = 0.0
            else:
                severity = clamp((attempted_distance - moved_distance) / attempted_distance, 0.0, 1.0)
            return full_x, full_y, hit_wall, False, severity, None

        hard_blocker = None
        if self.hard_collision_active and HARD_COLLISIONS_ENABLED:
            hard_blocker = colliding_hard_blocker(full_x, full_y, theta)
        hit_hard = hard_blocker is not None
        if hit_hard:
            previous_clearance = robot_object_clearance(previous_x, previous_y, theta, hard_blocker)
            full_clearance = robot_object_clearance(full_x, full_y, theta, hard_blocker)
            moving_out_of_contact = full_clearance > previous_clearance + 1e-4
            inside_field = (
                -FIELD_HALF_IN + ROBOT_RADIUS_IN <= full_x <= FIELD_HALF_IN - ROBOT_RADIUS_IN
                and -FIELD_HALF_IN + ROBOT_RADIUS_IN <= full_y <= FIELD_HALF_IN - ROBOT_RADIUS_IN
            )
            if moving_out_of_contact and inside_field:
                moved_distance = math.hypot(full_x - previous_x, full_y - previous_y)
                severity = 0.0 if attempted_distance <= 1e-6 else clamp(
                    (attempted_distance - moved_distance) / attempted_distance,
                    0.0,
                    1.0,
                )
                return full_x, full_y, hit_wall, True, severity, hard_blocker["name"]
        candidates = []
        for candidate_x, candidate_y in ((full_x, previous_y), (previous_x, full_y)):
            if self._is_motion_clear(candidate_x, candidate_y, theta):
                candidates.append((math.hypot(candidate_x - previous_x, candidate_y - previous_y), candidate_x, candidate_y))

        if candidates:
            moved_distance, accepted_x, accepted_y = max(candidates, key=lambda item: item[0])
            if hit_hard:
                slide_ratio = moved_distance / max(1e-6, attempted_distance)
                if slide_ratio < HARD_GLANCE_SLIDE_MIN_RATIO:
                    moved_distance = 0.0
                    accepted_x = previous_x
                    accepted_y = previous_y
                else:
                    accepted_x = previous_x + (accepted_x - previous_x) * HARD_GLANCE_SLIDE_FRACTION
                    accepted_y = previous_y + (accepted_y - previous_y) * HARD_GLANCE_SLIDE_FRACTION
                    moved_distance = math.hypot(accepted_x - previous_x, accepted_y - previous_y)
        else:
            moved_distance = 0.0
            accepted_x = previous_x
            accepted_y = previous_y

        if attempted_distance <= 1e-6:
            severity = 0.0
        else:
            severity = clamp((attempted_distance - moved_distance) / attempted_distance, 0.0, 1.0)
        hard_blocker_name = hard_blocker["name"] if hard_blocker is not None else None
        return accepted_x, accepted_y, hit_wall, hit_hard, severity, hard_blocker_name

    def _soft_obstacle_penalty(self):
        if not self.pins_enabled:
            return 0.0, 0, 0, 0.0

        contact_penalty = 0.0
        new_contacts = 0
        current_contacts = 0
        proximity_penalty = 0.0

        for obj in SOFT_OBJECTS:
            if obj["name"] in self.hit_soft_object_names:
                continue

            clearance = object_clearance(self.x, self.y, obj)
            if clearance <= 0.0:
                current_contacts += 1
                new_contacts += 1
                contact_penalty += SOFT_CONTACT_PENALTY
                self.hit_soft_object_names.add(obj["name"])
                continue

            if clearance < SOFT_PROXIMITY_RADIUS_IN:
                proximity = (SOFT_PROXIMITY_RADIUS_IN - clearance) / SOFT_PROXIMITY_RADIUS_IN
                proximity_penalty += SOFT_PROXIMITY_WEIGHT * proximity

        proximity_penalty = min(SOFT_PROXIMITY_CAP, proximity_penalty)
        total_penalty = contact_penalty + proximity_penalty
        return total_penalty, new_contacts, current_contacts, proximity_penalty

    def _hard_proximity_penalty(self):
        obstacle_penalty = 0.0
        if self.hard_obstacles_enabled:
            for obj in HARD_OBJECTS:
                clearance = object_clearance(self.x, self.y, obj)
                if 0.0 < clearance < HARD_PROXIMITY_RADIUS_IN:
                    proximity = (HARD_PROXIMITY_RADIUS_IN - clearance) / HARD_PROXIMITY_RADIUS_IN
                    obstacle_penalty += HARD_PROXIMITY_WEIGHT * proximity * proximity

        obstacle_penalty = min(HARD_PROXIMITY_CAP, obstacle_penalty)

        wall_clearance = min(
            self.x - (-FIELD_HALF_IN + ROBOT_RADIUS_IN),
            FIELD_HALF_IN - ROBOT_RADIUS_IN - self.x,
            self.y - (-FIELD_HALF_IN + ROBOT_RADIUS_IN),
            FIELD_HALF_IN - ROBOT_RADIUS_IN - self.y,
        )
        wall_penalty = 0.0
        if 0.0 < wall_clearance < WALL_PROXIMITY_RADIUS_IN:
            proximity = (WALL_PROXIMITY_RADIUS_IN - wall_clearance) / WALL_PROXIMITY_RADIUS_IN
            wall_penalty = WALL_PROXIMITY_WEIGHT * proximity * proximity

        wall_penalty = min(WALL_PROXIMITY_CAP, wall_penalty)
        return obstacle_penalty + wall_penalty

    def _hard_and_wall_clearance(self):
        if self.hard_obstacles_enabled and HARD_OBJECTS:
            hard_clearance = min(object_clearance(self.x, self.y, obj) for obj in HARD_OBJECTS)
        else:
            hard_clearance = FIELD_SIZE_IN

        wall_clearance = min(
            self.x - (-FIELD_HALF_IN + ROBOT_RADIUS_IN),
            FIELD_HALF_IN - ROBOT_RADIUS_IN - self.x,
            self.y - (-FIELD_HALF_IN + ROBOT_RADIUS_IN),
            FIELD_HALF_IN - ROBOT_RADIUS_IN - self.y,
        )
        return hard_clearance, wall_clearance

    def _soft_clearance(self):
        if self.pins_enabled and SOFT_OBJECTS:
            return min(object_clearance(self.x, self.y, obj) for obj in SOFT_OBJECTS)
        return FIELD_SIZE_IN

    def _blocked_route_drive_penalty(self, route_hint):
        if not route_hint or route_hint[0] <= 0.0 or self.linear_velocity <= TURN_WHILE_MOVING_DEADBAND_IN_S:
            return 0.0

        blocker_forward = route_hint[1]
        blocker_left = route_hint[2]
        if blocker_forward <= 0.0 or blocker_forward > BLOCKED_ROUTE_FORWARD_RADIUS_IN:
            return 0.0

        lateral_abs = abs(blocker_left)
        if lateral_abs >= BLOCKED_ROUTE_LATERAL_RADIUS_IN:
            return 0.0

        speed_fraction = min(1.0, self.linear_velocity / MAX_WHEEL_SPEED_IN_S)
        forward_risk = (BLOCKED_ROUTE_FORWARD_RADIUS_IN - blocker_forward) / BLOCKED_ROUTE_FORWARD_RADIUS_IN
        lateral_risk = (BLOCKED_ROUTE_LATERAL_RADIUS_IN - lateral_abs) / BLOCKED_ROUTE_LATERAL_RADIUS_IN
        return BLOCKED_ROUTE_DRIVE_WEIGHT * speed_fraction * forward_risk * lateral_risk

    def _soft_route_drive_penalty(self, route_hint):
        if not route_hint or len(route_hint) < ROUTE_HINT_OBS_SIZE or route_hint[8] <= 0.0:
            return 0.0
        if self.linear_velocity <= TURN_WHILE_MOVING_DEADBAND_IN_S:
            return 0.0

        soft_forward = route_hint[9]
        soft_left = route_hint[10]
        if soft_forward <= 0.0 or soft_forward > SOFT_ROUTE_FORWARD_RADIUS_IN:
            return 0.0

        lateral_abs = abs(soft_left)
        if lateral_abs >= SOFT_ROUTE_LATERAL_RADIUS_IN:
            return 0.0

        speed_fraction = min(1.0, self.linear_velocity / MAX_WHEEL_SPEED_IN_S)
        forward_risk = (SOFT_ROUTE_FORWARD_RADIUS_IN - soft_forward) / SOFT_ROUTE_FORWARD_RADIUS_IN
        lateral_risk = (SOFT_ROUTE_LATERAL_RADIUS_IN - lateral_abs) / SOFT_ROUTE_LATERAL_RADIUS_IN
        return SOFT_ROUTE_DRIVE_WEIGHT * speed_fraction * forward_risk * lateral_risk

    def _soft_route_lateral_escape(self, route_hint):
        if not route_hint or len(route_hint) < ROUTE_HINT_OBS_SIZE or route_hint[8] <= 0.0:
            return None

        soft_forward = route_hint[9]
        if soft_forward <= 0.0 or soft_forward > SOFT_ROUTE_FORWARD_RADIUS_IN:
            return None

        desired_lateral = SOFT_ROUTE_LATERAL_RADIUS_IN
        return min(desired_lateral, abs(route_hint[10]))

    def _route_detour_distance(self, route_hint):
        if not route_hint or route_hint[0] <= 0.0:
            return None
        left_distance = math.hypot(route_hint[4], route_hint[5])
        right_distance = math.hypot(route_hint[6], route_hint[7])
        return min(left_distance, right_distance)

    def _blocked_route_lateral_escape(self, route_hint):
        if not route_hint or route_hint[0] <= 0.0:
            return None

        blocker_forward = route_hint[1]
        if blocker_forward <= 0.0 or blocker_forward > BLOCKED_ROUTE_FORWARD_RADIUS_IN:
            return None

        desired_lateral = BLOCKED_ROUTE_LATERAL_RADIUS_IN + 2.0
        return min(desired_lateral, abs(route_hint[2]))

    def _blocked_route_center_risk(self, route_hint):
        if not route_hint or route_hint[0] <= 0.0:
            return 0.0

        blocker_forward = route_hint[1]
        if blocker_forward <= 0.0 or blocker_forward > BLOCKED_ROUTE_FORWARD_RADIUS_IN:
            return 0.0

        lateral_abs = abs(route_hint[2])
        if lateral_abs >= BLOCKED_ROUTE_LATERAL_RADIUS_IN:
            return 0.0

        forward_risk = (BLOCKED_ROUTE_FORWARD_RADIUS_IN - blocker_forward) / BLOCKED_ROUTE_FORWARD_RADIUS_IN
        lateral_risk = (BLOCKED_ROUTE_LATERAL_RADIUS_IN - lateral_abs) / BLOCKED_ROUTE_LATERAL_RADIUS_IN
        return clamp(0.25 + 0.75 * forward_risk * lateral_risk, 0.0, 1.0)

    def _get_obs(self):
        drive_x, drive_y = self._drive_target()
        target_forward, target_left, distance = self._robot_frame(drive_x, drive_y)
        target_angle = math.atan2(drive_y - self.y, drive_x - self.x)
        heading_error = wrap_angle(target_angle - self.theta)
        if self.has_next_target:
            next_forward, next_left, next_distance = self._robot_frame(
                self.next_target_x,
                self.next_target_y,
            )
            has_next_target = 1.0
        else:
            next_forward = 0.0
            next_left = 0.0
            next_distance = 0.0
            has_next_target = 0.0

        obs = [
            target_forward,
            target_left,
            distance,
            heading_error,
            next_forward,
            next_left,
            next_distance,
            has_next_target,
            self.prev_action[0],
            self.prev_action[1],
            self.linear_velocity,
            self.angular_velocity,
        ]
        hard_clearance, wall_clearance = self._hard_and_wall_clearance()
        soft_clearance = self._soft_clearance()
        nearest_clearance = min(hard_clearance, wall_clearance, soft_clearance)
        obs.extend(
            [
                hard_clearance,
                wall_clearance,
                soft_clearance,
                nearest_clearance,
                float(self.hard_impact_steps),
                float(self.no_progress_steps),
                self._target_heading_error(),
                float(self.has_target_heading),
                self._next_target_heading_error(),
                float(self.has_next_target_heading),
            ]
        )
        obs.extend(self._route_hint_features())

        for obj in FIELD_OBJECTS:
            forward, left, dist = self._robot_frame(obj["cx"], obj["cy"])
            hard_flag = 1.0 if obj["kind"] == "hard" else 0.0
            obs.extend([forward, left, dist, obj["width"], obj["height"], hard_flag])

        return np.array(obs, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.steps = 0
        self.segment_steps = 0
        self.no_progress_steps = 0
        self.hard_impact_steps = 0
        self.hard_contact_duration_steps = 0
        self.prev_action[:] = 0.0
        self.prev_linear_command = 0.0
        self.linear_velocity = 0.0
        self.angular_velocity = 0.0
        self.stuck_recovery_episode = False
        self.hit_soft_object_names.clear()
        self.hard_collision_active = bool(
            self.hard_obstacles_enabled
            and self.np_random.random() < self.hard_collision_probability
        )

        use_recovery_start = (
            self.recovery_start_probability > 0.0
            and self.np_random.random() < self.recovery_start_probability
            and self._sample_recovery_pose()
        )
        use_balanced_hard_route = (
            not use_recovery_start
            and self.balanced_hard_route_probability > 0.0
            and self.np_random.random() < self.balanced_hard_route_probability
            and self._sample_balanced_hard_route(MIN_START_TARGET_DISTANCE_IN)
        )
        use_balanced_hard_focus_pose = (
            not use_recovery_start
            and not use_balanced_hard_route
            and self.balanced_hard_focus_probability > 0.0
            and self.np_random.random() < self.balanced_hard_focus_probability
            and self._sample_balanced_hard_focus_pose()
        )
        if not use_recovery_start and not use_balanced_hard_route and not use_balanced_hard_focus_pose:
            self._sample_pose()
        if not use_balanced_hard_route:
            self._sample_target()
        if use_recovery_start:
            self.target_x, self.target_y = self._sample_recovery_target()
        self.target_heading, self.has_target_heading = self._sample_target_heading()
        self.connected_mode = bool(
            self.np_random.random() < self.connected_probability
        )
        if self.connected_mode:
            self.segments_remaining = int(
                self.np_random.integers(
                    self.connected_min_segments,
                    self.connected_max_segments + 1,
                )
            )
            self._sample_next_target()
        else:
            self.segments_remaining = 1
            self.next_target_x = self.target_x
            self.next_target_y = self.target_y
            self.next_target_heading = self.target_heading
            self.has_next_target_heading = False
            self.has_next_target = False

        self.prev_distance = self._distance()
        self.initial_distance = self.prev_distance
        self.prev_target_heading_abs_error = abs(self._target_heading_error()) if self.has_target_heading else 0.0

        return self._get_obs(), {}

    def step(self, action):
        self.steps += 1
        self.segment_steps += 1

        action = np.asarray(action, dtype=np.float32).reshape(-1)[:2]
        action = np.nan_to_num(action, nan=0.0, posinf=1.0, neginf=-1.0)
        action = np.clip(action, -1.0, 1.0)

        left_command = float(action[0])
        right_command = float(action[1])

        left_speed = left_command * MAX_WHEEL_SPEED_IN_S
        right_speed = right_command * MAX_WHEEL_SPEED_IN_S

        intended_linear_velocity = 0.5 * (left_speed + right_speed)
        is_reversing_intent = intended_linear_velocity < -REVERSE_INTENT_DEADBAND_IN_S
        drive_target_x_before, drive_target_y_before = self._drive_target()
        target_angle_before = math.atan2(drive_target_y_before - self.y, drive_target_x_before - self.x)
        heading_error_before = wrap_angle(target_angle_before - self.theta)
        route_hint_before = self._route_hint_features()
        blocked_route_active_before = bool(route_hint_before and route_hint_before[0] > 0.0)
        detour_distance_before = self._route_detour_distance(route_hint_before)
        lateral_escape_before = self._blocked_route_lateral_escape(route_hint_before)
        soft_lateral_escape_before = self._soft_route_lateral_escape(route_hint_before)
        soft_route_detour_extra_before = self._soft_route_detour_extra()
        blocked_route_center_risk_before = self._blocked_route_center_risk(route_hint_before)
        route_subgoal_distance_before = self._route_subgoal_distance()
        hard_clearance_before, wall_clearance_before = self._hard_and_wall_clearance()
        soft_clearance_before = self._soft_clearance()
        recovery_steps_before = self.hard_impact_steps
        self.linear_velocity = 0.5 * (left_speed + right_speed)
        self.angular_velocity = (right_speed - left_speed) / WHEEL_BASE_IN
        self.angular_velocity = clamp(
            self.angular_velocity,
            -MAX_ANGULAR_SPEED_RAD_S,
            MAX_ANGULAR_SPEED_RAD_S,
        )
        turn_fraction = min(1.0, abs(self.angular_velocity) / MAX_ANGULAR_SPEED_RAD_S)
        if turn_fraction > TURN_TRACTION_DEADBAND:
            excess_turn = (turn_fraction - TURN_TRACTION_DEADBAND) / (1.0 - TURN_TRACTION_DEADBAND)
            linear_scale = 1.0 - TURN_TRACTION_LINEAR_REDUCTION * excess_turn
            self.linear_velocity *= max(0.0, linear_scale)

        previous_x = self.x
        previous_y = self.y

        self.theta = wrap_angle(self.theta + self.angular_velocity * DT)
        desired_x = self.x + math.cos(self.theta) * self.linear_velocity * DT
        desired_y = self.y + math.sin(self.theta) * self.linear_velocity * DT

        self.x, self.y, hit_wall, hit_hard_blocker, collision_severity, hard_blocker_name = self._apply_motion_with_slide(
            previous_x,
            previous_y,
            desired_x,
            desired_y,
            self.theta,
        )
        if collision_severity >= 0.999:
            self.linear_velocity = 0.0
        if hit_wall or hit_hard_blocker:
            self.angular_velocity *= 0.35

        current_distance = self._distance()
        step_distance = math.hypot(self.x - previous_x, self.y - previous_y)
        progress = self.prev_distance - current_distance
        self.prev_distance = current_distance

        if progress < LOW_PROGRESS_THRESHOLD_IN and current_distance > TARGET_RADIUS_IN:
            self.no_progress_steps += 1
        else:
            self.no_progress_steps = 0

        reward = 0.0
        drive_target_x, drive_target_y = self._drive_target()
        target_angle = math.atan2(drive_target_y - self.y, drive_target_x - self.x)
        heading_error = wrap_angle(target_angle - self.theta)
        front_target_alignment = max(0.0, math.cos(heading_error))
        reverse_target_alignment = max(0.0, -math.cos(heading_error))
        bidirectional_target_alignment = max(front_target_alignment, reverse_target_alignment)
        hard_clearance, wall_clearance = self._hard_and_wall_clearance()
        soft_clearance = self._soft_clearance()
        reverse_clearance = min(hard_clearance, wall_clearance)
        reverse_safety_scale = clamp(reverse_clearance / REVERSE_SAFETY_CLEARANCE_IN, 0.0, 1.0)
        if is_reversing_intent:
            drive_target_alignment = reverse_target_alignment
            reward_alignment = REVERSE_ALIGNMENT_CREDIT * reverse_target_alignment
        else:
            drive_target_alignment = front_target_alignment
            reward_alignment = front_target_alignment
        heading_use_alignment = bidirectional_target_alignment
        facing_alignment = bidirectional_target_alignment
        target_heading_error = self._target_heading_error()
        target_heading_abs_error = abs(target_heading_error)
        segment_had_target_heading = self.has_target_heading
        segment_target_heading = self.target_heading
        target_heading_alignment = max(0.0, math.cos(target_heading_error)) if segment_had_target_heading else 1.0
        target_heading_satisfied = (
            not segment_had_target_heading
            or target_heading_abs_error <= TARGET_HEADING_TOLERANCE_RAD
        )

        clipped_progress = clamp(progress, -PROGRESS_CLIP_IN, PROGRESS_CLIP_IN)
        contact_progress_penalty = 0.0
        reward_progress = clipped_progress
        if hit_wall or hit_hard_blocker:
            if clipped_progress > 0.0:
                contact_progress_penalty = HARD_CONTACT_PROGRESS_PENALTY_WEIGHT * clipped_progress * (
                    0.25 + collision_severity
                )
                reward_progress = 0.0
        if reward_progress > 0.0:
            route_progress_scale = 1.0 - BLOCKED_ROUTE_PROGRESS_RISK_SCALE * blocked_route_center_risk_before
            reward += PROGRESS_WEIGHT * reward_progress * (0.05 + 0.95 * reward_alignment) * route_progress_scale
        else:
            reward += PROGRESS_WEIGHT * reward_progress
        reverse_progress_reward = 0.0
        reverse_alignment_bonus = 0.0
        reverse_refusal_penalty = 0.0
        rear_advantage = max(0.0, reverse_target_alignment - front_target_alignment)
        reverse_moving_fraction = min(1.0, abs(intended_linear_velocity) / MAX_WHEEL_SPEED_IN_S)
        if is_reversing_intent and clipped_progress > 0.0:
            reverse_progress_reward = REVERSE_PROGRESS_WEIGHT * clipped_progress * (0.25 + 0.75 * reverse_target_alignment)
            reverse_alignment_bonus = REVERSE_ALIGNMENT_BONUS_WEIGHT * rear_advantage * reverse_moving_fraction
            reward += reverse_progress_reward
            reward += reverse_alignment_bonus
        elif (
            not is_reversing_intent
            and rear_advantage > 0.20
            and current_distance > REVERSE_TARGET_MIN_DISTANCE_IN
            and abs(intended_linear_velocity) > REVERSE_INTENT_DEADBAND_IN_S
        ):
            reverse_refusal_penalty = REVERSE_REFUSAL_WEIGHT * rear_advantage * reverse_moving_fraction
            reward -= reverse_refusal_penalty
        reward -= contact_progress_penalty
        reward -= PATH_LENGTH_WEIGHT * step_distance
        # Proximity bonus: only when making positive progress AND within threshold
        if progress > 0.0 and current_distance <= PROXIMITY_THRESHOLD_IN:
            reward += DISTANCE_WEIGHT * math.exp(-current_distance / DISTANCE_SCALE_IN)
        # Penalize moving away from target
        if progress < 0.0:
            reward += NEG_PROGRESS_PENALTY * progress
        reward -= TIME_PENALTY

        action_change = float(np.mean(np.abs(action - self.prev_action)))
        reward -= SMOOTHNESS_WEIGHT * action_change
        linear_command = 0.5 * (left_command + right_command)
        sign_flip = (
            abs(linear_command) > 0.12
            and abs(self.prev_linear_command) > 0.12
            and linear_command * self.prev_linear_command < 0.0
        )
        wheel_reversal = 0.5 * (
            int(abs(left_command) > 0.12 and abs(self.prev_action[0]) > 0.12 and left_command * self.prev_action[0] < 0.0)
            + int(abs(right_command) > 0.12 and abs(self.prev_action[1]) > 0.12 and right_command * self.prev_action[1] < 0.0)
        )
        low_progress_scale = 1.0 + JITTER_LOW_PROGRESS_SCALE * float(progress <= LOW_PROGRESS_THRESHOLD_IN)
        jitter_penalty = low_progress_scale * (
            JITTER_SIGN_FLIP_WEIGHT * float(sign_flip)
            + JITTER_ACTION_REVERSAL_WEIGHT * wheel_reversal
        )
        reward -= jitter_penalty
        if current_distance > HEADING_USE_DISTANCE_MIN_IN:
            speed_fraction = min(1.0, abs(self.linear_velocity) / MAX_WHEEL_SPEED_IN_S)
            heading_use_weight = HEADING_USE_WEIGHT
            if blocked_route_active_before:
                heading_use_weight *= BLOCKED_ROUTE_TARGET_ALIGNMENT_SCALE
            reward -= heading_use_weight * (1.0 - heading_use_alignment) * speed_fraction

        moving_speed = max(0.0, abs(self.linear_velocity) - TURN_WHILE_MOVING_DEADBAND_IN_S)
        moving_fraction = min(1.0, moving_speed / MAX_WHEEL_SPEED_IN_S)
        raw_turning_fraction = min(1.0, abs(self.angular_velocity) / MAX_ANGULAR_SPEED_RAD_S)
        turn_command_fraction = min(1.0, abs(right_command - left_command) / 2.0)
        signed_turn_command = clamp((right_command - left_command) / 2.0, -1.0, 1.0)
        turn_bias = abs(right_command - left_command)
        spin_in_place = max(0.0, raw_turning_fraction - 0.25) * max(
            0.0,
            1.0 - min(1.0, abs(self.linear_velocity) / TURN_WHILE_MOVING_DEADBAND_IN_S),
        )
        heading_error_reduction = abs(heading_error_before) - abs(heading_error)
        heading_correction_reward = 0.0
        wrong_turn = 0.0
        if current_distance > FACING_ALIGNMENT_DISTANCE_MIN_IN and abs(heading_error_before) > 0.08:
            max_step_turn = max(1e-6, MAX_ANGULAR_SPEED_RAD_S * DT)
            heading_correction_reward = clamp(heading_error_reduction / max_step_turn, 0.0, 1.0)
            if heading_error_reduction < -0.005:
                wrong_turn = raw_turning_fraction
        directional_wrong_turn = 0.0
        if (
            current_distance > FACING_ALIGNMENT_DISTANCE_MIN_IN
            and abs(heading_error_before) > DIRECTIONAL_TURN_HEADING_DEADBAND_RAD
            and abs(signed_turn_command) > DIRECTIONAL_TURN_COMMAND_DEADBAND
            and signed_turn_command * heading_error_before < 0.0
        ):
            directional_wrong_turn = turn_command_fraction
        aligned_turn = 0.0
        if current_distance > TARGET_RADIUS_IN:
            aligned_scale = clamp(
                (ALIGNED_TURN_HEADING_RAD - abs(heading_error)) / ALIGNED_TURN_HEADING_RAD,
                0.0,
                1.0,
            )
            aligned_turn = raw_turning_fraction * aligned_scale
        unproductive_turn = 0.0
        if current_distance > TARGET_RADIUS_IN and progress <= 0.0:
            unproductive_turn = raw_turning_fraction
        turning_fraction = max(0.0, raw_turning_fraction - TURN_WHILE_MOVING_TURN_DEADBAND) / (
            1.0 - TURN_WHILE_MOVING_TURN_DEADBAND
        )
        turn_penalty_scale = BLOCKED_ROUTE_TURN_PENALTY_SCALE if blocked_route_active_before else 1.0
        reward -= turn_penalty_scale * TURN_COMMAND_WEIGHT * turn_command_fraction
        reward -= turn_penalty_scale * SPIN_IN_PLACE_WEIGHT * spin_in_place
        reward -= turn_penalty_scale * UNPRODUCTIVE_TURN_WEIGHT * unproductive_turn
        reward -= turn_penalty_scale * TURN_BIAS_WEIGHT * turn_bias
        reward += HEADING_CORRECTION_WEIGHT * heading_correction_reward
        reward -= turn_penalty_scale * WRONG_TURN_WEIGHT * wrong_turn
        reward -= turn_penalty_scale * DIRECTIONAL_TURN_WEIGHT * directional_wrong_turn
        reward -= turn_penalty_scale * ALIGNED_TURN_WEIGHT * aligned_turn
        reward -= turn_penalty_scale * TURN_WHILE_MOVING_WEIGHT * moving_fraction * turning_fraction
        changing_heading_while_driving = (
            abs(self.linear_velocity) > TURN_WHILE_MOVING_DEADBAND_IN_S
            and abs(self.angular_velocity) > DRIVE_HEADING_CHANGE_ANGULAR_DEADBAND
        )
        if changing_heading_while_driving:
            reward -= turn_penalty_scale * DRIVE_HEADING_CHANGE_WEIGHT * moving_fraction
        if (
            not blocked_route_active_before
            and
            progress > 0.0
            and drive_target_alignment > 0.85
            and abs(self.linear_velocity) > STRAIGHT_DRIVE_LINEAR_MIN_IN_S
            and abs(self.angular_velocity) < STRAIGHT_DRIVE_ANGULAR_MAX_RAD_S
        ):
            reward += STRAIGHT_DRIVE_REWARD_WEIGHT * moving_fraction * reward_alignment
        fluid_motion_reward = 0.0
        if (
            progress > 0.0
            and not hit_wall
            and not hit_hard_blocker
            and moving_fraction > 0.0
        ):
            command_continuity = max(0.0, 1.0 - action_change)
            turn_continuity = max(0.0, 1.0 - 0.5 * turning_fraction)
            fluid_motion_reward = (
                FLUID_MOTION_REWARD_WEIGHT
                * moving_fraction
                * command_continuity
                * turn_continuity
                * reward_alignment
            )
            reward += fluid_motion_reward
        route_hint = self._route_hint_features()
        detour_distance_after = self._route_detour_distance(route_hint)
        blocked_route_detour_progress = 0.0
        blocked_route_lateral_escape_progress = 0.0
        soft_route_lateral_escape_progress = 0.0
        blocked_route_closing_penalty = 0.0
        blocked_route_risk_penalty = 0.0
        blocked_route_risk_reduction = 0.0
        route_subgoal_progress = 0.0
        if detour_distance_before is not None and detour_distance_after is not None:
            blocked_route_detour_progress = clamp(
                detour_distance_before - detour_distance_after,
                -BLOCKED_ROUTE_DETOUR_PROGRESS_CLIP_IN,
                BLOCKED_ROUTE_DETOUR_PROGRESS_CLIP_IN,
            )
            reward += BLOCKED_ROUTE_DETOUR_PROGRESS_WEIGHT * blocked_route_detour_progress
        lateral_escape_after = self._blocked_route_lateral_escape(route_hint)
        if lateral_escape_before is not None and lateral_escape_after is not None:
            blocked_route_lateral_escape_progress = clamp(
                lateral_escape_after - lateral_escape_before,
                -BLOCKED_ROUTE_LATERAL_ESCAPE_CLIP_IN,
                BLOCKED_ROUTE_LATERAL_ESCAPE_CLIP_IN,
            )
            reward += BLOCKED_ROUTE_LATERAL_ESCAPE_WEIGHT * blocked_route_lateral_escape_progress
        soft_lateral_escape_after = self._soft_route_lateral_escape(route_hint)
        soft_route_detour_extra_after = self._soft_route_detour_extra()
        soft_route_budget_scale = self._soft_route_budget_scale(soft_route_detour_extra_before)
        soft_route_detour_progress = 0.0
        soft_route_budget_escape_reward = 0.0
        soft_route_excess_detour_penalty = 0.0
        if soft_lateral_escape_before is not None and soft_lateral_escape_after is not None:
            soft_route_lateral_escape_progress = clamp(
                soft_lateral_escape_after - soft_lateral_escape_before,
                -SOFT_ROUTE_LATERAL_ESCAPE_CLIP_IN,
                SOFT_ROUTE_LATERAL_ESCAPE_CLIP_IN,
            )
            reward += SOFT_ROUTE_LATERAL_ESCAPE_WEIGHT * soft_route_lateral_escape_progress
            if soft_route_lateral_escape_progress > 0.0:
                soft_route_budget_escape_reward = (
                    SOFT_ROUTE_BUDGET_ESCAPE_WEIGHT
                    * soft_route_budget_scale
                    * soft_route_lateral_escape_progress
                )
                reward += soft_route_budget_escape_reward
        if soft_route_detour_extra_before is not None and soft_route_detour_extra_after is not None:
            soft_route_detour_progress = clamp(
                soft_route_detour_extra_before - soft_route_detour_extra_after,
                -SOFT_ROUTE_LATERAL_ESCAPE_CLIP_IN,
                SOFT_ROUTE_LATERAL_ESCAPE_CLIP_IN,
            )
            reward += SOFT_ROUTE_DETOUR_REDUCTION_WEIGHT * soft_route_budget_scale * soft_route_detour_progress
            soft_route_excess = max(0.0, soft_route_detour_extra_after - SOFT_ROUTE_DETOUR_BUDGET_IN)
            soft_route_excess_detour_penalty = min(
                SOFT_ROUTE_EXCESS_DETOUR_CAP,
                SOFT_ROUTE_EXCESS_DETOUR_WEIGHT * soft_route_excess,
            )
            reward -= soft_route_excess_detour_penalty
        blocked_route_center_risk_after = self._blocked_route_center_risk(route_hint)
        blocked_route_clear_reward = 0.0
        if route_hint_before and route_hint_before[0] > 0.0 and route_hint and route_hint[0] <= 0.0:
            blocked_route_clear_reward = BLOCKED_ROUTE_CLEAR_REWARD
            reward += blocked_route_clear_reward
        if route_hint_before and route_hint and route_hint_before[0] > 0.0 and route_hint[0] > 0.0:
            blocker_closing = max(0.0, route_hint_before[1] - route_hint[1])
            center_risk = max(blocked_route_center_risk_before, blocked_route_center_risk_after)
            blocked_route_closing_penalty = BLOCKED_ROUTE_CLOSING_WEIGHT * blocker_closing * center_risk
            reward -= blocked_route_closing_penalty
            blocked_route_risk_penalty = BLOCKED_ROUTE_RISK_PENALTY_WEIGHT * blocked_route_center_risk_after
            reward -= blocked_route_risk_penalty
        if route_hint_before and route_hint and route_hint_before[0] > 0.0:
            blocked_route_risk_reduction = clamp(
                blocked_route_center_risk_before - blocked_route_center_risk_after,
                -BLOCKED_ROUTE_RISK_REDUCTION_CLIP,
                BLOCKED_ROUTE_RISK_REDUCTION_CLIP,
            )
            reward += BLOCKED_ROUTE_RISK_REDUCTION_WEIGHT * blocked_route_risk_reduction
        route_subgoal_distance_after = self._route_subgoal_distance()
        if route_subgoal_distance_before is not None and route_subgoal_distance_after is not None:
            route_subgoal_progress = clamp(
                route_subgoal_distance_before - route_subgoal_distance_after,
                -ROUTE_SUBGOAL_PROGRESS_CLIP_IN,
                ROUTE_SUBGOAL_PROGRESS_CLIP_IN,
            )
            reward += ROUTE_SUBGOAL_PROGRESS_WEIGHT * route_subgoal_progress
        blocked_route_drive_penalty = self._blocked_route_drive_penalty(route_hint)
        reward -= blocked_route_drive_penalty
        soft_route_drive_penalty = self._soft_route_drive_penalty(route_hint)
        reward -= soft_route_drive_penalty
        hard_proximity_penalty = self._hard_proximity_penalty()
        reward -= hard_proximity_penalty
        nearest_clearance = min(hard_clearance, wall_clearance, soft_clearance)
        if nearest_clearance < STUCK_ESCAPE_CLEARANCE_IN and abs(self.linear_velocity) > STRAIGHT_DRIVE_LINEAR_MIN_IN_S:
            clearance_risk = (STUCK_ESCAPE_CLEARANCE_IN - nearest_clearance) / STUCK_ESCAPE_CLEARANCE_IN
            reward -= SLOW_NEAR_OBSTACLE_WEIGHT * clearance_risk * min(1.0, abs(self.linear_velocity) / MAX_WHEEL_SPEED_IN_S)
        reverse_near_obstacle_penalty = 0.0
        in_hard_recovery = recovery_steps_before > 0 or hit_hard_blocker
        if is_reversing_intent and not in_hard_recovery and abs(self.linear_velocity) > TURN_WHILE_MOVING_DEADBAND_IN_S:
            reverse_risk = max(0.0, (REVERSE_SAFETY_CLEARANCE_IN - reverse_clearance) / REVERSE_SAFETY_CLEARANCE_IN)
            reverse_near_obstacle_penalty = REVERSE_NEAR_OBSTACLE_WEIGHT * reverse_risk * moving_fraction
            reward -= reverse_near_obstacle_penalty
        hard_escape_progress = 0.0
        hard_push_penalty = 0.0
        stuck_escape_progress = 0.0
        stuck_push_penalty = 0.0
        stuck_before = min(hard_clearance_before, wall_clearance_before, soft_clearance_before) < STUCK_ESCAPE_CLEARANCE_IN
        stuck_now = min(hard_clearance, wall_clearance, soft_clearance) < STUCK_ESCAPE_CLEARANCE_IN
        if in_hard_recovery:
            hard_escape_progress = clamp(
                min(hard_clearance, wall_clearance) - min(hard_clearance_before, wall_clearance_before),
                -HARD_ESCAPE_PROGRESS_CLIP_IN,
                HARD_ESCAPE_PROGRESS_CLIP_IN,
            )
            reward += HARD_ESCAPE_PROGRESS_WEIGHT * hard_escape_progress
            if hit_hard_blocker and step_distance < 0.03 and abs(intended_linear_velocity) > STOPPED_LINEAR_THRESHOLD_IN_S:
                hard_push_penalty = HARD_CONTACT_PUSH_PENALTY * collision_severity * min(
                    1.0,
                    abs(intended_linear_velocity) / MAX_WHEEL_SPEED_IN_S,
                )
                reward -= hard_push_penalty
        if stuck_before or stuck_now or self.stuck_recovery_episode:
            stuck_escape_progress = clamp(
                min(hard_clearance, wall_clearance, soft_clearance) - min(hard_clearance_before, wall_clearance_before, soft_clearance_before),
                -HARD_ESCAPE_PROGRESS_CLIP_IN,
                HARD_ESCAPE_PROGRESS_CLIP_IN,
            )
            reward += STUCK_ESCAPE_PROGRESS_WEIGHT * stuck_escape_progress
            if is_reversing_intent and stuck_escape_progress > 0.0:
                reward += STUCK_REVERSE_ESCAPE_WEIGHT * stuck_escape_progress
            if (hit_wall or hit_hard_blocker or soft_clearance <= 0.0) and step_distance < 0.04:
                stuck_push_penalty = STUCK_PUSH_PENALTY * min(1.0, abs(intended_linear_velocity) / MAX_WHEEL_SPEED_IN_S)
                reward -= stuck_push_penalty
            if stuck_now and abs(self.linear_velocity) > STRAIGHT_DRIVE_LINEAR_MIN_IN_S:
                reward -= STUCK_SPEED_PENALTY * min(1.0, abs(self.linear_velocity) / MAX_WHEEL_SPEED_IN_S)
        if hit_wall:
            wall_penalty = impact_penalty(WALL_COLLISION_PENALTY, collision_severity)
            reward -= wall_penalty
            if is_reversing_intent:
                reward -= REVERSE_WALL_COLLISION_EXTRA_WEIGHT * wall_penalty
        hard_contact_duration_penalty = 0.0
        hard_contact_active = hit_wall or hit_hard_blocker
        if hard_contact_active:
            self.hard_contact_duration_steps += 1
            duration_scale = 1.0 + HARD_CONTACT_DURATION_SCALE * float(self.hard_contact_duration_steps - 1)
            hard_contact_duration_penalty = min(
                HARD_CONTACT_DURATION_CAP,
                HARD_CONTACT_DURATION_PENALTY * duration_scale * (0.35 + collision_severity),
            )
            reward -= hard_contact_duration_penalty
        else:
            self.hard_contact_duration_steps = 0
        if hit_hard_blocker:
            hard_penalty = impact_penalty(HARD_COLLISION_PENALTY, collision_severity)
            reward -= hard_penalty
            if is_reversing_intent:
                reward -= REVERSE_HARD_COLLISION_EXTRA_WEIGHT * hard_penalty
            if collision_severity >= HARD_IMPACT_SEVERITY_THRESHOLD:
                self.hard_impact_steps = min(HARD_RECOVERY_MEMORY_STEPS, self.hard_impact_steps + 1)
            else:
                self.hard_impact_steps = max(0, self.hard_impact_steps - 1)
        else:
            self.hard_impact_steps = max(0, self.hard_impact_steps - 1)

        # Efficiency bonus: progress per step (higher if more progress achieved quickly)
        if hasattr(self, "initial_distance") and self.initial_distance > 0.0:
            efficiency = max(0.0, self.initial_distance - current_distance) / max(1.0, float(self.segment_steps))
            reward += EFFICIENCY_WEIGHT * efficiency

        # Penalize angular velocity to discourage spinning in place
        # reward -= 0.5 * abs(self.angular_velocity)

        # Facing reward: prefer the active drive direction pointing at the target.
        if current_distance > FACING_ALIGNMENT_DISTANCE_MIN_IN:
            facing_weight = FACING_ALIGNMENT_WEIGHT
            if blocked_route_active_before:
                facing_weight *= BLOCKED_ROUTE_TARGET_ALIGNMENT_SCALE
            reward += facing_weight * facing_alignment

        # Angular-velocity penalty scaled by proximity to discourage circling when very close
        if current_distance <= PROXIMITY_THRESHOLD_IN:
            reward -= ANGULAR_PENALTY_NEAR * abs(self.angular_velocity)
        else:
            reward -= ANGULAR_PENALTY_FAR * abs(self.angular_velocity)

        # reward -= ACTION_CHANGE_WEIGHT * action_change
        # reward -= ANGULAR_VELOCITY_WEIGHT * abs(self.angular_velocity)

        true_target_distance = self._target_distance()
        target_heading_reward = 0.0
        target_heading_penalty = 0.0
        target_heading_progress_reward = 0.0
        if segment_had_target_heading:
            approach_scale = clamp(
                (TARGET_HEADING_APPROACH_RADIUS_IN - true_target_distance) / TARGET_HEADING_APPROACH_RADIUS_IN,
                0.0,
                1.0,
            )
            if approach_scale > 0.0:
                heading_error_progress = self.prev_target_heading_abs_error - target_heading_abs_error
                target_heading_progress_reward = TARGET_HEADING_PROGRESS_WEIGHT * approach_scale * clamp(
                    heading_error_progress,
                    -0.25,
                    0.25,
                )
                target_heading_reward = TARGET_HEADING_APPROACH_WEIGHT * approach_scale * target_heading_alignment
                target_heading_penalty = (
                    TARGET_HEADING_FINAL_WEIGHT
                    * approach_scale
                    * (target_heading_abs_error / math.pi)
                )
                reward += target_heading_progress_reward
                reward += target_heading_reward
                reward -= target_heading_penalty
                if true_target_distance <= TARGET_RADIUS_IN and not target_heading_satisfied:
                    reward -= TARGET_HEADING_WRONG_FINISH_PENALTY

        reached = true_target_distance <= TARGET_RADIUS_IN and target_heading_satisfied
        segment_reached = reached
        if reached:
            reward += GOAL_REWARD
            # Time efficiency bonus on reaching: faster episodes get larger bonus
            if hasattr(self, "initial_distance") and self.initial_distance > 0.0:
                time_bonus = TIME_EFFICIENCY_WEIGHT * (self.initial_distance / max(1.0, float(self.segment_steps)))
                reward += time_bonus

            if self.connected_mode and self.segments_remaining > 1:
                self._advance_connected_target()
                reached = False

        soft_penalty, new_soft_contacts, soft_contacts, soft_proximity_penalty = self._soft_obstacle_penalty()
        reward -= soft_penalty

        hard_impact_failure = self.hard_impact_steps >= HARD_IMPACT_TERMINATE_STEPS
        if hard_impact_failure:
            reward -= HARD_IMPACT_TERMINATION_PENALTY

        no_progress_limit = HARD_RECOVERY_NO_PROGRESS_TERMINATE_STEPS if self.hard_impact_steps > 0 else NO_PROGRESS_TERMINATE_STEPS
        terminated = bool(reached or self.no_progress_steps > no_progress_limit or hard_impact_failure)
        truncated = self.steps >= self.max_steps

        self.prev_action = action.copy()
        self.prev_linear_command = linear_command
        self.prev_target_heading_abs_error = target_heading_abs_error if self.has_target_heading else 0.0

        info = {
            "is_success": reached,
            "distance": current_distance,
            "true_target_distance": true_target_distance,
            "progress": progress,
            "left_command": left_command,
            "right_command": right_command,
            "intended_linear_velocity": intended_linear_velocity,
            "is_reversing_intent": is_reversing_intent,
            "linear_velocity": self.linear_velocity,
            "angular_velocity": self.angular_velocity,
            "turn_command_fraction": turn_command_fraction,
            "signed_turn_command": signed_turn_command,
            "turn_bias": turn_bias,
            "spin_in_place": spin_in_place,
            "heading_error_before": heading_error_before,
            "heading_error": heading_error,
            "heading_error_reduction": heading_error_reduction,
            "heading_correction_reward": heading_correction_reward,
            "wrong_turn": wrong_turn,
            "directional_wrong_turn": directional_wrong_turn,
            "aligned_turn": aligned_turn,
            "unproductive_turn": unproductive_turn,
            "turn_while_moving": moving_fraction * turning_fraction,
            "changing_heading_while_driving": changing_heading_while_driving,
            "fluid_motion_reward": fluid_motion_reward,
            "front_target_alignment": front_target_alignment,
            "reverse_target_alignment": reverse_target_alignment,
            "bidirectional_target_alignment": bidirectional_target_alignment,
            "drive_target_alignment": drive_target_alignment,
            "reward_alignment": reward_alignment,
            "heading_use_alignment": heading_use_alignment,
            "facing_alignment": facing_alignment,
            "has_target_heading": self.has_target_heading,
            "target_heading": self.target_heading,
            "segment_had_target_heading": segment_had_target_heading,
            "segment_target_heading": segment_target_heading,
            "target_heading_error": target_heading_error,
            "target_heading_abs_error": target_heading_abs_error,
            "target_heading_alignment": target_heading_alignment,
            "target_heading_satisfied": target_heading_satisfied,
            "segment_target_heading_satisfied": segment_had_target_heading and target_heading_satisfied,
            "target_heading_reward": target_heading_reward,
            "target_heading_penalty": target_heading_penalty,
            "target_heading_progress_reward": target_heading_progress_reward,
            "has_next_target_heading": self.has_next_target_heading,
            "next_target_heading": self.next_target_heading,
            "reverse_safety_scale": reverse_safety_scale,
            "reverse_clearance": reverse_clearance,
            "reverse_progress_reward": reverse_progress_reward,
            "reverse_alignment_bonus": reverse_alignment_bonus,
            "reverse_refusal_penalty": reverse_refusal_penalty,
            "reverse_rear_advantage": rear_advantage,
            "hard_obstacles_enabled": self.hard_obstacles_enabled,
            "hard_collision_probability": self.hard_collision_probability,
            "hard_collision_active": self.hard_collision_active,
            "soft_obstacles_enabled": self.pins_enabled,
            "hit_wall": hit_wall,
            "hit_hard_blocker": self.hard_obstacles_enabled and hit_hard_blocker,
            "hard_blocker_name": hard_blocker_name,
            "collision_severity": collision_severity,
            "contact_progress_penalty": contact_progress_penalty,
            "hard_contact_duration_steps": self.hard_contact_duration_steps,
            "hard_contact_duration_penalty": hard_contact_duration_penalty,
            "hard_impact_steps": self.hard_impact_steps,
            "hard_impact_failure": hard_impact_failure,
            "hard_proximity_penalty": hard_proximity_penalty,
            "blocked_route_detour_progress": blocked_route_detour_progress,
            "blocked_route_lateral_escape_progress": blocked_route_lateral_escape_progress,
            "soft_route_lateral_escape_progress": soft_route_lateral_escape_progress,
            "soft_route_detour_extra": soft_route_detour_extra_after if soft_route_detour_extra_after is not None else 0.0,
            "soft_route_detour_budget_in": SOFT_ROUTE_DETOUR_BUDGET_IN,
            "soft_route_detour_budget_scale": soft_route_budget_scale,
            "soft_route_detour_progress": soft_route_detour_progress,
            "soft_route_budget_escape_reward": soft_route_budget_escape_reward,
            "soft_route_excess_detour_penalty": soft_route_excess_detour_penalty,
            "blocked_route_closing_penalty": blocked_route_closing_penalty,
            "blocked_route_clear_reward": blocked_route_clear_reward,
            "blocked_route_risk_penalty": blocked_route_risk_penalty,
            "blocked_route_risk_reduction": blocked_route_risk_reduction,
            "route_subgoal_progress": route_subgoal_progress,
            "blocked_route_drive_penalty": blocked_route_drive_penalty,
            "soft_route_drive_penalty": soft_route_drive_penalty,
            "blocked_route_active": blocked_route_active_before,
            "reverse_near_obstacle_penalty": reverse_near_obstacle_penalty,
            "hard_escape_progress": hard_escape_progress,
            "hard_push_penalty": hard_push_penalty,
            "stuck_recovery_episode": self.stuck_recovery_episode,
            "stuck_escape_progress": stuck_escape_progress,
            "stuck_push_penalty": stuck_push_penalty,
            "jitter_penalty": jitter_penalty,
            "sign_flip": sign_flip,
            "wheel_reversal": wheel_reversal,
            "nearest_clearance": nearest_clearance,
            "soft_penalty": soft_penalty,
            "pin_penalty": soft_penalty,
            "new_soft_contacts": new_soft_contacts,
            "soft_contacts": soft_contacts,
            "soft_proximity_penalty": soft_proximity_penalty,
            "no_progress_steps": self.no_progress_steps,
            "connected_mode": self.connected_mode,
            "segments_remaining": self.segments_remaining,
            "has_next_target": self.has_next_target,
            "segment_reached": segment_reached,
        }

        return self._get_obs(), float(reward), terminated, truncated, info

    def _load_field_bg(self):
        if self.field_bg is not None:
            return self.field_bg

        path = Path("assets/field.png")
        if path.exists():
            image = pygame.image.load(str(path)).convert()
            image = pygame.transform.rotate(image, 90)
            self.field_bg = pygame.transform.smoothscale(image, (WINDOW_SIZE, WINDOW_SIZE))
            return self.field_bg

        return None

    def render(self):
        if self.render_mode != "human":
            return

        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
            pygame.display.set_caption("diffdriveRL")
            self.clock = pygame.time.Clock()

        bg = self._load_field_bg()

        if bg is not None:
            self.screen.blit(bg, (0, 0))
        else:
            self.screen.fill((245, 245, 245))

        if DRAW_OBSTACLES:
            for obj in FIELD_OBJECTS:
                if obj["kind"] == "hard" and not self.hard_obstacles_enabled:
                    continue
                if obj["kind"] == "soft" and not self.pins_enabled:
                    continue
                sx, sy = field_to_screen(obj["cx"], obj["cy"])
                rect = pygame.Rect(
                    sx - int(obj["width"] * PX_PER_IN / 2.0),
                    sy - int(obj["height"] * PX_PER_IN / 2.0),
                    int(obj["width"] * PX_PER_IN),
                    int(obj["height"] * PX_PER_IN),
                )
                if obj["kind"] == "hard":
                    pygame.draw.rect(self.screen, (35, 35, 35), rect, 2)
                else:
                    pygame.draw.rect(self.screen, (230, 170, 25), rect, 1)

        # Target.
        pygame.draw.circle(
            self.screen,
            (40, 120, 240),
            field_to_screen(self.target_x, self.target_y),
            8,
        )
        if self.has_target_heading:
            heading_end_x = self.target_x + math.cos(self.target_heading) * 10.0
            heading_end_y = self.target_y + math.sin(self.target_heading) * 10.0
            pygame.draw.line(
                self.screen,
                (40, 120, 240),
                field_to_screen(self.target_x, self.target_y),
                field_to_screen(heading_end_x, heading_end_y),
                3,
            )
        if self.has_next_target:
            pygame.draw.circle(
                self.screen,
                (30, 180, 90),
                field_to_screen(self.next_target_x, self.next_target_y),
                6,
                2,
            )
            if self.has_next_target_heading:
                next_heading_end_x = self.next_target_x + math.cos(self.next_target_heading) * 8.0
                next_heading_end_y = self.next_target_y + math.sin(self.next_target_heading) * 8.0
                pygame.draw.line(
                    self.screen,
                    (30, 180, 90),
                    field_to_screen(self.next_target_x, self.next_target_y),
                    field_to_screen(next_heading_end_x, next_heading_end_y),
                    2,
                )
        for waypoint_x, waypoint_y in self.extra_waypoints:
            pygame.draw.circle(
                self.screen,
                (30, 180, 90),
                field_to_screen(waypoint_x, waypoint_y),
                4,
                1,
            )

        center_x, center_y = field_to_screen(self.x, self.y)

        length_px = ROBOT_LENGTH_IN * PX_PER_IN
        width_px = ROBOT_WIDTH_IN * PX_PER_IN

        corners = [
            (+length_px / 2, +width_px / 2),
            (+length_px / 2, -width_px / 2),
            (-length_px / 2, -width_px / 2),
            (-length_px / 2, +width_px / 2),
        ]

        cos_t = math.cos(self.theta)
        sin_t = math.sin(self.theta)

        points = []
        for local_x, local_y in corners:
            screen_x = center_x + local_x * cos_t - local_y * sin_t
            screen_y = center_y - (local_x * sin_t + local_y * cos_t)
            points.append((int(screen_x), int(screen_y)))

        pygame.draw.polygon(self.screen, (220, 50, 70), points)
        pygame.draw.polygon(self.screen, (20, 20, 20), points, 2)

        heading_x = self.x + math.cos(self.theta) * 10.0
        heading_y = self.y + math.sin(self.theta) * 10.0

        pygame.draw.line(
            self.screen,
            (20, 20, 20),
            (center_x, center_y),
            field_to_screen(heading_x, heading_y),
            3,
        )

        pygame.display.flip()
        self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
