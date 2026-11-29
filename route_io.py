import json
import math


def normalize_heading_deg(value):
    if value is None:
        return None
    heading = float(value)
    while heading <= -180.0:
        heading += 360.0
    while heading > 180.0:
        heading -= 360.0
    return heading


def load_route_file(path):
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    raw_waypoints = data.get("waypoints")
    if not isinstance(raw_waypoints, list) or not raw_waypoints:
        raise ValueError("route file must contain a non-empty waypoints array")

    waypoints = []
    for index, raw in enumerate(raw_waypoints):
        if not isinstance(raw, dict):
            raise ValueError(f"waypoint {index} must be an object")
        if "x" not in raw or "y" not in raw:
            raise ValueError(f"waypoint {index} must include x and y")
        x = float(raw["x"])
        y = float(raw["y"])
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(f"waypoint {index} has non-finite coordinates")
        waypoints.append(
            {
                "name": str(raw.get("name", f"Waypoint {index + 1}")),
                "x": x,
                "y": y,
                "heading_deg": normalize_heading_deg(raw.get("headingDeg")),
            }
        )

    return {
        "schema": str(data.get("schema", "")),
        "field": str(data.get("field", "")),
        "rotated_field": bool(data.get("rotatedField", False)),
        "waypoints": waypoints,
        "actions": data.get("actions", []),
        "samples": data.get("purePursuitLikeSamples", []),
    }


def heading_deg_to_rad(heading_deg):
    return math.radians(float(heading_deg))


def apply_route_target(env, route, index):
    waypoint = route[index]
    env.target_x = float(waypoint["x"])
    env.target_y = float(waypoint["y"])
    if waypoint.get("heading_deg") is None:
        env.target_heading = 0.0
        env.has_target_heading = False
    else:
        env.target_heading = heading_deg_to_rad(waypoint["heading_deg"])
        env.has_target_heading = True

    next_index = index + 1
    if next_index < len(route):
        next_waypoint = route[next_index]
        env.next_target_x = float(next_waypoint["x"])
        env.next_target_y = float(next_waypoint["y"])
        if next_waypoint.get("heading_deg") is None:
            env.next_target_heading = 0.0
            env.has_next_target_heading = False
        else:
            env.next_target_heading = heading_deg_to_rad(next_waypoint["heading_deg"])
            env.has_next_target_heading = True
        env.has_next_target = True
    else:
        env.next_target_x = env.target_x
        env.next_target_y = env.target_y
        env.next_target_heading = env.target_heading
        env.has_next_target_heading = False
        env.has_next_target = False

    env.extra_waypoints = [(point["x"], point["y"]) for point in route[index + 2 :]]
    env.connected_mode = False
    env.segments_remaining = max(1, len(route) - index)
    env.prev_distance = env._distance()
    env.initial_distance = env.prev_distance
    env.segment_steps = 0
    env.no_progress_steps = 0

