import json
import math
import tempfile

from env import DiffDriveWaypointEnv
from route_io import apply_route_target, load_route_file


def test_load_route_file_and_apply_heading_target():
    data = {
        "schema": "diffdriveRL.route.v1",
        "field": "Skills",
        "rotatedField": False,
        "waypoints": [
            {"index": 0, "name": "Start", "x": -54.0, "y": -54.0, "headingDeg": 0.0},
            {"index": 1, "name": "Goal", "x": 0.0, "y": 0.0, "headingDeg": 90.0},
            {"index": 2, "name": "Exit", "x": 24.0, "y": 24.0, "headingDeg": 45.0},
        ],
        "actions": [{"name": "Intake On", "waypointIndex": 1, "offsetSeconds": 0.0, "code": "intakeState = true;"}],
        "purePursuitLikeSamples": [],
    }

    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8") as file:
        json.dump(data, file)
        file.flush()
        route_file = load_route_file(file.name)

    assert route_file["schema"] == "diffdriveRL.route.v1"
    assert len(route_file["waypoints"]) == 3
    assert route_file["waypoints"][1]["heading_deg"] == 90.0

    env = DiffDriveWaypointEnv(hard_obstacles_enabled=False, pins_enabled=False)
    env.reset(seed=1)
    apply_route_target(env, route_file["waypoints"], 1)

    assert env.target_x == 0.0
    assert env.target_y == 0.0
    assert env.has_target_heading
    assert abs(env.target_heading - math.pi / 2.0) < 1e-9
    assert env.has_next_target
    assert env.has_next_target_heading
    assert env.extra_waypoints == []


if __name__ == "__main__":
    test_load_route_file_and_apply_heading_target()

