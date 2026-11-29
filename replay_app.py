import argparse
import math
import numpy as np
import pygame

from env import DiffDriveWaypointEnv, screen_to_field
from route_io import apply_route_target, load_route_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="runs/replay/latest.pt")
    parser.set_defaults(pins=True)
    parser.add_argument("--pins", action="store_true", dest="pins", help="Enable soft pin/cup penalties")
    parser.add_argument("--no-pins", action="store_false", dest="pins", help="Disable soft pin/cup penalties")
    parser.set_defaults(hard_obstacles=True)
    parser.add_argument("--hard-obstacles", action="store_true", dest="hard_obstacles", help="Enable hard obstacle collisions")
    parser.add_argument("--no-hard-obstacles", action="store_false", dest="hard_obstacles", help="Disable hard obstacle collisions")
    parser.add_argument("--hard-collision-probability", type=float, default=1.0, help="Fraction of resets with physical hard-object blocking")
    parser.add_argument("--symmetric-policy", action="store_true", help="Replay using left-right symmetric policy output")
    parser.add_argument("--route-file", default=None, help="Load a RouteLabPrototype JSON route")
    args = parser.parse_args()

    env = DiffDriveWaypointEnv(
        render_mode="human",
        max_steps=900,
        pins_enabled=args.pins,
        hard_obstacles_enabled=args.hard_obstacles,
        hard_collision_probability=args.hard_collision_probability,
    )
    obs, _ = env.reset(seed=0)

    env.render()
    pygame.event.clear()

    import torch

    from train_ppo import Policy, load_policy_compatible, mean_policy_action, set_symmetric_policy

    device = torch.device("cpu")
    set_symmetric_policy(args.symmetric_policy)
    policy = Policy(env.observation_space, None, env.action_space, device)

    load_policy_compatible(policy, args.checkpoint, device)
    policy.eval()

    route = []
    route_index = 0
    hold = True
    running = True
    action = np.zeros(2, dtype=np.float32)
    info = {}

    def update_telemetry():
        env.telemetry_lines = [
            f"L motor: {float(action[0]): .3f}",
            f"R motor: {float(action[1]): .3f}",
            "control: RL policy" + (" + symmetry" if args.symmetric_policy else ""),
            f"target: {env._distance():5.1f} in",
            f"heading target: {int(env.has_target_heading)}",
            f"heading err: {float(info.get('target_heading_error', 0.0)): .3f}",
            f"turn cmd: {float(info.get('turn_command_fraction', 0.0)): .3f}",
            f"signed turn: {float(info.get('signed_turn_command', 0.0)): .3f}",
            f"spin: {float(info.get('spin_in_place', 0.0)): .3f}",
            f"wrong turn: {float(info.get('wrong_turn', 0.0)): .3f}",
            f"dir wrong: {float(info.get('directional_wrong_turn', 0.0)): .3f}",
            f"aligned turn: {float(info.get('aligned_turn', 0.0)): .3f}",
            f"hard hits: {int(info.get('hit_hard_blocker', False))}",
            f"wall hit: {int(info.get('hit_wall', False))}",
        ]

    def sync_route():
        nonlocal hold, route_index

        if not route:
            env.next_target_x = env.target_x
            env.next_target_y = env.target_y
            env.target_heading = 0.0
            env.has_target_heading = False
            env.next_target_heading = 0.0
            env.has_next_target_heading = False
            env.has_next_target = False
            env.connected_mode = False
            env.segments_remaining = 1
            route_index = 0
            hold = True
            return

        route_index = min(route_index, len(route) - 1)
        apply_route_target(env, route, route_index)
        hold = False
        update_telemetry()

    def load_route_into_env(path):
        nonlocal route, route_index, hold, obs

        loaded = load_route_file(path)
        waypoints = loaded["waypoints"]
        if len(waypoints) >= 2:
            start = waypoints[0]
            env.x = float(start["x"])
            env.y = float(start["y"])
            if start.get("heading_deg") is not None:
                env.theta = math.radians(float(start["heading_deg"]))
            route = waypoints[1:]
        else:
            route = waypoints
        route_index = 0
        sync_route()
        obs = env._get_obs()
        hold = False

    if args.route_file:
        load_route_into_env(args.route_file)

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                # Some launch paths post a synthetic quit immediately. Use
                # Escape for intentional shutdown so replay does not vanish.
                continue

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    obs, _ = env.reset()
                    route.clear()
                    route_index = 0
                    env.extra_waypoints = []
                    action[:] = 0.0
                    info.clear()
                    hold = False
                elif event.key == pygame.K_c:
                    route.clear()
                    route_index = 0
                    action[:] = 0.0
                    info.clear()
                    sync_route()

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                x, y = screen_to_field(*event.pos)
                route.append({"name": f"Click {len(route) + 1}", "x": x, "y": y, "heading_deg": None})
                sync_route()
                obs = env._get_obs()

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
                x, y = screen_to_field(*event.pos)
                route[:] = [{"name": "Target", "x": x, "y": y, "heading_deg": None}]
                route_index = 0
                sync_route()
                obs = env._get_obs()

        if not hold:
            obs = env._get_obs()
            action = mean_policy_action(policy, obs).astype(np.float32)
            obs, reward, terminated, truncated, info = env.step(action)

            if info.get("segment_reached", False) and route:
                route_index += 1
                if route_index >= len(route):
                    route.clear()
                    route_index = 0
                sync_route()
                obs = env._get_obs()
            elif truncated or terminated:
                obs, _ = env.reset()
                route.clear()
                route_index = 0
                env.extra_waypoints = []
                action[:] = 0.0
                info.clear()
                hold = False
        else:
            action[:] = 0.0
            info.clear()

        update_telemetry()
        env.render()

    env.close()


if __name__ == "__main__":
    main()
