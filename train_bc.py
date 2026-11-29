import argparse
import copy
import os

import numpy as np
import torch
import torch.nn.functional as F

from env import (
    FIELD_OBJECTS,
    HARD_COLLISIONS_ENABLED,
    HARD_OBJECTS,
    OBS_SIZE,
    SOFT_OBJECTS,
    DiffDriveWaypointEnv,
    MAX_WHEEL_SPEED_IN_S,
    STUCK_ESCAPE_CLEARANCE_IN,
    wrap_angle,
)
from train_ppo import Policy, load_policy_compatible


def normalize_wheel_action(left, right):
    scale = max(1.0, abs(left), abs(right))
    return np.array([left / scale, right / scale], dtype=np.float32)


def recovery_action(env):
    drive_x, drive_y = env._drive_target()
    target_angle = np.arctan2(drive_y - env.y, drive_x - env.x)
    front_error = wrap_angle(target_angle - env.theta)
    rear_error = wrap_angle(target_angle - (env.theta + np.pi))
    hard_clearance, wall_clearance = env._hard_and_wall_clearance()
    soft_clearance = env._soft_clearance()
    nearest_clearance = min(hard_clearance, wall_clearance, soft_clearance)
    distance = env._distance()

    rear_is_better = abs(rear_error) + 0.25 < abs(front_error)
    close_to_object = nearest_clearance < STUCK_ESCAPE_CLEARANCE_IN + 4.0
    if close_to_object or rear_is_better:
        alignment = max(0.0, np.cos(rear_error))
        speed = -min(0.85, max(0.28, distance / 42.0)) * (0.45 + 0.55 * alignment)
        if nearest_clearance < STUCK_ESCAPE_CLEARANCE_IN:
            speed = min(speed, -0.55)
        turn = np.clip(1.15 * rear_error, -0.85, 0.85)
        return normalize_wheel_action(speed - turn, speed + turn)

    speed = min(0.75, max(0.22, distance / 48.0)) * max(0.25, np.cos(front_error))
    turn = np.clip(1.25 * front_error, -0.85, 0.85)
    if nearest_clearance < STUCK_ESCAPE_CLEARANCE_IN + 8.0:
        speed *= 0.45
    return normalize_wheel_action(speed - turn, speed + turn)


def collect_rollout_data(env, episodes, max_steps):
    observations = []
    actions = []

    for episode in range(episodes):
        obs, _ = env.reset(seed=episode)

        for _ in range(max_steps):
            action = env.fast_arc_action()
            observations.append(obs.copy())
            actions.append(action.copy())

            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break

    observations = np.array(observations, dtype=np.float32)
    actions = np.array(actions, dtype=np.float32)
    return torch.tensor(observations), torch.tensor(actions)


def collect_random_state_data(env, samples):
    observations = []
    actions = []

    for sample in range(samples):
        obs, _ = env.reset(seed=sample)
        action = env.fast_arc_action()
        observations.append(obs.copy())
        actions.append(action.copy())

    observations = np.array(observations, dtype=np.float32)
    actions = np.array(actions, dtype=np.float32)
    return torch.tensor(observations), torch.tensor(actions)


def collect_recovery_data(env, episodes, max_steps):
    observations = []
    actions = []

    for episode in range(episodes):
        obs, _ = env.reset(seed=100000 + episode)

        for _ in range(max_steps):
            action = recovery_action(env)
            observations.append(obs.copy())
            actions.append(action.copy())

            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break

    observations = np.array(observations, dtype=np.float32)
    actions = np.array(actions, dtype=np.float32)
    return torch.tensor(observations), torch.tensor(actions)


def collect_policy_anchor_data(env, policy, samples):
    observations = []
    actions = []
    device = policy.device

    obs, _ = env.reset(seed=200000)
    for sample in range(samples):
        if sample == 0 or sample % 80 == 0:
            obs, _ = env.reset(seed=200000 + sample)
        obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            action_tensor, _ = policy.compute({"observations": obs_tensor}, role="policy")
        action = action_tensor.squeeze(0).detach().cpu().numpy().astype(np.float32)
        observations.append(obs.copy())
        actions.append(action.copy())
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset(seed=300000 + sample)

    observations = np.array(observations, dtype=np.float32)
    actions = np.array(actions, dtype=np.float32)
    return torch.tensor(observations), torch.tensor(actions)


def save_checkpoint(policy, path, examples):
    os.makedirs("runs/replay", exist_ok=True)
    os.makedirs(".tmp", exist_ok=True)
    tmp_path = os.path.join(".tmp", os.path.basename(path) + ".tmp")
    data = {
        "policy_state_dict": policy.state_dict(),
        "timesteps": examples,
        "pins_enabled": True,
        "field_object_count": len(FIELD_OBJECTS),
        "hard_object_count": len(HARD_OBJECTS),
        "soft_object_count": len(SOFT_OBJECTS),
        "hard_collisions_enabled": HARD_COLLISIONS_ENABLED,
        "observation_size": OBS_SIZE,
        "training": "fast_arc_behavior_cloning",
    }
    with open(tmp_path, "wb") as checkpoint_file:
        torch.save(data, checkpoint_file)
    os.replace(tmp_path, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--samples", type=int, default=180000)
    parser.add_argument("--max-steps", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=2028)
    parser.add_argument("--checkpoint", default="runs/replay/latest.pt")
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--mode", choices=("fast_arc", "recovery", "mixed"), default="fast_arc")
    parser.add_argument("--anchor-samples", type=int, default=0)
    parser.add_argument("--blocked-route-probability", type=float, default=0.0)
    parser.add_argument("--balanced-hard-route-probability", type=float, default=0.0)
    parser.add_argument("--balanced-hard-focus-probability", type=float, default=0.0)
    parser.add_argument("--recovery-start-probability", type=float, default=0.0)
    parser.add_argument("--reverse-target-probability", type=float, default=0.0)
    parser.add_argument("--target-heading-probability", type=float, default=0.0)
    parser.add_argument("--connected-tangent-heading-probability", type=float, default=None)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = DiffDriveWaypointEnv(
        render_mode=None,
        max_steps=args.max_steps,
        pins_enabled=True,
        hard_obstacles_enabled=True,
        hard_collision_probability=1.0,
        blocked_route_probability=args.blocked_route_probability,
        balanced_hard_route_probability=args.balanced_hard_route_probability,
        balanced_hard_focus_probability=args.balanced_hard_focus_probability,
        recovery_start_probability=args.recovery_start_probability,
        reverse_target_probability=args.reverse_target_probability,
        target_heading_probability=args.target_heading_probability,
        connected_tangent_heading_probability=args.connected_tangent_heading_probability,
    )
    device = torch.device("cpu")
    policy = Policy(env.observation_space, None, env.action_space, device)
    anchor_policy = None
    if args.init_checkpoint:
        load_policy_compatible(policy, args.init_checkpoint, device)
        anchor_policy = copy.deepcopy(policy).eval()
        print(f"Loaded initial policy: {args.init_checkpoint}")
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)

    observation_sets = []
    action_sets = []
    if args.mode in ("fast_arc", "mixed"):
        random_observations, random_actions = collect_random_state_data(env, args.samples)
        rollout_observations, rollout_actions = collect_rollout_data(
            env,
            args.episodes,
            args.max_steps,
        )
        observation_sets.extend([random_observations, rollout_observations])
        action_sets.extend([random_actions, rollout_actions])
    if args.mode in ("recovery", "mixed"):
        recovery_env = DiffDriveWaypointEnv(
            render_mode=None,
            max_steps=args.max_steps,
            pins_enabled=True,
            hard_obstacles_enabled=True,
            hard_collision_probability=1.0,
            blocked_route_probability=args.blocked_route_probability,
            balanced_hard_route_probability=args.balanced_hard_route_probability,
            balanced_hard_focus_probability=args.balanced_hard_focus_probability,
            recovery_start_probability=1.0,
            reverse_target_probability=0.7,
            target_heading_probability=args.target_heading_probability,
            connected_tangent_heading_probability=args.connected_tangent_heading_probability,
        )
        recovery_observations, recovery_actions = collect_recovery_data(
            recovery_env,
            args.episodes,
            args.max_steps,
        )
        recovery_env.close()
        observation_sets.append(recovery_observations)
        action_sets.append(recovery_actions)
    if args.anchor_samples > 0 and anchor_policy is not None:
        anchor_observations, anchor_actions = collect_policy_anchor_data(
            env,
            anchor_policy,
            args.anchor_samples,
        )
        observation_sets.append(anchor_observations)
        action_sets.append(anchor_actions)

    observations = torch.cat(observation_sets, dim=0)
    actions = torch.cat(action_sets, dim=0)
    examples = observations.shape[0]

    for epoch in range(args.epochs):
        order = torch.randperm(examples)
        total_loss = 0.0

        for start in range(0, examples, args.batch_size):
            indices = order[start:start + args.batch_size]
            batch_obs = observations[indices]
            batch_actions = actions[indices]

            predicted, _ = policy.compute({"observations": batch_obs}, role="policy")
            loss = F.mse_loss(predicted, batch_actions)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch_obs.shape[0]

        print(f"epoch={epoch + 1} loss={total_loss / examples:.6f}")

    save_checkpoint(policy, args.checkpoint, examples)
    env.close()
    print(f"Saved: {args.checkpoint}")


if __name__ == "__main__":
    main()
