import argparse
import os
import sys

import torch
import torch.nn as nn

from env import (
    BASE_OBS_SIZE,
    FIELD_OBJECTS,
    HARD_COLLISIONS_ENABLED,
    HARD_OBJECTS,
    OBJECT_OBS_START,
    OBS_SIZE,
    ROUTE_HINT_OBS_SIZE,
    SOFT_OBJECTS,
    DiffDriveWaypointEnv,
)

from skrl.agents.torch.ppo import PPO, PPO_CFG
from skrl.envs.wrappers.torch import wrap_env
from skrl.memories.torch import RandomMemory
from skrl.models.torch import GaussianMixin, DeterministicMixin, Model
from skrl.trainers.torch import SequentialTrainer
from skrl.utils import set_seed


TRAINING_PROFILES = {
    "stage1_clean": {
        "pins": False,
        "hard_obstacles": False,
        "connected_probability": 0.0,
        "init_checkpoint": "runs/replay/balanced_direction_seed.pt",
        "output": "runs/replay/curriculum_stage1_clean.pt",
        "learning_rate": 5.0e-5,
        "entropy_loss_scale": 0.001,
    },
    "stage2_light_obstacles": {
        "pins": True,
        "hard_obstacles": False,
        "connected_probability": 0.0,
        "init_checkpoint": "runs/replay/curriculum_stage1_clean.pt",
        "output": "runs/replay/curriculum_stage2_light_obstacles.pt",
        "learning_rate": 4.0e-5,
        "entropy_loss_scale": 0.0008,
    },
    "stage3_full_obstacles": {
        "pins": True,
        "hard_obstacles": True,
        "hard_collision_probability": 1.0,
        "blocked_route_probability": 0.35,
        "balanced_hard_route_probability": 0.35,
        "balanced_hard_focus_probability": 0.25,
        "connected_probability": 0.0,
        "init_checkpoint": "runs/replay/curriculum_stage3_hard_warmup.pt",
        "output": "runs/replay/curriculum_stage3_full_obstacles.pt",
        "learning_rate": 3.0e-5,
        "entropy_loss_scale": 0.0006,
    },
    "stage3_hard_warmup": {
        "pins": True,
        "hard_obstacles": True,
        "hard_collision_probability": 0.35,
        "connected_probability": 0.0,
        "init_checkpoint": "runs/replay/curriculum_stage2_light_obstacles.pt",
        "output": "runs/replay/curriculum_stage3_hard_warmup.pt",
        "learning_rate": 3.5e-5,
        "entropy_loss_scale": 0.0008,
    },
    "stage4_waypoints": {
        "pins": True,
        "hard_obstacles": True,
        "hard_collision_probability": 1.0,
        "blocked_route_probability": 0.35,
        "balanced_hard_route_probability": 0.35,
        "balanced_hard_focus_probability": 0.25,
        "connected_probability": 0.65,
        "connected_min_segments": 2,
        "connected_max_segments": 5,
        "target_heading_probability": 0.35,
        "connected_tangent_heading_probability": 0.65,
        "init_checkpoint": "runs/replay/curriculum_stage3_full_obstacles.pt",
        "output": "runs/replay/curriculum_stage4_waypoints.pt",
        "learning_rate": 2.0e-5,
        "entropy_loss_scale": 0.0005,
    },
    "heading_waypoint_tune": {
        "pins": True,
        "hard_obstacles": True,
        "hard_collision_probability": 1.0,
        "blocked_route_probability": 0.45,
        "balanced_hard_route_probability": 0.45,
        "balanced_hard_focus_probability": 0.35,
        "reverse_target_probability": 0.30,
        "recovery_start_probability": 0.20,
        "connected_probability": 0.80,
        "connected_min_segments": 2,
        "connected_max_segments": 5,
        "target_heading_probability": 0.45,
        "connected_tangent_heading_probability": 0.85,
        "init_checkpoint": "runs/replay/latest.pt",
        "output": "runs/replay/heading_waypoint_candidate.pt",
        "learning_rate": 5.0e-7,
        "entropy_loss_scale": 0.0015,
        "kl_threshold": 0.004,
        "ratio_clip": 0.04,
    },
    "heading_bridge_tune": {
        "pins": True,
        "hard_obstacles": True,
        "hard_collision_probability": 1.0,
        "blocked_route_probability": 0.25,
        "balanced_hard_route_probability": 0.35,
        "balanced_hard_focus_probability": 0.30,
        "reverse_target_probability": 0.15,
        "recovery_start_probability": 0.06,
        "connected_probability": 0.50,
        "connected_min_segments": 2,
        "connected_max_segments": 4,
        "target_heading_probability": 0.25,
        "connected_tangent_heading_probability": 0.65,
        "init_checkpoint": "runs/replay/latest.pt",
        "output": "runs/replay/heading_bridge_candidate.pt",
        "learning_rate": 3.0e-7,
        "entropy_loss_scale": 0.0012,
        "kl_threshold": 0.0025,
        "ratio_clip": 0.025,
    },
    "heading_bridge_smooth_tune": {
        "pins": True,
        "hard_obstacles": True,
        "hard_collision_probability": 1.0,
        "blocked_route_probability": 0.25,
        "balanced_hard_route_probability": 0.35,
        "balanced_hard_focus_probability": 0.30,
        "reverse_target_probability": 0.15,
        "recovery_start_probability": 0.06,
        "connected_probability": 0.50,
        "connected_min_segments": 2,
        "connected_max_segments": 4,
        "target_heading_probability": 0.25,
        "connected_tangent_heading_probability": 0.65,
        "init_checkpoint": "runs/replay/latest.pt",
        "output": "runs/replay/heading_bridge_smooth_candidate.pt",
        "learning_rate": 2.0e-7,
        "entropy_loss_scale": 0.0004,
        "kl_threshold": 0.0015,
        "ratio_clip": 0.015,
    },
    "obstacle_tune": {
        "pins": True,
        "hard_obstacles": True,
        "hard_collision_probability": 1.0,
        "blocked_route_probability": 0.50,
        "balanced_hard_route_probability": 0.50,
        "balanced_hard_focus_probability": 0.35,
        "connected_probability": 0.65,
        "connected_min_segments": 2,
        "connected_max_segments": 5,
        "target_heading_probability": 0.35,
        "connected_tangent_heading_probability": 0.65,
        "init_checkpoint": "runs/replay/latest.pt",
        "output": "runs/replay/obstacle_aware_candidate.pt",
        "learning_rate": 2.0e-5,
        "entropy_loss_scale": 0.0005,
    },
    "recovery_tune": {
        "pins": True,
        "hard_obstacles": True,
        "hard_collision_probability": 1.0,
        "blocked_route_probability": 0.45,
        "balanced_hard_route_probability": 0.45,
        "balanced_hard_focus_probability": 0.25,
        "reverse_target_probability": 0.35,
        "recovery_start_probability": 0.45,
        "connected_probability": 0.0,
        "target_heading_probability": 0.20,
        "connected_tangent_heading_probability": 0.20,
        "init_checkpoint": "runs/replay/latest.pt",
        "output": "runs/replay/recovery_candidate.pt",
        "learning_rate": 5.0e-7,
        "entropy_loss_scale": 0.0015,
        "kl_threshold": 0.004,
        "ratio_clip": 0.04,
    },
    "unstuck_hard_contact_tune": {
        "pins": True,
        "hard_obstacles": True,
        "hard_collision_probability": 1.0,
        "blocked_route_probability": 0.55,
        "balanced_hard_route_probability": 0.65,
        "balanced_hard_focus_probability": 0.45,
        "reverse_target_probability": 0.40,
        "recovery_start_probability": 0.55,
        "connected_probability": 0.35,
        "connected_min_segments": 2,
        "connected_max_segments": 3,
        "target_heading_probability": 0.20,
        "connected_tangent_heading_probability": 0.35,
        "init_checkpoint": "runs/replay/latest.pt",
        "output": "runs/replay/unstuck_hard_contact_candidate.pt",
        "learning_rate": 4.0e-7,
        "entropy_loss_scale": 0.001,
        "kl_threshold": 0.003,
        "ratio_clip": 0.03,
    },
    "fresh_hard_contact_curriculum": {
        "pins": True,
        "hard_obstacles": True,
        "hard_collision_probability": 1.0,
        "blocked_route_probability": 0.60,
        "balanced_hard_route_probability": 0.80,
        "balanced_hard_focus_probability": 0.65,
        "reverse_target_probability": 0.35,
        "recovery_start_probability": 0.35,
        "connected_probability": 0.45,
        "connected_min_segments": 2,
        "connected_max_segments": 4,
        "target_heading_probability": 0.30,
        "connected_tangent_heading_probability": 0.55,
        "init_checkpoint": "runs/replay/fresh_hard_contact_warmstart.pt",
        "output": "runs/replay/fresh_hard_contact_candidate.pt",
        "learning_rate": 1.5e-5,
        "entropy_loss_scale": 0.0012,
        "kl_threshold": 0.0,
        "ratio_clip": 0.12,
    },
}

SYMMETRIC_POLICY = False
PRE_HEADING_BASE_OBS_SIZE = 18
OLD_BASE_OBS_SIZE = 12
OLD_ROUTE_HINT_OBS_SIZE = 8


def argument_provided(name):
    prefix = f"--{name.replace('_', '-')}"
    return any(arg == prefix or arg.startswith(prefix + "=") for arg in sys.argv[1:])


class Policy(GaussianMixin, Model):
    def __init__(self, observation_space, state_space, action_space, device):
        Model.__init__(
            self,
            observation_space=observation_space,
            state_space=state_space,
            action_space=action_space,
            device=device,
        )
        GaussianMixin.__init__(
            self,
            clip_actions=False,
            clip_log_std=True,
            min_log_std=-5,
            max_log_std=2,
            reduction="sum",
        )

        self.net = nn.Sequential(
            nn.Linear(self.num_observations, 96),
            nn.Tanh(),
            nn.Linear(96, 96),
            nn.Tanh(),
            nn.Linear(96, self.num_actions),
        )

        self.log_std_parameter = nn.Parameter(torch.zeros(self.num_actions))

    def compute(self, inputs, role):
        x = torch.clamp(inputs["observations"], -100.0, 100.0) / 100.0
        action = torch.tanh(self.net(x))
        if SYMMETRIC_POLICY:
            mirrored_x = mirror_observations(x)
            mirrored_action = torch.tanh(self.net(mirrored_x))
            unmirrored_action = torch.stack(
                (mirrored_action[:, 1], mirrored_action[:, 0]),
                dim=1,
            )
            action = 0.5 * (action + unmirrored_action)
        return action, {"log_std": self.log_std_parameter}


def mirror_observations(observations):
    mirrored = observations.clone()

    # Base features: target and next target left-offsets plus heading/angular
    # values flip sign when the field is reflected left/right.
    mirrored[:, 1] *= -1.0
    mirrored[:, 3] *= -1.0
    mirrored[:, 5] *= -1.0
    mirrored[:, 8] = observations[:, 9]
    mirrored[:, 9] = observations[:, 8]
    mirrored[:, 11] *= -1.0
    mirrored[:, 18] *= -1.0
    mirrored[:, 20] *= -1.0

    route_start = BASE_OBS_SIZE
    mirrored[:, route_start + 2] *= -1.0
    mirrored[:, route_start + 5] *= -1.0
    mirrored[:, route_start + 7] *= -1.0
    mirrored[:, route_start + 10] *= -1.0

    for start in range(OBJECT_OBS_START, mirrored.shape[1], 6):
        mirrored[:, start + 1] *= -1.0

    return mirrored


class Value(DeterministicMixin, Model):
    def __init__(self, observation_space, state_space, action_space, device):
        Model.__init__(
            self,
            observation_space=observation_space,
            state_space=state_space,
            action_space=action_space,
            device=device,
        )
        DeterministicMixin.__init__(self, clip_actions=False)

        self.net = nn.Sequential(
            nn.Linear(self.num_observations, 96),
            nn.Tanh(),
            nn.Linear(96, 96),
            nn.Tanh(),
            nn.Linear(96, 1),
        )

    def compute(self, inputs, role):
        x = torch.clamp(inputs["observations"], -100.0, 100.0) / 100.0
        return self.net(x), {}


def mean_policy_action(policy, observation):
    observation_tensor = torch.as_tensor(
        observation,
        dtype=torch.float32,
        device=policy.device,
    ).unsqueeze(0)
    with torch.no_grad():
        action, _ = policy.compute({"observations": observation_tensor}, role="policy")
    return action.squeeze(0).detach().cpu().numpy()


def compatible_model_state(model, checkpoint_state):
    current_state = model.state_dict()
    compatible_state = {}

    for name, current_value in current_state.items():
        checkpoint_value = checkpoint_state.get(name)
        if checkpoint_value is None:
            compatible_state[name] = current_value
        elif checkpoint_value.shape == current_value.shape:
            compatible_state[name] = checkpoint_value
        elif name == "net.0.weight" and checkpoint_value.ndim == 2:
            expanded = torch.zeros_like(current_value)
            copy_rows = min(expanded.shape[0], checkpoint_value.shape[0])
            if checkpoint_value.shape[1] == 8 and expanded.shape[1] >= 12:
                expanded[:copy_rows, 0:4] = checkpoint_value[:copy_rows, 0:4]
                expanded[:copy_rows, 8:12] = checkpoint_value[:copy_rows, 4:8]
            elif (
                checkpoint_value.shape[1] == PRE_HEADING_BASE_OBS_SIZE + ROUTE_HINT_OBS_SIZE + len(FIELD_OBJECTS) * 6
                and expanded.shape[1] == OBS_SIZE
            ):
                old_object_start = PRE_HEADING_BASE_OBS_SIZE + ROUTE_HINT_OBS_SIZE
                expanded[:copy_rows, :PRE_HEADING_BASE_OBS_SIZE] = checkpoint_value[
                    :copy_rows,
                    :PRE_HEADING_BASE_OBS_SIZE,
                ]
                expanded[:copy_rows, BASE_OBS_SIZE:OBJECT_OBS_START] = checkpoint_value[
                    :copy_rows,
                    PRE_HEADING_BASE_OBS_SIZE:old_object_start,
                ]
                expanded[:copy_rows, OBJECT_OBS_START:] = checkpoint_value[:copy_rows, old_object_start:]
            elif (
                checkpoint_value.shape[1] == PRE_HEADING_BASE_OBS_SIZE + len(FIELD_OBJECTS) * 6
                and expanded.shape[1] == OBS_SIZE
            ):
                expanded[:copy_rows, :PRE_HEADING_BASE_OBS_SIZE] = checkpoint_value[
                    :copy_rows,
                    :PRE_HEADING_BASE_OBS_SIZE,
                ]
                expanded[:copy_rows, OBJECT_OBS_START:] = checkpoint_value[
                    :copy_rows,
                    PRE_HEADING_BASE_OBS_SIZE:,
                ]
            elif (
                checkpoint_value.shape[1] == OLD_BASE_OBS_SIZE + ROUTE_HINT_OBS_SIZE + len(FIELD_OBJECTS) * 6
                and expanded.shape[1] == OBS_SIZE
            ):
                old_object_start = OLD_BASE_OBS_SIZE + ROUTE_HINT_OBS_SIZE
                expanded[:copy_rows, :OLD_BASE_OBS_SIZE] = checkpoint_value[:copy_rows, :OLD_BASE_OBS_SIZE]
                expanded[:copy_rows, BASE_OBS_SIZE:OBJECT_OBS_START] = checkpoint_value[
                    :copy_rows,
                    OLD_BASE_OBS_SIZE:old_object_start,
                ]
                expanded[:copy_rows, OBJECT_OBS_START:] = checkpoint_value[:copy_rows, old_object_start:]
            elif (
                checkpoint_value.shape[1] == OLD_BASE_OBS_SIZE + OLD_ROUTE_HINT_OBS_SIZE + len(FIELD_OBJECTS) * 6
                and expanded.shape[1] == OBS_SIZE
            ):
                old_object_start = OLD_BASE_OBS_SIZE + OLD_ROUTE_HINT_OBS_SIZE
                expanded[:copy_rows, :OLD_BASE_OBS_SIZE] = checkpoint_value[:copy_rows, :OLD_BASE_OBS_SIZE]
                expanded[:copy_rows, BASE_OBS_SIZE:BASE_OBS_SIZE + OLD_ROUTE_HINT_OBS_SIZE] = checkpoint_value[
                    :copy_rows,
                    OLD_BASE_OBS_SIZE:old_object_start,
                ]
                expanded[:copy_rows, OBJECT_OBS_START:] = checkpoint_value[:copy_rows, old_object_start:]
            else:
                copy_cols = min(expanded.shape[1], checkpoint_value.shape[1])
                expanded[:copy_rows, :copy_cols] = checkpoint_value[:copy_rows, :copy_cols]
            compatible_state[name] = expanded
        else:
            compatible_state[name] = current_value

    return compatible_state


def load_policy_compatible(policy, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    policy.load_state_dict(compatible_model_state(policy, checkpoint["policy_state_dict"]))
    return checkpoint


def set_symmetric_policy(enabled):
    global SYMMETRIC_POLICY
    SYMMETRIC_POLICY = bool(enabled)


def load_value_compatible(value, checkpoint):
    checkpoint_state = checkpoint.get("value_state_dict")
    if checkpoint_state is None:
        return False
    value.load_state_dict(compatible_model_state(value, checkpoint_state))
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="Run without rendering")
    parser.add_argument("--profile", choices=sorted(TRAINING_PROFILES), default=None, help="Apply a training profile")
    parser.add_argument("--timesteps", type=int, default=500000)
    parser.add_argument("--seed", type=int, default=None)
    parser.set_defaults(pins=True)
    parser.add_argument("--pins", action="store_true", dest="pins", help="Enable soft pin/cup penalties")
    parser.add_argument("--no-pins", action="store_false", dest="pins", help="Disable soft pin/cup penalties")
    parser.set_defaults(hard_obstacles=True)
    parser.add_argument("--hard-obstacles", action="store_true", dest="hard_obstacles", help="Enable hard goal/match-loader collisions")
    parser.add_argument("--no-hard-obstacles", action="store_false", dest="hard_obstacles", help="Disable hard goal/match-loader collisions")
    parser.add_argument("--hard-collision-probability", type=float, default=1.0, help="Fraction of training episodes with physical hard-object blocking")
    parser.add_argument("--blocked-route-probability", type=float, default=0.0, help="Fraction of target samples that prefer a hard obstacle between robot and target")
    parser.add_argument("--balanced-hard-route-probability", type=float, default=0.0, help="Fraction of starts/blocked targets that deliberately balance coverage across hard objects")
    parser.add_argument("--balanced-hard-focus-probability", type=float, default=0.0, help="Fraction of starts/targets sampled near each hard object to balance field coverage")
    parser.add_argument("--reverse-target-probability", type=float, default=0.0, help="Fraction of targets sampled behind the robot to train efficient reverse driving")
    parser.add_argument("--recovery-start-probability", type=float, default=0.0, help="Fraction of episodes that start near a wall or hard obstacle to train unsticking")
    parser.add_argument("--connected-probability", type=float, default=0.0)
    parser.add_argument("--connected-min-segments", type=int, default=2)
    parser.add_argument("--connected-max-segments", type=int, default=5)
    parser.add_argument("--target-heading-probability", type=float, default=0.0, help="Fraction of targets with a required final heading")
    parser.add_argument("--connected-tangent-heading-probability", type=float, default=None, help="Fraction of connected route waypoints that require facing the next leg")
    parser.add_argument("--init-checkpoint", default=None, help="Start policy from an existing replay checkpoint")
    parser.add_argument("--output", default=None, help="Checkpoint path to write instead of the default replay path")
    parser.add_argument("--learning-rate", type=float, default=None, help="Override PPO learning rate")
    parser.add_argument("--entropy-loss-scale", type=float, default=None, help="Override PPO entropy loss scale")
    parser.add_argument("--kl-threshold", type=float, default=None, help="Override PPO KL early-stop threshold")
    parser.add_argument("--ratio-clip", type=float, default=None, help="Override PPO policy ratio clip")
    parser.add_argument("--symmetric-policy", action="store_true", help="Train/evaluate a left-right symmetric policy")
    args = parser.parse_args()
    set_symmetric_policy(args.symmetric_policy)

    if args.profile:
        profile = TRAINING_PROFILES[args.profile]
        for name, value in profile.items():
            if not argument_provided(name):
                setattr(args, name, value)

    set_seed(args.seed)

    env = DiffDriveWaypointEnv(
        render_mode=None if args.headless else "human",
        max_steps=900,
        pins_enabled=args.pins,
        hard_obstacles_enabled=args.hard_obstacles,
        hard_collision_probability=args.hard_collision_probability,
        blocked_route_probability=args.blocked_route_probability,
        balanced_hard_route_probability=args.balanced_hard_route_probability,
        balanced_hard_focus_probability=args.balanced_hard_focus_probability,
        reverse_target_probability=args.reverse_target_probability,
        recovery_start_probability=args.recovery_start_probability,
        connected_probability=args.connected_probability,
        connected_min_segments=args.connected_min_segments,
        connected_max_segments=args.connected_max_segments,
        target_heading_probability=args.target_heading_probability,
        connected_tangent_heading_probability=args.connected_tangent_heading_probability,
    )

    print()
    print("=" * 72)
    print("TRAINING ENVIRONMENT")
    print(f"Obstacle profile: {args.profile or 'manual'}")
    print(f"Hard collisions enabled: {HARD_COLLISIONS_ENABLED}")
    print(f"Hard obstacles enabled: {args.hard_obstacles}")
    print(f"Hard collision probability: {args.hard_collision_probability}")
    print(f"Blocked route target probability: {args.blocked_route_probability}")
    print(f"Balanced hard route probability: {args.balanced_hard_route_probability}")
    print(f"Balanced hard focus probability: {args.balanced_hard_focus_probability}")
    print(f"Reverse target probability: {args.reverse_target_probability}")
    print(f"Recovery start probability: {args.recovery_start_probability}")
    print(f"Target heading probability: {args.target_heading_probability}")
    print(f"Connected tangent heading probability: {args.connected_tangent_heading_probability}")
    print(f"Soft pin/cup penalties enabled: {args.pins}")
    print(f"Left/right symmetric policy: {SYMMETRIC_POLICY}")
    print(f"Field objects: {len(FIELD_OBJECTS)} total ({len(HARD_OBJECTS)} hard, {len(SOFT_OBJECTS)} soft)")
    print(
        f"Observation size: {OBS_SIZE} "
        f"({BASE_OBS_SIZE} base + {ROUTE_HINT_OBS_SIZE} route hint + {len(FIELD_OBJECTS)} objects x 6)"
    )
    print("=" * 72)

    env = wrap_env(env)
    device = env.device

    memory = RandomMemory(
        memory_size=1024,
        num_envs=env.num_envs,
        device=device,
        replacement=False,
    )

    models = {
        "policy": Policy(env.observation_space, env.state_space, env.action_space, device),
        "value": Value(env.observation_space, env.state_space, env.action_space, device),
    }

    for model in models.values():
        model.init_parameters(method_name="normal_", mean=0.0, std=0.1)

    if args.init_checkpoint:
        checkpoint = load_policy_compatible(models["policy"], args.init_checkpoint, device)
        if load_value_compatible(models["value"], checkpoint):
            print("Loaded initial value model")
        print(f"Loaded initial policy: {args.init_checkpoint}")

    cfg = PPO_CFG()
    cfg.rollouts = 1024
    cfg.learning_epochs = 8
    cfg.mini_batches = 8
    cfg.discount_factor = 0.99
    cfg.gae_lambda = 0.95
    cfg.learning_rate = args.learning_rate if args.learning_rate is not None else (1e-4 if args.init_checkpoint else 3e-4)
    cfg.random_timesteps = 0
    cfg.learning_starts = 0
    cfg.grad_norm_clip = 0.5
    cfg.ratio_clip = args.ratio_clip if args.ratio_clip is not None else (0.08 if args.init_checkpoint else 0.2)
    cfg.value_clip = 0.2
    cfg.entropy_loss_scale = args.entropy_loss_scale if args.entropy_loss_scale is not None else (0.003 if args.init_checkpoint else 0.006)
    cfg.value_loss_scale = 0.5
    cfg.kl_threshold = args.kl_threshold if args.kl_threshold is not None else (0.008 if args.init_checkpoint else 0.0)
    cfg.rewards_shaper = None
    cfg.time_limit_bootstrap = False
    cfg.experiment.write_interval = 0
    cfg.experiment.checkpoint_interval = 0
    cfg.experiment.directory = "runs/torch/diffdriveRL_PPO"

    agent = PPO(
        models=models,
        memory=memory,
        cfg=cfg,
        observation_space=env.observation_space,
        state_space=env.state_space,
        action_space=env.action_space,
        device=device,
    )

    trainer = SequentialTrainer(
        cfg={"timesteps": args.timesteps, "headless": args.headless},
        env=env,
        agents=agent,
    )

    trainer.train()

    os.makedirs("runs/replay", exist_ok=True)
    os.makedirs(".tmp", exist_ok=True)
    checkpoint_path = args.output or ("runs/replay/latest_pins.pt" if args.pins else "runs/replay/latest.pt")
    checkpoint_dir = os.path.dirname(checkpoint_path)
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)

    tmp_checkpoint_path = os.path.join(".tmp", os.path.basename(checkpoint_path) + ".tmp")
    checkpoint_data = {
        "policy_state_dict": models["policy"].state_dict(),
        "value_state_dict": models["value"].state_dict(),
        "timesteps": args.timesteps,
        "pins_enabled": args.pins,
        "hard_obstacles_enabled": args.hard_obstacles,
        "hard_collision_probability": args.hard_collision_probability,
        "blocked_route_probability": args.blocked_route_probability,
        "balanced_hard_route_probability": args.balanced_hard_route_probability,
        "balanced_hard_focus_probability": args.balanced_hard_focus_probability,
        "reverse_target_probability": args.reverse_target_probability,
        "recovery_start_probability": args.recovery_start_probability,
        "connected_probability": args.connected_probability,
        "connected_min_segments": args.connected_min_segments,
        "connected_max_segments": args.connected_max_segments,
        "target_heading_probability": args.target_heading_probability,
        "connected_tangent_heading_probability": args.connected_tangent_heading_probability,
        "observation_size": env.observation_space.shape[0],
        "field_object_count": len(FIELD_OBJECTS),
        "hard_object_count": len(HARD_OBJECTS),
        "soft_object_count": len(SOFT_OBJECTS),
        "hard_collisions_enabled": HARD_COLLISIONS_ENABLED,
        "symmetric_policy": SYMMETRIC_POLICY,
        "init_checkpoint": args.init_checkpoint,
        "profile": args.profile,
        "learning_rate": cfg.learning_rate,
        "entropy_loss_scale": cfg.entropy_loss_scale,
        "kl_threshold": cfg.kl_threshold,
        "ratio_clip": cfg.ratio_clip,
        "seed": args.seed,
    }
    with open(tmp_checkpoint_path, "wb") as checkpoint_file:
        torch.save(checkpoint_data, checkpoint_file)
    os.replace(tmp_checkpoint_path, checkpoint_path)

    print()
    print("=" * 72)
    print("TRAINING COMPLETE")
    print(f"Profile: {args.profile or 'manual'}")
    print(f"Pins enabled: {args.pins}")
    print(f"Hard obstacles enabled: {args.hard_obstacles}")
    print(f"Hard collision probability: {args.hard_collision_probability}")
    print(f"Blocked route target probability: {args.blocked_route_probability}")
    print(f"Balanced hard route probability: {args.balanced_hard_route_probability}")
    print(f"Balanced hard focus probability: {args.balanced_hard_focus_probability}")
    print(f"Target heading probability: {args.target_heading_probability}")
    print(f"Connected tangent heading probability: {args.connected_tangent_heading_probability}")
    print(f"Saved: {checkpoint_path}")
    replay_flags = []
    replay_flags.append("--pins" if args.pins else "--no-pins")
    replay_flags.append("--hard-obstacles" if args.hard_obstacles else "--no-hard-obstacles")
    print(f"Replay: python replay.py --checkpoint {checkpoint_path} {' '.join(replay_flags)}")
    print("=" * 72)


if __name__ == "__main__":
    main()
