#!/usr/bin/env python3

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def relaunch_in_project_env():
    env_python = os.path.expanduser("~/skrl-env/bin/python")
    if sys.executable == env_python or not os.path.exists(env_python):
        return
    os.execv(env_python, [env_python, *sys.argv])


relaunch_in_project_env()


STAGES = [
    {
        "name": "fix1_obstacle_avoidance",
        "fixes": ["obstacle avoidance", "balanced hard-object sampling"],
        "timesteps": 350000,
        "pins": False,
        "hard_obstacles": True,
        "blocked_route_probability": 0.70,
        "balanced_hard_route_probability": 0.95,
        "balanced_hard_focus_probability": 0.75,
        "reverse_target_probability": 0.18,
        "recovery_start_probability": 0.05,
        "connected_probability": 0.0,
        "target_heading_probability": 0.0,
        "learning_rate": 2.0e-6,
        "entropy_loss_scale": 0.0014,
        "kl_threshold": 0.004,
        "ratio_clip": 0.045,
        "eval": "hard_routes",
        "min_success_floor": 0.72,
        "max_success_drop": 0.05,
        "max_hard_hits_per_segment": 160.0,
        "max_contact_step_rate": 0.32,
        "min_score_gain": 2.0,
    },
    {
        "name": "fix2_hard_contact_recovery",
        "fixes": ["hard-contact recovery", "unstuck behavior"],
        "timesteps": 350000,
        "pins": False,
        "hard_obstacles": True,
        "blocked_route_probability": 0.45,
        "balanced_hard_route_probability": 0.70,
        "balanced_hard_focus_probability": 0.85,
        "reverse_target_probability": 0.45,
        "recovery_start_probability": 0.75,
        "connected_probability": 0.0,
        "target_heading_probability": 0.0,
        "learning_rate": 1.5e-6,
        "entropy_loss_scale": 0.0016,
        "kl_threshold": 0.0035,
        "ratio_clip": 0.04,
        "reward_overrides": {
            "HARD_CONTACT_DURATION_PENALTY": 8.0,
            "HARD_CONTACT_DURATION_SCALE": 0.28,
            "HARD_ESCAPE_PROGRESS_WEIGHT": 60.0,
            "STUCK_ESCAPE_PROGRESS_WEIGHT": 70.0,
            "STUCK_REVERSE_ESCAPE_WEIGHT": 44.0,
            "STUCK_PUSH_PENALTY": 85.0,
        },
        "eval": "recovery",
        "min_success_floor": 0.62,
        "max_success_drop": 0.08,
        "max_contact_step_rate": 0.30,
        "max_consecutive_contact": 420,
        "min_score_gain": 2.0,
    },
    {
        "name": "fix3_soft_obstacle_avoidance",
        "fixes": ["soft pin/cup avoidance", "24-inch detour budget"],
        "timesteps": 300000,
        "pins": True,
        "hard_obstacles": True,
        "blocked_route_probability": 0.30,
        "balanced_hard_route_probability": 0.45,
        "balanced_hard_focus_probability": 0.50,
        "reverse_target_probability": 0.22,
        "recovery_start_probability": 0.12,
        "connected_probability": 0.0,
        "target_heading_probability": 0.0,
        "learning_rate": 1.2e-6,
        "entropy_loss_scale": 0.0014,
        "kl_threshold": 0.003,
        "ratio_clip": 0.035,
        "reward_overrides": {
            "SOFT_CONTACT_PENALTY": 115.0,
            "SOFT_PROXIMITY_WEIGHT": 1.0,
            "SOFT_ROUTE_DRIVE_WEIGHT": 10.0,
            "SOFT_ROUTE_LATERAL_ESCAPE_WEIGHT": 6.0,
            "SOFT_ROUTE_BUDGET_ESCAPE_WEIGHT": 7.0,
        },
        "eval": "soft_routes",
        "min_success_floor": 0.68,
        "max_success_drop": 0.06,
        "max_soft_penalty_per_segment": 700.0,
        "min_soft_budget_ok_rate": 0.92,
        "min_score_gain": 2.0,
    },
    {
        "name": "fix4_staged_mixed_curriculum",
        "fixes": ["less abrupt mixed curriculum"],
        "timesteps": 250000,
        "pins": True,
        "hard_obstacles": True,
        "blocked_route_probability": 0.45,
        "balanced_hard_route_probability": 0.65,
        "balanced_hard_focus_probability": 0.55,
        "reverse_target_probability": 0.28,
        "recovery_start_probability": 0.22,
        "connected_probability": 0.20,
        "connected_min_segments": 2,
        "connected_max_segments": 3,
        "target_heading_probability": 0.10,
        "connected_tangent_heading_probability": 0.20,
        "learning_rate": 8.0e-7,
        "entropy_loss_scale": 0.0012,
        "kl_threshold": 0.0025,
        "ratio_clip": 0.03,
        "eval": "mixed",
        "min_success_floor": 0.68,
        "max_success_drop": 0.05,
        "min_score_gain": 1.0,
    },
    {
        "name": "fix5_connected_waypoints",
        "fixes": ["connected waypoint routing"],
        "timesteps": 350000,
        "pins": True,
        "hard_obstacles": True,
        "blocked_route_probability": 0.42,
        "balanced_hard_route_probability": 0.60,
        "balanced_hard_focus_probability": 0.55,
        "reverse_target_probability": 0.30,
        "recovery_start_probability": 0.18,
        "connected_probability": 0.75,
        "connected_min_segments": 2,
        "connected_max_segments": 5,
        "target_heading_probability": 0.15,
        "connected_tangent_heading_probability": 0.50,
        "learning_rate": 7.0e-7,
        "entropy_loss_scale": 0.001,
        "kl_threshold": 0.002,
        "ratio_clip": 0.025,
        "eval": "connected",
        "min_success_floor": 0.66,
        "max_success_drop": 0.06,
        "min_score_gain": 1.0,
    },
    {
        "name": "fix6_target_heading_approach",
        "fixes": ["requested target-heading approach"],
        "timesteps": 350000,
        "pins": True,
        "hard_obstacles": True,
        "blocked_route_probability": 0.38,
        "balanced_hard_route_probability": 0.55,
        "balanced_hard_focus_probability": 0.50,
        "reverse_target_probability": 0.30,
        "recovery_start_probability": 0.16,
        "connected_probability": 0.70,
        "connected_min_segments": 2,
        "connected_max_segments": 5,
        "target_heading_probability": 0.55,
        "connected_tangent_heading_probability": 0.85,
        "learning_rate": 6.0e-7,
        "entropy_loss_scale": 0.001,
        "kl_threshold": 0.0018,
        "ratio_clip": 0.022,
        "reward_overrides": {
            "TARGET_HEADING_APPROACH_WEIGHT": 3.0,
            "TARGET_HEADING_PROGRESS_WEIGHT": 7.0,
            "TARGET_HEADING_FINAL_WEIGHT": 10.0,
        },
        "eval": "heading",
        "min_success_floor": 0.62,
        "max_success_drop": 0.07,
        "min_heading_success": 0.58,
        "min_score_gain": 0.0,
    },
    {
        "name": "fix7_smoothness_strict_gate",
        "fixes": ["smoothness", "strict promotion gate"],
        "timesteps": 250000,
        "pins": True,
        "hard_obstacles": True,
        "blocked_route_probability": 0.36,
        "balanced_hard_route_probability": 0.52,
        "balanced_hard_focus_probability": 0.48,
        "reverse_target_probability": 0.32,
        "recovery_start_probability": 0.14,
        "connected_probability": 0.70,
        "connected_min_segments": 2,
        "connected_max_segments": 5,
        "target_heading_probability": 0.50,
        "connected_tangent_heading_probability": 0.80,
        "learning_rate": 4.0e-7,
        "entropy_loss_scale": 0.0008,
        "kl_threshold": 0.0015,
        "ratio_clip": 0.018,
        "reward_overrides": {
            "SMOOTHNESS_WEIGHT": 0.20,
            "FLUID_MOTION_REWARD_WEIGHT": 0.75,
            "JITTER_SIGN_FLIP_WEIGHT": 7.0,
            "JITTER_ACTION_REVERSAL_WEIGHT": 4.5,
        },
        "eval": "strict",
        "min_success_floor": 0.62,
        "max_success_drop": 0.04,
        "max_action_delta_ratio": 1.02,
        "max_heading_change_drive_rate_ratio": 1.02,
        "min_score_gain": 0.0,
    },
]


EVAL_SCENARIOS = {
    "hard_routes": {
        "pins": False,
        "hard_obstacles": True,
        "blocked_route_probability": 0.80,
        "balanced_hard_route_probability": 1.0,
        "balanced_hard_focus_probability": 0.70,
        "recovery_start_probability": 0.0,
        "connected_probability": 0.0,
        "target_heading_probability": 0.0,
    },
    "recovery": {
        "pins": False,
        "hard_obstacles": True,
        "blocked_route_probability": 0.35,
        "balanced_hard_route_probability": 0.70,
        "balanced_hard_focus_probability": 1.0,
        "recovery_start_probability": 0.80,
        "connected_probability": 0.0,
        "target_heading_probability": 0.0,
    },
    "soft_routes": {
        "pins": True,
        "hard_obstacles": True,
        "blocked_route_probability": 0.30,
        "balanced_hard_route_probability": 0.50,
        "balanced_hard_focus_probability": 0.45,
        "recovery_start_probability": 0.05,
        "connected_probability": 0.0,
        "target_heading_probability": 0.0,
    },
    "mixed": {
        "pins": True,
        "hard_obstacles": True,
        "blocked_route_probability": 0.45,
        "balanced_hard_route_probability": 0.65,
        "balanced_hard_focus_probability": 0.55,
        "recovery_start_probability": 0.20,
        "connected_probability": 0.25,
        "connected_min_segments": 2,
        "connected_max_segments": 3,
        "target_heading_probability": 0.15,
        "connected_tangent_heading_probability": 0.25,
    },
    "connected": {
        "pins": True,
        "hard_obstacles": True,
        "blocked_route_probability": 0.42,
        "balanced_hard_route_probability": 0.60,
        "balanced_hard_focus_probability": 0.50,
        "recovery_start_probability": 0.15,
        "connected_probability": 0.80,
        "connected_min_segments": 2,
        "connected_max_segments": 5,
        "target_heading_probability": 0.20,
        "connected_tangent_heading_probability": 0.55,
    },
    "heading": {
        "pins": True,
        "hard_obstacles": True,
        "blocked_route_probability": 0.40,
        "balanced_hard_route_probability": 0.55,
        "balanced_hard_focus_probability": 0.50,
        "recovery_start_probability": 0.15,
        "connected_probability": 0.75,
        "connected_min_segments": 2,
        "connected_max_segments": 5,
        "target_heading_probability": 0.60,
        "connected_tangent_heading_probability": 0.90,
    },
    "strict": {
        "pins": True,
        "hard_obstacles": True,
        "blocked_route_probability": 0.45,
        "balanced_hard_route_probability": 0.65,
        "balanced_hard_focus_probability": 0.55,
        "recovery_start_probability": 0.20,
        "connected_probability": 0.80,
        "connected_min_segments": 2,
        "connected_max_segments": 5,
        "target_heading_probability": 0.50,
        "connected_tangent_heading_probability": 0.85,
    },
}


def bool_flag(enabled, positive, negative):
    return positive if enabled else negative


def child_env(stage=None):
    env = os.environ.copy()
    root = Path.cwd()
    env.setdefault("TMPDIR", str(root / ".sim-cache"))
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(root / ".sim-cache" / "torchinductor"))
    for name, value in (stage or {}).get("reward_overrides", {}).items():
        env[f"DDRL_{name}"] = str(value)
    return env


def run_json(command, env):
    result = subprocess.run(command, check=True, env=env, capture_output=True, text=True)
    return json.loads(result.stdout)


def run_logged(command, env, log_path):
    with log_path.open("w", encoding="utf-8") as log_file:
        subprocess.run(command, check=True, env=env, stdout=log_file, stderr=subprocess.STDOUT)


def per_episode(metrics, key):
    return float(metrics.get(key, 0.0)) / max(1.0, float(metrics.get("episodes", 1)))


def per_segment(metrics, key):
    return float(metrics.get(key, 0.0)) / max(1.0, float(metrics.get("segments_reached", 0)))


def rate(metrics, key, default=0.0):
    value = metrics.get(key)
    return float(default if value is None else value)


def metric_score(metrics):
    success = rate(metrics, "success_rate")
    heading_success = rate(metrics, "target_heading_success_rate", 1.0)
    hard_hits = per_segment(metrics, "hard_blocker_hits")
    wall_hits = per_episode(metrics, "wall_hits")
    soft_penalty = per_segment(metrics, "pin_penalty_total")
    contact_rate = rate(metrics, "hard_contact_step_rate")
    max_contact = rate(metrics, "max_consecutive_hard_contact_steps")
    time_ratio = rate(metrics, "avg_time_ratio", 20.0)
    action_delta = rate(metrics, "avg_action_delta")
    heading_change = rate(metrics, "avg_heading_change_drive_rate")
    soft_budget_ok = rate(metrics, "soft_route_budget_ok_rate", 1.0)

    return (
        1200.0 * success
        + 160.0 * heading_success
        + 90.0 * soft_budget_ok
        - 1.4 * hard_hits
        - 22.0 * wall_hits
        - 0.02 * soft_penalty
        - 260.0 * contact_rate
        - 0.25 * max_contact
        - 15.0 * time_ratio
        - 28.0 * action_delta
        - 40.0 * heading_change
    )


def summarize(metrics):
    return {
        "success_rate": rate(metrics, "success_rate"),
        "target_heading_success_rate": metrics.get("target_heading_success_rate"),
        "segments_reached": metrics.get("segments_reached"),
        "hard_hits_per_segment": per_segment(metrics, "hard_blocker_hits"),
        "wall_hits_per_episode": per_episode(metrics, "wall_hits"),
        "hard_contact_step_rate": rate(metrics, "hard_contact_step_rate"),
        "max_consecutive_hard_contact_steps": rate(metrics, "max_consecutive_hard_contact_steps"),
        "soft_penalty_per_segment": per_segment(metrics, "pin_penalty_total"),
        "soft_route_budget_ok_rate": rate(metrics, "soft_route_budget_ok_rate", 1.0),
        "avg_time_ratio": metrics.get("avg_time_ratio"),
        "avg_seconds_per_segment": metrics.get("avg_seconds_per_segment"),
        "avg_action_delta": metrics.get("avg_action_delta"),
        "avg_heading_change_drive_rate": metrics.get("avg_heading_change_drive_rate"),
        "avg_path_efficiency": metrics.get("avg_path_efficiency"),
        "score": metric_score(metrics),
    }


def scenario_args(scenario):
    args = [
        bool_flag(scenario["pins"], "--pins", "--no-pins"),
        bool_flag(scenario["hard_obstacles"], "--hard-obstacles", "--no-hard-obstacles"),
        "--hard-collision-probability",
        "1.0",
        "--blocked-route-probability",
        str(scenario.get("blocked_route_probability", 0.0)),
        "--balanced-hard-route-probability",
        str(scenario.get("balanced_hard_route_probability", 0.0)),
        "--balanced-hard-focus-probability",
        str(scenario.get("balanced_hard_focus_probability", 0.0)),
        "--recovery-start-probability",
        str(scenario.get("recovery_start_probability", 0.0)),
        "--connected-probability",
        str(scenario.get("connected_probability", 0.0)),
        "--connected-min-segments",
        str(scenario.get("connected_min_segments", 2)),
        "--connected-max-segments",
        str(scenario.get("connected_max_segments", 5)),
        "--target-heading-probability",
        str(scenario.get("target_heading_probability", 0.0)),
    ]
    if "connected_tangent_heading_probability" in scenario:
        args.extend(
            [
                "--connected-tangent-heading-probability",
                str(scenario["connected_tangent_heading_probability"]),
            ]
        )
    return args


def eval_checkpoint(stage, checkpoint, episodes):
    scenario = EVAL_SCENARIOS[stage["eval"]]
    return run_json(
        [
            sys.executable,
            "eval.py",
            "--checkpoint",
            checkpoint,
            "--episodes",
            str(episodes),
            "--failure-samples",
            "3",
            "--no-rollout-samples",
            *scenario_args(scenario),
        ],
        child_env(stage),
    )


def train_stage(stage, init_checkpoint, output_checkpoint, timesteps, seed, log_path):
    command = [
        sys.executable,
        "train_ppo.py",
        "--headless",
        "--timesteps",
        str(timesteps),
        "--seed",
        str(seed),
        bool_flag(stage["pins"], "--pins", "--no-pins"),
        bool_flag(stage["hard_obstacles"], "--hard-obstacles", "--no-hard-obstacles"),
        "--hard-collision-probability",
        "1.0",
        "--blocked-route-probability",
        str(stage["blocked_route_probability"]),
        "--balanced-hard-route-probability",
        str(stage["balanced_hard_route_probability"]),
        "--balanced-hard-focus-probability",
        str(stage["balanced_hard_focus_probability"]),
        "--reverse-target-probability",
        str(stage["reverse_target_probability"]),
        "--recovery-start-probability",
        str(stage["recovery_start_probability"]),
        "--connected-probability",
        str(stage["connected_probability"]),
        "--connected-min-segments",
        str(stage.get("connected_min_segments", 2)),
        "--connected-max-segments",
        str(stage.get("connected_max_segments", 5)),
        "--target-heading-probability",
        str(stage["target_heading_probability"]),
        "--init-checkpoint",
        init_checkpoint,
        "--output",
        output_checkpoint,
        "--learning-rate",
        str(stage["learning_rate"]),
        "--entropy-loss-scale",
        str(stage["entropy_loss_scale"]),
        "--kl-threshold",
        str(stage["kl_threshold"]),
        "--ratio-clip",
        str(stage["ratio_clip"]),
    ]
    if "connected_tangent_heading_probability" in stage:
        command.extend(
            [
                "--connected-tangent-heading-probability",
                str(stage["connected_tangent_heading_probability"]),
            ]
        )
    run_logged(command, child_env(stage), log_path)


def promotion_gate(stage, baseline, candidate):
    baseline_success = baseline["success_rate"]
    candidate_success = candidate["success_rate"]
    min_success = max(stage["min_success_floor"], baseline_success - stage["max_success_drop"])
    if candidate_success < min_success:
        return False, f"success {candidate_success:.3f} below gate {min_success:.3f}"

    score_gain = candidate["score"] - baseline["score"]
    if score_gain < stage.get("min_score_gain", 0.0):
        return False, f"score gain {score_gain:.1f} below {stage.get('min_score_gain', 0.0):.1f}"

    if "max_hard_hits_per_segment" in stage and candidate["hard_hits_per_segment"] > stage["max_hard_hits_per_segment"]:
        return False, (
            f"hard hits/segment {candidate['hard_hits_per_segment']:.1f} "
            f"> {stage['max_hard_hits_per_segment']:.1f}"
        )
    if "max_contact_step_rate" in stage and candidate["hard_contact_step_rate"] > stage["max_contact_step_rate"]:
        return False, (
            f"hard contact step rate {candidate['hard_contact_step_rate']:.3f} "
            f"> {stage['max_contact_step_rate']:.3f}"
        )
    if "max_consecutive_contact" in stage and candidate["max_consecutive_hard_contact_steps"] > stage["max_consecutive_contact"]:
        return False, (
            f"max contact {candidate['max_consecutive_hard_contact_steps']:.0f} "
            f"> {stage['max_consecutive_contact']:.0f}"
        )
    if "max_soft_penalty_per_segment" in stage and candidate["soft_penalty_per_segment"] > stage["max_soft_penalty_per_segment"]:
        return False, (
            f"soft penalty/segment {candidate['soft_penalty_per_segment']:.1f} "
            f"> {stage['max_soft_penalty_per_segment']:.1f}"
        )
    if "min_soft_budget_ok_rate" in stage and candidate["soft_route_budget_ok_rate"] < stage["min_soft_budget_ok_rate"]:
        return False, (
            f"soft budget ok {candidate['soft_route_budget_ok_rate']:.3f} "
            f"< {stage['min_soft_budget_ok_rate']:.3f}"
        )
    if "min_heading_success" in stage:
        heading_success = candidate["target_heading_success_rate"]
        if heading_success is None or heading_success < stage["min_heading_success"]:
            heading_value = 0.0 if heading_success is None else heading_success
            return False, f"heading success {heading_value:.3f} < {stage['min_heading_success']:.3f}"
    if "max_action_delta_ratio" in stage:
        baseline_delta = max(1e-6, float(baseline["avg_action_delta"] or 0.0))
        candidate_delta = float(candidate["avg_action_delta"] or 0.0)
        if candidate_delta > baseline_delta * stage["max_action_delta_ratio"]:
            return False, f"action delta {candidate_delta:.4f} > allowed {baseline_delta * stage['max_action_delta_ratio']:.4f}"
    if "max_heading_change_drive_rate_ratio" in stage:
        baseline_rate = max(1e-6, float(baseline["avg_heading_change_drive_rate"] or 0.0))
        candidate_rate = float(candidate["avg_heading_change_drive_rate"] or 0.0)
        if candidate_rate > baseline_rate * stage["max_heading_change_drive_rate_ratio"]:
            return False, (
                f"drive heading-change rate {candidate_rate:.4f} "
                f"> allowed {baseline_rate * stage['max_heading_change_drive_rate_ratio']:.4f}"
            )

    return True, "passed"


def selected_stages(start_name, stop_name):
    names = [stage["name"] for stage in STAGES]
    start = names.index(start_name)
    stop = names.index(stop_name)
    if stop < start:
        raise SystemExit("--stop-stage must be at or after --start-stage")
    return STAGES[start : stop + 1]


def print_plan(stages):
    print("Staged model-fix curriculum:")
    for index, stage in enumerate(stages, start=1):
        fixes = ", ".join(stage["fixes"])
        print(f"  {index}. {stage['name']} ({fixes})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="runs/replay/latest.pt")
    parser.add_argument("--start-stage", default=STAGES[0]["name"], choices=[stage["name"] for stage in STAGES])
    parser.add_argument("--stop-stage", default=STAGES[-1]["name"], choices=[stage["name"] for stage in STAGES])
    parser.add_argument("--timesteps-scale", type=float, default=1.0)
    parser.add_argument("--eval-episodes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=4300)
    parser.add_argument("--promote", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print the staged plan without training")
    parser.add_argument("--work-dir", default=None)
    args = parser.parse_args()

    stages = selected_stages(args.start_stage, args.stop_stage)
    print_plan(stages)
    if args.dry_run:
        return

    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    work_dir = Path(args.work_dir or f"runs/staged_obstacle_train/{run_id}")
    work_dir.mkdir(parents=True, exist_ok=True)

    active_checkpoint = args.baseline
    records = []
    for index, stage in enumerate(stages):
        stage_dir = work_dir / stage["name"]
        stage_dir.mkdir(parents=True, exist_ok=True)
        output_checkpoint = str(stage_dir / "candidate.pt")
        timesteps = max(1, int(stage["timesteps"] * args.timesteps_scale))

        print()
        print("=" * 72)
        print(f"{stage['name']}: {', '.join(stage['fixes'])}")
        print(f"Training {timesteps} steps from {active_checkpoint}")
        print("=" * 72)

        baseline_metrics = summarize(eval_checkpoint(stage, active_checkpoint, args.eval_episodes))
        train_stage(
            stage,
            active_checkpoint,
            output_checkpoint,
            timesteps,
            args.seed + index,
            stage_dir / "train.log",
        )
        candidate_metrics = summarize(eval_checkpoint(stage, output_checkpoint, args.eval_episodes))
        passed, reason = promotion_gate(stage, baseline_metrics, candidate_metrics)
        record = {
            "stage": stage,
            "checkpoint": output_checkpoint,
            "baseline": baseline_metrics,
            "candidate": candidate_metrics,
            "passed": passed,
            "reason": reason,
        }
        records.append(record)
        with (stage_dir / "result.json").open("w", encoding="utf-8") as file:
            json.dump(record, file, indent=2)

        print(
            f"{stage['name']}: success {baseline_metrics['success_rate']:.3f} -> "
            f"{candidate_metrics['success_rate']:.3f}, score {baseline_metrics['score']:.1f} -> "
            f"{candidate_metrics['score']:.1f}, gate {'PASS' if passed else 'FAIL'} ({reason})"
        )

        if not passed:
            break
        active_checkpoint = output_checkpoint

    summary = {
        "args": vars(args),
        "records": records,
        "best_checkpoint": active_checkpoint,
        "promoted": False,
    }

    if args.promote and active_checkpoint != args.baseline:
        backup_path = f"{args.baseline}.before_staged_obstacle_train"
        shutil.copy2(args.baseline, backup_path)
        shutil.copy2(active_checkpoint, args.baseline)
        summary["promoted"] = True
        summary["backup"] = backup_path

    with (work_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(f"Log: {work_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
