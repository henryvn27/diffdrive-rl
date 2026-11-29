import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


BASE_REWARDS = {
    "PROGRESS_WEIGHT": 5.0,
    "FACING_ALIGNMENT_WEIGHT": 1.0,
    "HEADING_USE_WEIGHT": 1.2,
    "TURN_WHILE_MOVING_WEIGHT": 0.2,
    "DRIVE_HEADING_CHANGE_WEIGHT": 0.35,
    "TURN_COMMAND_WEIGHT": 0.08,
    "SPIN_IN_PLACE_WEIGHT": 1.8,
    "UNPRODUCTIVE_TURN_WEIGHT": 0.9,
    "TURN_BIAS_WEIGHT": 0.04,
    "HEADING_CORRECTION_WEIGHT": 1.4,
    "WRONG_TURN_WEIGHT": 0.9,
    "DIRECTIONAL_TURN_WEIGHT": 3.0,
    "ALIGNED_TURN_WEIGHT": 1.0,
    "STRAIGHT_DRIVE_REWARD_WEIGHT": 1.1,
    "WALL_COLLISION_PENALTY": 250.0,
    "ANGULAR_PENALTY_NEAR": 0.6,
    "ANGULAR_PENALTY_FAR": 0.03,
    "TIME_PENALTY": 0.10,
    "GOAL_REWARD": 200.0,
    "SMOOTHNESS_WEIGHT": 0.14,
    "EFFICIENCY_WEIGHT": 0.2,
    "TIME_EFFICIENCY_WEIGHT": 100.0,
    "TARGET_HEADING_APPROACH_WEIGHT": 2.5,
    "TARGET_HEADING_FINAL_WEIGHT": 8.0,
    "TARGET_HEADING_PROGRESS_WEIGHT": 6.0,
    "TARGET_HEADING_WRONG_FINISH_PENALTY": 4.0,
    "HARD_COLLISION_PENALTY": 220.0,
    "HARD_CONTACT_PROGRESS_PENALTY_WEIGHT": 18.0,
    "HARD_ESCAPE_PROGRESS_WEIGHT": 28.0,
    "STUCK_ESCAPE_PROGRESS_WEIGHT": 45.0,
    "STUCK_REVERSE_ESCAPE_WEIGHT": 28.0,
    "STUCK_PUSH_PENALTY": 36.0,
    "HARD_CONTACT_PUSH_PENALTY": 18.0,
    "HARD_PROXIMITY_WEIGHT": 0.18,
    "BLOCKED_ROUTE_DRIVE_WEIGHT": 8.0,
    "BLOCKED_ROUTE_DETOUR_PROGRESS_WEIGHT": 2.5,
    "BLOCKED_ROUTE_LATERAL_ESCAPE_WEIGHT": 8.0,
    "BLOCKED_ROUTE_RISK_PENALTY_WEIGHT": 3.0,
    "BLOCKED_ROUTE_RISK_REDUCTION_WEIGHT": 18.0,
    "BLOCKED_ROUTE_CLOSING_WEIGHT": 3.0,
    "BLOCKED_ROUTE_CLEAR_REWARD": 45.0,
    "BLOCKED_ROUTE_TARGET_BLEND_BASE": 0.60,
    "BLOCKED_ROUTE_TARGET_BLEND_RISK": 0.35,
    "ROUTE_SUBGOAL_PROGRESS_WEIGHT": 3.0,
    "WALL_PROXIMITY_WEIGHT": 0.10,
    "SOFT_CONTACT_PENALTY": 85.0,
    "SOFT_PROXIMITY_WEIGHT": 0.75,
    "SOFT_ROUTE_DRIVE_WEIGHT": 8.0,
    "SOFT_ROUTE_TARGET_BLEND": 0.35,
    "SOFT_ROUTE_TARGET_BLEND_RISK": 0.25,
    "SOFT_ROUTE_LATERAL_ESCAPE_WEIGHT": 4.5,
}


TUNE_RANGES = {
    "PROGRESS_WEIGHT": (3.0, 8.0),
    "FACING_ALIGNMENT_WEIGHT": (0.4, 2.5),
    "HEADING_USE_WEIGHT": (0.2, 2.5),
    "TURN_WHILE_MOVING_WEIGHT": (0.05, 0.9),
    "DRIVE_HEADING_CHANGE_WEIGHT": (0.05, 1.2),
    "SPIN_IN_PLACE_WEIGHT": (0.5, 4.0),
    "UNPRODUCTIVE_TURN_WEIGHT": (0.2, 2.5),
    "HEADING_CORRECTION_WEIGHT": (0.3, 2.8),
    "WRONG_TURN_WEIGHT": (0.2, 2.5),
    "DIRECTIONAL_TURN_WEIGHT": (1.0, 6.0),
    "ALIGNED_TURN_WEIGHT": (0.2, 2.5),
    "STRAIGHT_DRIVE_REWARD_WEIGHT": (0.2, 2.5),
    "WALL_COLLISION_PENALTY": (150.0, 700.0),
    "ANGULAR_PENALTY_NEAR": (0.2, 1.6),
    "ANGULAR_PENALTY_FAR": (0.005, 0.12),
    "TIME_PENALTY": (0.03, 0.30),
    "GOAL_REWARD": (120.0, 360.0),
    "SMOOTHNESS_WEIGHT": (0.03, 0.45),
    "EFFICIENCY_WEIGHT": (0.05, 0.7),
    "TIME_EFFICIENCY_WEIGHT": (40.0, 220.0),
    "TARGET_HEADING_APPROACH_WEIGHT": (0.5, 8.0),
    "TARGET_HEADING_FINAL_WEIGHT": (2.0, 24.0),
    "TARGET_HEADING_PROGRESS_WEIGHT": (1.0, 18.0),
    "TARGET_HEADING_WRONG_FINISH_PENALTY": (0.5, 12.0),
    "HARD_COLLISION_PENALTY": (150.0, 750.0),
    "HARD_CONTACT_PROGRESS_PENALTY_WEIGHT": (6.0, 60.0),
    "HARD_ESCAPE_PROGRESS_WEIGHT": (8.0, 70.0),
    "STUCK_ESCAPE_PROGRESS_WEIGHT": (12.0, 100.0),
    "STUCK_REVERSE_ESCAPE_WEIGHT": (8.0, 80.0),
    "STUCK_PUSH_PENALTY": (12.0, 90.0),
    "HARD_CONTACT_PUSH_PENALTY": (5.0, 45.0),
    "HARD_PROXIMITY_WEIGHT": (0.05, 0.6),
    "BLOCKED_ROUTE_DRIVE_WEIGHT": (3.0, 22.0),
    "BLOCKED_ROUTE_DETOUR_PROGRESS_WEIGHT": (0.8, 7.0),
    "BLOCKED_ROUTE_LATERAL_ESCAPE_WEIGHT": (2.0, 20.0),
    "BLOCKED_ROUTE_RISK_PENALTY_WEIGHT": (0.8, 12.0),
    "BLOCKED_ROUTE_RISK_REDUCTION_WEIGHT": (5.0, 60.0),
    "BLOCKED_ROUTE_CLOSING_WEIGHT": (0.8, 10.0),
    "BLOCKED_ROUTE_CLEAR_REWARD": (10.0, 120.0),
    "BLOCKED_ROUTE_TARGET_BLEND_BASE": (0.35, 0.80),
    "BLOCKED_ROUTE_TARGET_BLEND_RISK": (0.10, 0.50),
    "ROUTE_SUBGOAL_PROGRESS_WEIGHT": (0.8, 8.0),
    "WALL_PROXIMITY_WEIGHT": (0.03, 0.4),
    "SOFT_CONTACT_PENALTY": (60.0, 250.0),
    "SOFT_PROXIMITY_WEIGHT": (0.25, 2.5),
    "SOFT_ROUTE_DRIVE_WEIGHT": (3.0, 25.0),
    "SOFT_ROUTE_TARGET_BLEND": (0.15, 0.55),
    "SOFT_ROUTE_TARGET_BLEND_RISK": (0.05, 0.45),
    "SOFT_ROUTE_LATERAL_ESCAPE_WEIGHT": (1.5, 16.0),
}


def sample_config(rng, center=None, exploit=0.65):
    config = {}
    for name, (low, high) in TUNE_RANGES.items():
        if center and rng.random() < exploit:
            value = center[name] * math.exp(rng.uniform(math.log(0.75), math.log(1.35)))
            config[name] = min(high, max(low, value))
        else:
            config[name] = math.exp(rng.uniform(math.log(low), math.log(high)))
    return config


def env_with_rewards(config):
    child_env = os.environ.copy()
    for name, value in config.items():
        child_env[f"DDRL_{name}"] = f"{value:.12g}"
    child_env.setdefault("TMPDIR", str(Path.cwd() / ".sim-cache"))
    child_env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path.cwd() / ".sim-cache" / "torchinductor"))
    return child_env


def run_train(args, trial_dir, checkpoint, init_checkpoint, config, seed):
    log_path = trial_dir / "train.log"
    command = [
        sys.executable,
        "train_ppo.py",
        "--headless",
        "--timesteps",
        str(args.timesteps),
        "--seed",
        str(seed),
        "--pins",
        "--hard-obstacles",
        "--hard-collision-probability",
        "1.0",
        "--blocked-route-probability",
        str(args.blocked_route_probability),
        "--balanced-hard-route-probability",
        str(args.balanced_hard_route_probability),
        "--balanced-hard-focus-probability",
        str(args.balanced_hard_focus_probability),
        "--reverse-target-probability",
        str(args.reverse_target_probability),
        "--connected-probability",
        str(args.connected_probability),
        "--target-heading-probability",
        str(args.target_heading_probability),
        "--connected-tangent-heading-probability",
        str(args.connected_tangent_heading_probability),
        "--recovery-start-probability",
        str(args.recovery_start_probability),
        "--init-checkpoint",
        init_checkpoint,
        "--output",
        str(checkpoint),
        "--learning-rate",
        str(args.learning_rate),
        "--entropy-loss-scale",
        str(args.entropy_loss_scale),
        "--kl-threshold",
        str(args.kl_threshold),
        "--ratio-clip",
        str(args.ratio_clip),
    ]
    with log_path.open("w", encoding="utf-8") as log_file:
        subprocess.run(command, check=True, env=env_with_rewards(config), stdout=log_file, stderr=subprocess.STDOUT)


def run_eval(
    checkpoint,
    episodes,
    connected_probability,
    target_heading_probability,
    config,
    blocked_route_probability=0.0,
    balanced_hard_route_probability=0.0,
    balanced_hard_focus_probability=0.0,
    connected_tangent_heading_probability=None,
    recovery_start_probability=0.0,
):
    command = [
        sys.executable,
        "eval.py",
        "--checkpoint",
        str(checkpoint),
        "--episodes",
        str(episodes),
        "--no-rollout-samples",
        "--pins",
        "--hard-obstacles",
        "--hard-collision-probability",
        "1.0",
        "--connected-probability",
        str(connected_probability),
        "--target-heading-probability",
        str(target_heading_probability),
        "--connected-tangent-heading-probability",
        str(connected_tangent_heading_probability if connected_tangent_heading_probability is not None else target_heading_probability),
        "--recovery-start-probability",
        str(recovery_start_probability),
        "--blocked-route-probability",
        str(blocked_route_probability),
        "--balanced-hard-route-probability",
        str(balanced_hard_route_probability),
        "--balanced-hard-focus-probability",
        str(balanced_hard_focus_probability),
    ]
    result = subprocess.run(command, check=True, env=env_with_rewards(config), capture_output=True, text=True)
    return json.loads(result.stdout)


def per_segment(metrics, key):
    return float(metrics.get(key, 0.0)) / max(1, int(metrics.get("segments_reached", 0)))


def score_metrics(metrics, objective="balanced"):
    success_rate = float(metrics.get("success_rate", 0.0))
    hard_hits = per_segment(metrics, "hard_blocker_hits")
    wall_hits = per_segment(metrics, "wall_hits")
    soft_penalty = per_segment(metrics, "pin_penalty_total")
    time_ratio = float(metrics.get("avg_time_ratio") or 20.0)
    turn_fluidity = float(metrics.get("avg_action_delta") or 0.0)
    heading_change = float(metrics.get("avg_heading_change_drive_rate") or 0.0)
    target_heading_success = metrics.get("target_heading_success_rate")
    target_heading_bonus = 0.0 if target_heading_success is None else 160.0 * float(target_heading_success)
    target_heading_error = float(metrics.get("avg_target_heading_abs_error") or 0.0)

    if objective == "speed":
        return (
            1250.0 * success_rate
            + target_heading_bonus
            - 3.8 * hard_hits
            - 30.0 * wall_hits
            - 0.025 * soft_penalty
            - 60.0 * time_ratio
            - 25.0 * turn_fluidity
            - 10.0 * heading_change
            - 30.0 * target_heading_error
        )

    return (
        1000.0 * success_rate
        + target_heading_bonus
        - 3.5 * hard_hits
        - 25.0 * wall_hits
        - 0.03 * soft_penalty
        - 18.0 * time_ratio
        - 20.0 * turn_fluidity
        - 12.0 * heading_change
        - 30.0 * target_heading_error
    )


def candidate_passes_gate(candidate, baseline, args, candidate_balanced=None, baseline_balanced=None):
    success = float(candidate.get("success_rate", 0.0))
    baseline_success = float(baseline.get("success_rate", 0.0))
    if success < baseline_success - args.max_success_drop:
        return False, f"success {success:.3f} below gate {(baseline_success - args.max_success_drop):.3f}"

    heading_success = candidate.get("target_heading_success_rate")
    baseline_heading_success = baseline.get("target_heading_success_rate")
    if heading_success is not None and baseline_heading_success is not None:
        min_heading_success = float(baseline_heading_success) - args.max_heading_success_drop
        if float(heading_success) < min_heading_success:
            return False, f"heading success {float(heading_success):.3f} below gate {min_heading_success:.3f}"

    hard_hits = per_segment(candidate, "hard_blocker_hits")
    baseline_hard_hits = per_segment(baseline, "hard_blocker_hits")
    if hard_hits > baseline_hard_hits * (1.0 + args.max_hard_hit_increase):
        return False, f"hard/seg {hard_hits:.2f} above gate {baseline_hard_hits * (1.0 + args.max_hard_hit_increase):.2f}"

    soft_penalty = per_segment(candidate, "pin_penalty_total")
    baseline_soft_penalty = per_segment(baseline, "pin_penalty_total")
    if soft_penalty > baseline_soft_penalty * (1.0 + args.max_soft_penalty_increase):
        return False, f"soft/seg {soft_penalty:.1f} above gate {baseline_soft_penalty * (1.0 + args.max_soft_penalty_increase):.1f}"

    if candidate_balanced is not None and baseline_balanced is not None:
        balanced_success = float(candidate_balanced.get("success_rate", 0.0))
        baseline_balanced_success = float(baseline_balanced.get("success_rate", 0.0))
        min_balanced = baseline_balanced_success - args.max_balanced_success_drop
        if balanced_success < min_balanced:
            return False, f"balanced success {balanced_success:.3f} below gate {min_balanced:.3f}"
        if balanced_success < baseline_balanced_success + args.min_balanced_success_gain:
            return False, (
                f"balanced success {balanced_success:.3f} did not improve by "
                f"{args.min_balanced_success_gain:.3f}"
            )

    return True, "passed"


def write_json(path, data):
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, sort_keys=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--timesteps", type=int, default=250000)
    parser.add_argument("--eval-episodes", type=int, default=64)
    parser.add_argument("--balanced-eval-episodes", type=int, default=0)
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument("--baseline", default="runs/replay/latest.pt")
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--promote", action="store_true")
    parser.add_argument("--connected-probability", type=float, default=0.0)
    parser.add_argument("--target-heading-probability", type=float, default=0.0)
    parser.add_argument("--connected-tangent-heading-probability", type=float, default=None)
    parser.add_argument("--recovery-start-probability", type=float, default=0.0)
    parser.add_argument("--blocked-route-probability", type=float, default=0.45)
    parser.add_argument("--balanced-hard-route-probability", type=float, default=0.45)
    parser.add_argument("--balanced-hard-focus-probability", type=float, default=0.35)
    parser.add_argument("--reverse-target-probability", type=float, default=0.20)
    parser.add_argument("--learning-rate", type=float, default=5e-7)
    parser.add_argument("--entropy-loss-scale", type=float, default=0.0015)
    parser.add_argument("--kl-threshold", type=float, default=0.004)
    parser.add_argument("--ratio-clip", type=float, default=0.04)
    parser.add_argument("--objective", choices=("balanced", "speed"), default="balanced")
    parser.add_argument("--max-success-drop", type=float, default=0.025)
    parser.add_argument("--max-heading-success-drop", type=float, default=0.025)
    parser.add_argument("--max-hard-hit-increase", type=float, default=0.05)
    parser.add_argument("--max-soft-penalty-increase", type=float, default=0.05)
    parser.add_argument("--max-balanced-success-drop", type=float, default=0.0)
    parser.add_argument("--min-balanced-success-gain", type=float, default=0.0)
    parser.add_argument("--balanced-score-weight", type=float, default=0.5)
    args = parser.parse_args()
    if args.connected_tangent_heading_probability is None:
        args.connected_tangent_heading_probability = args.target_heading_probability

    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    root = Path(args.work_dir or f"runs/meta_reward_tune/{run_id}")
    root.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    baseline_config = dict(BASE_REWARDS)
    baseline_metrics = run_eval(
        args.baseline,
        args.eval_episodes,
        args.connected_probability,
        args.target_heading_probability,
        baseline_config,
        connected_tangent_heading_probability=args.connected_tangent_heading_probability,
        recovery_start_probability=args.recovery_start_probability,
        balanced_hard_focus_probability=args.balanced_hard_focus_probability,
    )
    baseline_score = score_metrics(baseline_metrics, args.objective)
    baseline_balanced_metrics = None
    if args.balanced_eval_episodes > 0:
        baseline_balanced_metrics = run_eval(
            args.baseline,
            args.balanced_eval_episodes,
            args.connected_probability,
            args.target_heading_probability,
            baseline_config,
            blocked_route_probability=1.0,
            balanced_hard_route_probability=1.0,
            balanced_hard_focus_probability=1.0,
            connected_tangent_heading_probability=args.connected_tangent_heading_probability,
            recovery_start_probability=args.recovery_start_probability,
        )
        baseline_score += args.balanced_score_weight * score_metrics(baseline_balanced_metrics, args.objective)
    best = {
        "trial": "baseline",
        "checkpoint": args.baseline,
        "score": baseline_score,
        "config": baseline_config,
        "metrics": baseline_metrics,
        "balanced_metrics": baseline_balanced_metrics,
    }
    write_json(root / "baseline.json", best)

    history_path = root / "history.jsonl"
    with history_path.open("a", encoding="utf-8") as history:
        history.write(json.dumps(best, sort_keys=True) + "\n")

    baseline_line = f"Baseline score={baseline_score:.3f} success={baseline_metrics['success_rate']:.3f}"
    if baseline_balanced_metrics is not None:
        baseline_line += f" balanced={baseline_balanced_metrics['success_rate']:.3f}"
    print(baseline_line)
    for trial in range(args.trials):
        trial_dir = root / f"trial_{trial:03d}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        config = sample_config(rng, center=best["config"] if trial > 0 else baseline_config)
        checkpoint = trial_dir / "candidate.pt"
        seed = args.seed + trial + 1

        record = {
            "trial": trial,
            "seed": seed,
            "checkpoint": str(checkpoint),
            "config": config,
        }
        write_json(trial_dir / "config.json", config)
        print(f"Trial {trial:03d}: training")
        try:
            run_train(args, trial_dir, checkpoint, args.baseline, config, seed)
            metrics = run_eval(
                checkpoint,
                args.eval_episodes,
                args.connected_probability,
                args.target_heading_probability,
                config,
                connected_tangent_heading_probability=args.connected_tangent_heading_probability,
                recovery_start_probability=args.recovery_start_probability,
                balanced_hard_focus_probability=args.balanced_hard_focus_probability,
            )
            score = score_metrics(metrics, args.objective)
            balanced_metrics = None
            if args.balanced_eval_episodes > 0:
                balanced_metrics = run_eval(
                    checkpoint,
                    args.balanced_eval_episodes,
                    args.connected_probability,
                    args.target_heading_probability,
                    config,
                    blocked_route_probability=1.0,
                    balanced_hard_route_probability=1.0,
                    balanced_hard_focus_probability=1.0,
                    connected_tangent_heading_probability=args.connected_tangent_heading_probability,
                    recovery_start_probability=args.recovery_start_probability,
                )
                score += args.balanced_score_weight * score_metrics(balanced_metrics, args.objective)
            passed_gate, gate_reason = candidate_passes_gate(
                metrics,
                baseline_metrics,
                args,
                candidate_balanced=balanced_metrics,
                baseline_balanced=baseline_balanced_metrics,
            )
            record.update({
                "score": score,
                "metrics": metrics,
                "balanced_metrics": balanced_metrics,
                "passed_gate": passed_gate,
                "gate_reason": gate_reason,
                "error": None,
            })
            trial_line = (
                f"Trial {trial:03d}: score={score:.3f} success={metrics['success_rate']:.3f} "
                f"hard/seg={per_segment(metrics, 'hard_blocker_hits'):.2f} "
                f"soft/seg={per_segment(metrics, 'pin_penalty_total'):.1f} "
                f"time={float(metrics.get('avg_time_ratio') or 0.0):.2f} "
                f"gate={'PASS' if passed_gate else 'FAIL'} ({gate_reason})"
            )
            if balanced_metrics is not None:
                trial_line += f" balanced={balanced_metrics['success_rate']:.3f}"
            print(trial_line)
            if passed_gate and score > best["score"]:
                best = {
                    "trial": trial,
                    "checkpoint": str(checkpoint),
                    "score": score,
                    "config": config,
                    "metrics": metrics,
                    "balanced_metrics": balanced_metrics,
                }
                write_json(root / "best.json", best)
                print(f"Trial {trial:03d}: new best")
        except Exception as exc:
            record.update({"score": None, "metrics": None, "error": str(exc)})
            print(f"Trial {trial:03d}: failed: {exc}")

        with history_path.open("a", encoding="utf-8") as history:
            history.write(json.dumps(record, sort_keys=True) + "\n")

    write_json(root / "best.json", best)
    print(f"Best score={best['score']:.3f} checkpoint={best['checkpoint']}")
    if args.promote and best["trial"] != "baseline":
        backup = args.baseline + ".before_meta_reward_tune"
        shutil.copy2(args.baseline, backup)
        shutil.copy2(best["checkpoint"], args.baseline)
        print(f"Promoted best checkpoint to {args.baseline}")
        print(f"Backup: {backup}")
    elif args.promote:
        print("Baseline stayed best; nothing promoted.")
    else:
        print("Not promoted. Inspect best.json, then re-run with --promote if you want it active.")


if __name__ == "__main__":
    main()
