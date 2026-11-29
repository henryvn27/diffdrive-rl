import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime


DEFAULT_BASELINE = "runs/replay/latest.pt"
DEFAULT_CANDIDATE = "runs/replay/obstacle_aware_candidate.pt"


def run_command(args):
    subprocess.run(args, check=True)


def run_eval(checkpoint, episodes, connected_probability, symmetric_policy=False):
    eval_args = [
        sys.executable,
        "eval.py",
        "--checkpoint",
        checkpoint,
        "--episodes",
        str(episodes),
        "--no-rollout-samples",
        "--connected-probability",
        str(connected_probability),
    ]
    if symmetric_policy:
        eval_args.append("--symmetric-policy")
    result = subprocess.run(
        eval_args,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def metric_per_segment(metrics, key):
    return float(metrics.get(key, 0.0)) / max(1, int(metrics.get("segments_reached", 0)))


def candidate_passes(baseline, candidate, min_success_rate, max_time_ratio_regression):
    baseline_success = float(baseline["success_rate"])
    candidate_success = float(candidate["success_rate"])
    if candidate_success < min_success_rate:
        return False, f"success rate {candidate_success:.3f} is below {min_success_rate:.3f}"
    if candidate_success + 1e-9 < baseline_success - 0.05:
        return False, f"success dropped from {baseline_success:.3f} to {candidate_success:.3f}"

    baseline_time = float(baseline.get("avg_time_ratio") or 0.0)
    candidate_time = float(candidate.get("avg_time_ratio") or 0.0)
    if baseline_time > 0.0 and candidate_time > baseline_time * max_time_ratio_regression:
        return False, f"time ratio regressed from {baseline_time:.3f} to {candidate_time:.3f}"

    baseline_hard = metric_per_segment(baseline, "hard_blocker_hits")
    candidate_hard = metric_per_segment(candidate, "hard_blocker_hits")
    if candidate_hard > max(0.25, baseline_hard * 0.80):
        return False, f"hard hits per segment only changed from {baseline_hard:.3f} to {candidate_hard:.3f}"

    baseline_wall = metric_per_segment(baseline, "wall_hits")
    candidate_wall = metric_per_segment(candidate, "wall_hits")
    if candidate_wall > max(0.10, baseline_wall * 1.25):
        return False, f"wall hits per segment regressed from {baseline_wall:.3f} to {candidate_wall:.3f}"

    return True, "candidate met obstacle-aware gates"


def print_summary(label, metrics):
    hard_per_segment = metric_per_segment(metrics, "hard_blocker_hits")
    wall_per_segment = metric_per_segment(metrics, "wall_hits")
    object_summary = (
        f"objects={metrics.get('field_object_count', '?')}"
        f"({metrics.get('hard_object_count', '?')} hard/"
        f"{metrics.get('soft_object_count', '?')} soft)"
    )
    print(
        f"{label}: success={metrics['success_rate']:.3f} "
        f"{object_summary} "
        f"segments={metrics['segments_reached']} "
        f"avg_seconds_per_segment={metrics['avg_seconds_per_segment']:.3f} "
        f"hard_hits/segment={hard_per_segment:.3f} "
        f"wall_hits/segment={wall_per_segment:.3f} "
        f"turn={metrics.get('avg_turn_command', 0.0):.3f} "
        f"signed_turn={metrics.get('avg_signed_turn_command', 0.0):+.3f} "
        f"spin={metrics.get('avg_spin_in_place', 0.0):.3f} "
        f"bad_turn={metrics.get('avg_unproductive_turn', 0.0):.3f} "
        f"wrong_turn={metrics.get('avg_wrong_turn', 0.0):.3f} "
        f"dir_wrong={metrics.get('avg_directional_wrong_turn', 0.0):.3f} "
        f"aligned_turn={metrics.get('avg_aligned_turn', 0.0):.3f} "
        f"heading_fix={metrics.get('avg_heading_correction', 0.0):.3f} "
        f"pin_penalty={metrics['pin_penalty_total']:.1f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default=DEFAULT_BASELINE)
    parser.add_argument("--candidate", default=DEFAULT_CANDIDATE)
    parser.add_argument("--timesteps", type=int, default=250000)
    parser.add_argument("--seed", type=int, default=2030)
    parser.add_argument("--eval-episodes", type=int, default=64)
    parser.add_argument("--connected-probability", type=float, default=0.65)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--entropy-loss-scale", type=float, default=None)
    parser.add_argument("--symmetric-policy", action="store_true")
    parser.add_argument("--promote", action="store_true", help="Replace the baseline checkpoint if gates pass")
    parser.add_argument("--min-success-rate", type=float, default=0.90)
    parser.add_argument("--max-time-ratio-regression", type=float, default=1.15)
    parser.add_argument("--log-path", default=None)
    args = parser.parse_args()

    train_args = [
        sys.executable,
        "train_ppo.py",
        "--headless",
        "--profile",
        "obstacle_tune",
        "--timesteps",
        str(args.timesteps),
        "--seed",
        str(args.seed),
        "--init-checkpoint",
        args.baseline,
        "--output",
        args.candidate,
        "--connected-probability",
        str(args.connected_probability),
    ]
    if args.learning_rate is not None:
        train_args.extend(["--learning-rate", str(args.learning_rate)])
    if args.entropy_loss_scale is not None:
        train_args.extend(["--entropy-loss-scale", str(args.entropy_loss_scale)])
    if args.symmetric_policy:
        train_args.append("--symmetric-policy")
    run_command(train_args)

    baseline_metrics = run_eval(args.baseline, args.eval_episodes, args.connected_probability)
    candidate_metrics = run_eval(
        args.candidate,
        args.eval_episodes,
        args.connected_probability,
        symmetric_policy=args.symmetric_policy,
    )
    passed, reason = candidate_passes(
        baseline_metrics,
        candidate_metrics,
        args.min_success_rate,
        args.max_time_ratio_regression,
    )

    print()
    print("=" * 72)
    print("OBSTACLE TUNE RESULTS")
    print_summary("baseline ", baseline_metrics)
    print_summary("candidate", candidate_metrics)
    print(f"Gate: {'PASS' if passed else 'FAIL'} - {reason}")

    log_path = args.log_path
    if log_path is None:
        os.makedirs("runs/evals", exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        log_path = f"runs/evals/obstacle_tune_{timestamp}.json"
    with open(log_path, "w", encoding="utf-8") as log_file:
        json.dump(
            {
                "args": vars(args),
                "baseline": baseline_metrics,
                "candidate": candidate_metrics,
                "passed": passed,
                "reason": reason,
            },
            log_file,
            indent=2,
        )
    print(f"Log: {log_path}")

    if args.promote and passed:
        backup = args.baseline + ".before_obstacle_tune"
        if os.path.exists(args.baseline):
            shutil.copy2(args.baseline, backup)
        shutil.copy2(args.candidate, args.baseline)
        print(f"Promoted: {args.candidate} -> {args.baseline}")
        print(f"Backup: {backup}")
    elif args.promote:
        print("Not promoted.")
    else:
        print("Not promoted. Re-run with --promote after reviewing the candidate.")
    print("=" * 72)


if __name__ == "__main__":
    main()
