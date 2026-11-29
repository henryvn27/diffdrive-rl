import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


DEFAULT_EVAL_ARGS = [
    "--pins",
    "--hard-obstacles",
    "--hard-collision-probability",
    "1.0",
    "--connected-probability",
    "0.8",
    "--connected-min-segments",
    "2",
    "--connected-max-segments",
    "5",
    "--target-heading-probability",
    "0.45",
    "--connected-tangent-heading-probability",
    "0.85",
    "--blocked-route-probability",
    "0.45",
    "--balanced-hard-route-probability",
    "0.45",
    "--balanced-hard-focus-probability",
    "0.35",
    "--recovery-start-probability",
    "0.2",
]

MAX_HARD_HITS_PER_SEGMENT = 120.0
MAX_HARD_CONTACT_STEP_RATE = 0.18
MAX_CONSECUTIVE_HARD_CONTACT_STEPS = 90


def run_eval(checkpoint, episodes, extra_args):
    command = [
        sys.executable,
        "eval.py",
        "--checkpoint",
        str(checkpoint),
        "--episodes",
        str(episodes),
        "--failure-samples",
        "3",
        "--no-rollout-samples",
        *extra_args,
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def rate(metrics, key):
    value = metrics.get(key)
    return 0.0 if value is None else float(value)


def per_segment(metrics, key):
    return float(metrics.get(key, 0.0)) / max(1, int(metrics.get("segments_reached", 0)))


def promotion_decision(baseline, candidate):
    base_success = rate(baseline, "success_rate")
    cand_success = rate(candidate, "success_rate")
    base_heading = rate(baseline, "target_heading_success_rate")
    cand_heading = rate(candidate, "target_heading_success_rate")
    base_hard_hits = per_segment(baseline, "hard_blocker_hits")
    cand_hard_hits = per_segment(candidate, "hard_blocker_hits")
    cand_hard_contact_step_rate = rate(candidate, "hard_contact_step_rate")
    cand_max_consecutive_hard_contact = rate(candidate, "max_consecutive_hard_contact_steps")
    base_soft_penalty = per_segment(baseline, "pin_penalty_total")
    cand_soft_penalty = per_segment(candidate, "pin_penalty_total")
    base_soft_excess = rate(baseline, "soft_route_excess_detour_penalty_total")
    cand_soft_excess = rate(candidate, "soft_route_excess_detour_penalty_total")
    base_action_delta = rate(baseline, "avg_action_delta")
    cand_action_delta = rate(candidate, "avg_action_delta")
    base_time = rate(baseline, "avg_seconds_per_segment")
    cand_time = rate(candidate, "avg_seconds_per_segment")
    base_path = rate(baseline, "avg_path_efficiency")
    cand_path = rate(candidate, "avg_path_efficiency")

    checks = {
        "success_not_worse": cand_success >= base_success,
        "heading_not_worse": cand_heading >= base_heading,
        "hard_hits_not_worse": cand_hard_hits <= base_hard_hits * 1.05,
        "hard_hits_absolute_ok": cand_hard_hits <= MAX_HARD_HITS_PER_SEGMENT,
        "hard_contact_step_rate_ok": cand_hard_contact_step_rate <= MAX_HARD_CONTACT_STEP_RATE,
        "max_consecutive_hard_contact_ok": cand_max_consecutive_hard_contact <= MAX_CONSECUTIVE_HARD_CONTACT_STEPS,
        "soft_penalty_not_worse": cand_soft_penalty <= base_soft_penalty * 1.10,
        "soft_detour_excess_not_worse": cand_soft_excess <= base_soft_excess * 1.10 + 1.0,
        "smoothness_not_worse": cand_action_delta <= base_action_delta * 1.10,
        "time_not_worse": cand_time <= base_time * 1.10,
        "path_efficiency_not_worse": cand_path <= base_path * 1.10,
    }

    improved = (
        cand_success > base_success
        or cand_heading > base_heading
        or cand_hard_hits < base_hard_hits * 0.90
    )
    should_promote = all(checks.values()) and improved
    return should_promote, checks


def compare_value(baseline, candidate, key, lower_is_better=False):
    base_value = rate(baseline, key)
    cand_value = rate(candidate, key)
    delta = cand_value - base_value
    if lower_is_better:
        improved = cand_value < base_value
    else:
        improved = cand_value > base_value
    return {
        "baseline": base_value,
        "candidate": cand_value,
        "delta": delta,
        "improved": improved,
    }


def compare_per_segment(baseline, candidate, key, lower_is_better=True):
    base_value = per_segment(baseline, key)
    cand_value = per_segment(candidate, key)
    delta = cand_value - base_value
    if lower_is_better:
        improved = cand_value < base_value
    else:
        improved = cand_value > base_value
    return {
        "baseline": base_value,
        "candidate": cand_value,
        "delta": delta,
        "improved": improved,
    }


def comparison_metrics(baseline, candidate):
    return {
        "success_rate": compare_value(baseline, candidate, "success_rate"),
        "target_heading_success_rate": compare_value(baseline, candidate, "target_heading_success_rate"),
        "hard_hits_per_segment": compare_per_segment(baseline, candidate, "hard_blocker_hits"),
        "soft_penalty_per_segment": compare_per_segment(baseline, candidate, "pin_penalty_total"),
        "avg_soft_route_detour_extra": compare_value(
            baseline,
            candidate,
            "avg_soft_route_detour_extra",
            lower_is_better=True,
        ),
        "soft_route_budget_ok_rate": compare_value(baseline, candidate, "soft_route_budget_ok_rate"),
        "soft_route_excess_detour_penalty_total": compare_value(
            baseline,
            candidate,
            "soft_route_excess_detour_penalty_total",
            lower_is_better=True,
        ),
        "avg_seconds_per_segment": compare_value(baseline, candidate, "avg_seconds_per_segment", lower_is_better=True),
        "avg_path_efficiency": compare_value(baseline, candidate, "avg_path_efficiency", lower_is_better=True),
        "avg_action_delta": compare_value(baseline, candidate, "avg_action_delta", lower_is_better=True),
        "avg_heading_change_drive_rate": compare_value(
            baseline,
            candidate,
            "avg_heading_change_drive_rate",
            lower_is_better=True,
        ),
    }


def summary_metrics(metrics):
    return {
        "success_rate": metrics.get("success_rate"),
        "target_heading_success_rate": metrics.get("target_heading_success_rate"),
        "segments_reached": metrics.get("segments_reached"),
        "hard_hits_per_segment": per_segment(metrics, "hard_blocker_hits"),
        "hard_contact_step_rate": metrics.get("hard_contact_step_rate"),
        "max_consecutive_hard_contact_steps": metrics.get("max_consecutive_hard_contact_steps"),
        "soft_penalty_per_segment": per_segment(metrics, "pin_penalty_total"),
        "avg_soft_route_detour_extra": metrics.get("avg_soft_route_detour_extra"),
        "soft_route_budget_ok_rate": metrics.get("soft_route_budget_ok_rate"),
        "soft_route_excess_detour_penalty_total": metrics.get("soft_route_excess_detour_penalty_total"),
        "avg_seconds_per_segment": metrics.get("avg_seconds_per_segment"),
        "avg_path_efficiency": metrics.get("avg_path_efficiency"),
        "avg_action_delta": metrics.get("avg_action_delta"),
        "avg_heading_change_drive_rate": metrics.get("avg_heading_change_drive_rate"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="runs/replay/latest.pt")
    parser.add_argument("--candidate", default="runs/replay/heading_waypoint_candidate.pt")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--promote", action="store_true", help="Copy candidate over baseline only if the gate passes")
    parser.add_argument("--output", default=None, help="Optional JSON report path")
    args = parser.parse_args()

    baseline = run_eval(args.baseline, args.episodes, DEFAULT_EVAL_ARGS)
    candidate = run_eval(args.candidate, args.episodes, DEFAULT_EVAL_ARGS)
    should_promote, checks = promotion_decision(baseline, candidate)

    report = {
        "baseline": args.baseline,
        "candidate": args.candidate,
        "episodes": args.episodes,
        "should_promote": should_promote,
        "checks": checks,
        "comparison": comparison_metrics(baseline, candidate),
        "baseline_metrics": summary_metrics(baseline),
        "candidate_metrics": summary_metrics(candidate),
    }

    if args.promote and should_promote:
        baseline_path = Path(args.baseline)
        tmp_path = baseline_path.with_suffix(baseline_path.suffix + ".tmp")
        shutil.copyfile(args.candidate, tmp_path)
        tmp_path.replace(baseline_path)
        report["promoted"] = True
    else:
        report["promoted"] = False

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    if not should_promote:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
