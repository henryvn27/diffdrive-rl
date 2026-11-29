import argparse
import json
import os
import subprocess
import sys
from datetime import datetime


STAGES = [
    {
        "name": "stage1_clean",
        "checkpoint": "runs/replay/curriculum_stage1_clean.pt",
        "profile": "stage1_clean",
        "timesteps": 250000,
        "eval_connected_probability": 0.0,
        "pins": False,
        "hard_obstacles": False,
        "min_success": 0.90,
        "max_abs_signed_turn": 0.06,
        "max_directional_wrong_turn": 0.02,
    },
    {
        "name": "stage2_light_obstacles",
        "checkpoint": "runs/replay/curriculum_stage2_light_obstacles.pt",
        "profile": "stage2_light_obstacles",
        "timesteps": 350000,
        "eval_connected_probability": 0.0,
        "pins": True,
        "hard_obstacles": False,
        "min_success": 0.88,
        "max_abs_signed_turn": 0.07,
        "max_directional_wrong_turn": 0.025,
    },
    {
        "name": "stage3_hard_warmup",
        "checkpoint": "runs/replay/curriculum_stage3_hard_warmup.pt",
        "profile": "stage3_hard_warmup",
        "timesteps": 250000,
        "eval_connected_probability": 0.0,
        "train_hard_collision_probability": 0.35,
        "eval_hard_collision_probability": 0.35,
        "pins": True,
        "hard_obstacles": True,
        "min_success": 0.82,
        "max_abs_signed_turn": 0.08,
        "max_directional_wrong_turn": 0.03,
        "max_hard_hits_per_episode": 40.0,
    },
    {
        "name": "stage3_full_obstacles",
        "checkpoint": "runs/replay/curriculum_stage3_full_obstacles.pt",
        "profile": "stage3_full_obstacles",
        "timesteps": 450000,
        "eval_connected_probability": 0.0,
        "train_hard_collision_probability": 1.0,
        "eval_hard_collision_probability": 1.0,
        "pins": True,
        "hard_obstacles": True,
        "min_success": 0.85,
        "max_abs_signed_turn": 0.08,
        "max_directional_wrong_turn": 0.03,
        "max_hard_hits_per_episode": 30.0,
    },
    {
        "name": "stage4_waypoints",
        "checkpoint": "runs/replay/curriculum_stage4_waypoints.pt",
        "profile": "stage4_waypoints",
        "timesteps": 500000,
        "eval_connected_probability": 0.65,
        "train_hard_collision_probability": 1.0,
        "eval_hard_collision_probability": 1.0,
        "pins": True,
        "hard_obstacles": True,
        "min_success": 0.85,
        "max_abs_signed_turn": 0.08,
        "max_directional_wrong_turn": 0.03,
    },
]


def run_command(args):
    subprocess.run(args, check=True)


def bool_flag(enabled, positive, negative):
    return positive if enabled else negative


def run_eval(stage, episodes):
    args = [
        sys.executable,
        "eval.py",
        "--checkpoint",
        stage["checkpoint"],
        "--episodes",
        str(episodes),
        "--connected-probability",
        str(stage["eval_connected_probability"]),
        bool_flag(stage["pins"], "--pins", "--no-pins"),
        bool_flag(stage["hard_obstacles"], "--hard-obstacles", "--no-hard-obstacles"),
        "--hard-collision-probability",
        str(stage.get("eval_hard_collision_probability", 1.0)),
    ]
    result = subprocess.run(args, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def check_gate(stage, metrics):
    success = float(metrics["success_rate"])
    signed_turn = abs(float(metrics.get("avg_signed_turn_command") or 0.0))
    directional_wrong = float(metrics.get("avg_directional_wrong_turn") or 0.0)
    hard_hits_per_episode = float(metrics.get("hard_blocker_hits") or 0.0) / max(1.0, float(metrics["episodes"]))

    if success < stage["min_success"]:
        return False, f"success {success:.3f} < {stage['min_success']:.3f}"
    if signed_turn > stage["max_abs_signed_turn"]:
        return False, f"signed-turn bias {signed_turn:.3f} > {stage['max_abs_signed_turn']:.3f}"
    if directional_wrong > stage["max_directional_wrong_turn"]:
        return False, f"directional wrong turn {directional_wrong:.3f} > {stage['max_directional_wrong_turn']:.3f}"
    max_hard_hits = stage.get("max_hard_hits_per_episode")
    if max_hard_hits is not None and hard_hits_per_episode > max_hard_hits:
        return False, f"hard hits/episode {hard_hits_per_episode:.1f} > {max_hard_hits:.1f}"
    return True, "passed"


def ensure_seed(args):
    seed_checkpoint = "runs/replay/balanced_direction_seed.pt"
    if os.path.exists(seed_checkpoint) and not args.rebuild_seed:
        return

    run_command(
        [
            sys.executable,
            "train_bc.py",
            "--samples",
            str(args.seed_samples),
            "--episodes",
            str(args.seed_episodes),
            "--max-steps",
            "120",
            "--epochs",
            str(args.seed_epochs),
            "--batch-size",
            "1024",
            "--lr",
            "3e-4",
            "--seed",
            str(args.seed),
            "--checkpoint",
            seed_checkpoint,
        ]
    )


def train_stage(stage, seed, timesteps_scale):
    timesteps = max(1, int(stage["timesteps"] * timesteps_scale))
    args = [
        sys.executable,
        "train_ppo.py",
        "--headless",
        "--profile",
        stage["profile"],
        "--timesteps",
        str(timesteps),
        "--seed",
        str(seed),
        bool_flag(stage["pins"], "--pins", "--no-pins"),
        bool_flag(stage["hard_obstacles"], "--hard-obstacles", "--no-hard-obstacles"),
        "--hard-collision-probability",
        str(stage.get("train_hard_collision_probability", 1.0)),
    ]
    run_command(args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-stage", default=STAGES[0]["name"], choices=[stage["name"] for stage in STAGES])
    parser.add_argument("--stop-stage", default=STAGES[-1]["name"], choices=[stage["name"] for stage in STAGES])
    parser.add_argument("--seed", type=int, default=2045)
    parser.add_argument("--eval-episodes", type=int, default=64)
    parser.add_argument("--timesteps-scale", type=float, default=1.0)
    parser.add_argument("--rebuild-seed", action="store_true")
    parser.add_argument("--seed-samples", type=int, default=70000)
    parser.add_argument("--seed-episodes", type=int, default=800)
    parser.add_argument("--seed-epochs", type=int, default=12)
    parser.add_argument("--log-path", default=None)
    args = parser.parse_args()

    start = [stage["name"] for stage in STAGES].index(args.start_stage)
    stop = [stage["name"] for stage in STAGES].index(args.stop_stage)
    selected_stages = STAGES[start:stop + 1]

    ensure_seed(args)

    results = []
    for offset, stage in enumerate(selected_stages):
        print()
        print("=" * 72)
        print(f"CURRICULUM {stage['name']}")
        print("=" * 72)
        train_stage(stage, args.seed + offset, args.timesteps_scale)
        metrics = run_eval(stage, args.eval_episodes)
        passed, reason = check_gate(stage, metrics)
        results.append({"stage": stage, "metrics": metrics, "passed": passed, "reason": reason})
        print(
            f"{stage['name']}: success={metrics['success_rate']:.3f} "
            f"signed_turn={metrics.get('avg_signed_turn_command', 0.0):+.3f} "
            f"dir_wrong={metrics.get('avg_directional_wrong_turn', 0.0):.3f} "
            f"hard_hits/ep={metrics.get('hard_blocker_hits', 0) / max(1, metrics.get('episodes', 1)):.1f} "
            f"seconds/segment={metrics.get('avg_seconds_per_segment', 0.0):.3f} "
            f"gate={'PASS' if passed else 'FAIL'} ({reason})"
        )
        if not passed:
            break

    log_path = args.log_path
    if log_path is None:
        os.makedirs("runs/evals", exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        log_path = f"runs/evals/curriculum_{timestamp}.json"
    with open(log_path, "w", encoding="utf-8") as log_file:
        json.dump({"args": vars(args), "results": results}, log_file, indent=2)
    print(f"Log: {log_path}")


if __name__ == "__main__":
    main()
