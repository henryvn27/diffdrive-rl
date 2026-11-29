#!/usr/bin/env python3

import os
import sys


def relaunch_in_project_env():
    env_python = os.path.expanduser("~/skrl-env/bin/python")
    if sys.executable == env_python or not os.path.exists(env_python):
        return
    os.execv(env_python, [env_python, *sys.argv])


relaunch_in_project_env()

from train_ppo import main


DEFAULT_CHECKPOINT = "runs/replay/latest.pt"
DEFAULT_TIMESTEPS = "1000000"


def run_staged_curriculum(args):
    staged_args = [arg for arg in args if arg != "--staged"]
    os.execv(sys.executable, [sys.executable, "staged_obstacle_train.py", *staged_args])


def has_flag(args, name):
    return name in args or any(arg.startswith(name + "=") for arg in args)


def consume_value_flag(args, name):
    normalized = []
    consumed_value = None
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == name:
            if index + 1 >= len(args):
                raise SystemExit(f"{name} requires a value")
            consumed_value = args[index + 1]
            index += 2
        elif arg.startswith(name + "="):
            consumed_value = arg.split("=", 1)[1]
            index += 1
        else:
            normalized.append(arg)
            index += 1
    return normalized, consumed_value


def normalized_args(args):
    args = list(args)
    human = "--human" in args
    if human:
        args.remove("--human")
    elif "--headless" not in args:
        args.append("--headless")

    args, parameters = consume_value_flag(args, "--parameters")
    if parameters is not None:
        if has_flag(args, "--timesteps"):
            raise SystemExit("Use either --parameters or --timesteps, not both")
        args.extend(["--timesteps", parameters])
    elif not has_flag(args, "--timesteps"):
        args.extend(["--timesteps", DEFAULT_TIMESTEPS])

    if not has_flag(args, "--init-checkpoint"):
        args.extend(["--init-checkpoint", DEFAULT_CHECKPOINT])
    if not has_flag(args, "--output"):
        args.extend(["--output", DEFAULT_CHECKPOINT])

    return args


if __name__ == "__main__":
    if "--help" in sys.argv or "-h" in sys.argv:
        print("train.py wrapper options:")
        print("  --human                 Show the training window instead of training headlessly")
        print("  --parameters COUNT      Training timesteps; defaults to 1000000")
        print("  --staged                Run the staged model-fix curriculum")
        print()
    if "--staged" in sys.argv[1:]:
        run_staged_curriculum(sys.argv[1:])
    sys.argv = [sys.argv[0], *normalized_args(sys.argv[1:])]
    main()
