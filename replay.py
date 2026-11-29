#!/usr/bin/env python3

import os
import sys


def relaunch_in_project_env():
    env_python = os.path.expanduser("~/skrl-env/bin/python")
    if sys.executable == env_python or not os.path.exists(env_python):
        return
    os.execv(env_python, [env_python, *sys.argv])


relaunch_in_project_env()

from replay_app import main


if __name__ == "__main__":
    main()
