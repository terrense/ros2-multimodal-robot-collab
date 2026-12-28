"""Create a new, shallow checkout of the public RUA policy and tests."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

REMOTE = "https://github.com/terrense/ros2-multimodal-robot-collab.git"
PATHS = (
    "/.gitattributes",
    "/.gitignore",
    "/LICENSE",
    "/README.md",
    "/pytest.ini",
    "/requirements-dev.txt",
    "/agent_harness/",
    "/skills/",
    "/training/__init__.py",
    "/training/counterfactual.py",
    "/docs/REPOSITORY_MAP.md",
    "/scripts/checkout_rua_core.py",
    "/tests/test_agent_loop.py",
    "/tests/test_harness_dryrun_golden.py",
)


def checkout(target: Path, ref: str) -> str:
    """Touch only a newly created directory. Never alter an existing worktree."""
    if not ref or ref.startswith("-") or any(ch.isspace() for ch in ref) or ":" in ref:
        raise ValueError("Use a branch name or a full commit ID")
    if os.path.lexists(target):
        raise FileExistsError(f"Choose a new directory, already exists: {target}")
    # Ignore inherited repository selection variables from Git hooks or IDEs.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    target.mkdir(parents=True, exist_ok=False)

    def git(*args: str, data: str | None = None) -> str:
        result = subprocess.run(
            ["git", *args],
            cwd=target,
            env=env,
            text=True,
            input=data,
            stdout=subprocess.PIPE,
            check=True,
        )
        return result.stdout.strip()

    git("init", "--quiet")
    git("remote", "add", "origin", REMOTE)
    git("config", "--local", "remote.origin.promisor", "true")
    git("config", "--local", "remote.origin.partialclonefilter", "blob:none")
    git("fetch", "--depth=1", "--no-tags", "--filter=blob:none", "origin", ref)
    commit = git("rev-parse", "--verify", "FETCH_HEAD^{commit}")
    git("sparse-checkout", "set", "--no-cone", "--stdin", data="\n".join(PATHS) + "\n")
    git("switch", "--detach", commit)
    for name in ("agent_harness/manipulation/episode.py", "training/counterfactual.py"):
        if not (target / name).is_file():
            raise RuntimeError(f"RUA core file missing at {commit}: {name}")
    return commit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="new checkout directory")
    parser.add_argument("--ref", required=True, help="remote branch name or full commit ID")
    args = parser.parse_args()
    try:
        commit = checkout(args.target.expanduser().absolute(), args.ref)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Checkout stopped. No automatic cleanup. {exc}\n")
    print(f"RUA core {commit}  {args.target}")


if __name__ == "__main__":
    main()
