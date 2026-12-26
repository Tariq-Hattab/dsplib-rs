"""
###########################################################################
Find the successful pull request run that tested the tree now on main.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import json
import os
import re
import subprocess


def api(path):
    """Read GitHub metadata without downloading files from the pull request."""
    result = subprocess.run(
        ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"],
        capture_output=True,
        check=True,
        timeout=15,
        encoding="utf-8",
    )
    return json.loads(result.stdout)


def matching_run(commit, tree):
    """Only the latest CI run for the merged pull request head can qualify."""
    for pr in api(f"commits/{commit}/pulls"):
        if (
            pr["merged_at"]
            and pr["base"]["ref"] == "main"
            and pr["merge_commit_sha"] == commit
        ):
            break
    else:
        return None

    head = pr["head"]["sha"]
    runs = api(
        f"actions/workflows/validate.yml/runs?event=pull_request&head_sha={head}&per_page=1"
    )["workflow_runs"]
    if not runs:
        return None
    run = runs[0]
    if (
        run["event"] != "pull_request"
        or run["path"] != ".github/workflows/validate.yml"
        or run["head_sha"] != head
        or run["status"] != "completed"
        or run["conclusion"] != "success"
    ):
        return None

    # A retry of failed jobs keeps the tree recorded by the first attempt.
    # A complete rerun can add another record. Every record must agree.
    result = api(f"actions/runs/{run['id']}/artifacts")
    records = result["artifacts"]
    if len(records) != result["total_count"]:
        return None
    prefix = f"pr-{pr['number']}-tree-"
    found = False
    for record in records:
        if not isinstance(record["name"], str):
            return None
        if not record["name"].startswith(prefix):
            continue
        if record["expired"] is not False or not re.fullmatch(
            rf"{prefix}{tree}-[1-9][0-9]*", record["name"]
        ):
            return None
        found = True
    return run["id"] if found else None


def main():
    """Run normal checks whenever GitHub cannot confirm the match."""
    tree = subprocess.check_output(
        ["git", "rev-parse", "HEAD^{tree}"], text=True
    ).strip()
    try:
        run = matching_run(os.environ["GITHUB_SHA"], tree)
    except (
        OSError,
        subprocess.SubprocessError,
        KeyError,
        TypeError,
        ValueError,
    ) as error:
        print(f"Could not verify pull request checks ({type(error).__name__}).")
        return
    if run:
        print(f"Pull request run {run} passed on tree {tree}.")
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            print("reused=true", file=output)
    else:
        print("No matching pull request run. Checking the push.")


if __name__ == "__main__":
    main()
