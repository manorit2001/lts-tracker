# SPDX-License-Identifier: GPL-2.0-only
#
# Copyright (C) 2026 Texas Instruments Incorporated - https://www.ti.com/
# Author: Manorit Chawdhry
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License version 2 as
# published by the Free Software Foundation.
#
# This program is distributed WITHOUT ANY WARRANTY; without even the
# implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# See the GNU General Public License in LICENSE for more details.

import re
import sys
from multiprocessing import Pool, cpu_count

import pandas as pd
from git import GitCommandError, Repo
from tqdm import tqdm

from . import archives

_worker_git = None


def initialize_git_worker(repo_path):
    global _worker_git
    _worker_git = Repo(repo_path).git


def update_list_of_author_worker(commit):
    return update_list_of_author(commit, _worker_git)


def update_list_of_author(commit, git):
    author = git.log(commit, "-1", "--format=%an")
    signoff = None

    try:
        signoff = re.findall("Signed-off-by: (.*) <.*>", git.show(commit))[-1]
    except IndexError:
        print(
            f"Warning: No sign-off found in commit {commit}, using author as owner",
            file=sys.stderr,
        )

        # The author usually is the person who has signed off on the patch
        # even if not explicitly mentioned so they'd be the owner for it,
        # make it default if sign off is not found
        signoff = author

    return (author, signoff)


def check_upstream_in_tag(df, tag, git, upstream_branch, forked_branch):
    """
    Verify if upstreamed commits are present in the specified tag.
    Updates status to "Upstream not in <tag>" for commits not in tag.
    """
    if not tag:
        print("No tag specified, skipping tag verification")
        return df

    tag_describe = git.describe(tag, always=True)
    print(f"Checking if upstreamed commits are in tag: {tag_describe}")

    # Run git cherry with tag to check which forked commits are in the tag
    df_tag = git_cherry_to_pandas(tag, forked_branch, git)
    df = df.merge(df_tag[["sha", "status"]], on="sha", suffixes=("", "_tag"))

    # Get all commits reachable from tag (for headline/SHA verification)
    tag_commits = set(git.rev_list(tag).split("\n"))

    # 1. Git cherry "-" commits: use status_tag to determine if in tag
    mask_upstreamed_not_in_tag = (df["status"] == "-") & (df["status_tag"] == "+")
    df.loc[mask_upstreamed_not_in_tag, "status"] = f"Upstream not in {tag_describe}"

    # 2. Headline matches: check if upstream closest sha is in tag
    headline_mask = df["status"] == "Headline match"
    for idx in df[headline_mask].index:
        upstream_sha_short = df.loc[idx, "upstream closest sha"]
        if pd.notna(upstream_sha_short):
            try:
                full_sha = git.rev_parse(upstream_sha_short.strip()).strip()
                if full_sha not in tag_commits:
                    df.loc[idx, "status"] = f"Upstream not in {tag_describe}"
            except Exception:
                pass  # Keep as Headline match if SHA can't be resolved

    # 3. SHA extraction matches (40-char status): check if that sha is in tag
    sha_mask = df["status"].astype("string").str.len() == 40
    for idx in df[sha_mask].index:
        upstream_sha = df.loc[idx, "status"]
        if upstream_sha not in tag_commits:
            df.loc[idx, "status"] = f"Upstream not in {tag_describe}"

    # Cleanup helper column
    df.drop(columns=["status_tag"], inplace=True)

    # Print count of commits not in tag
    not_in_tag_count = df["status"].astype("string").str.startswith("Upstream not in").sum()
    print(f"Found {not_in_tag_count} commits upstream but not in {tag_describe}")

    return df


def git_cherry_to_pandas(upstream_branch, forked_branch, git):
    print("Running Git cherry")
    lines = git.cherry(upstream_branch, forked_branch, "-v").split("\n")

    status = []
    sha = []
    headline = []

    print("Processing Git cherry")
    for i in tqdm(lines):
        # Skip empty lines
        if len(i) == 0:
            continue

        x = i.split(" ")

        status += [x[0]]
        sha += [x[1]]
        headline += [" ".join(x[2:])]

    return pd.DataFrame({"status": status, "sha": sha, "headline": headline})


def extract_downstream_metadata(df, git, upstream_branch):
    """Use explicit upstream references and developer-supplied posting links first."""
    if df.empty:
        return df
    prefixed = df["headline"].str.startswith(("UPSTREAM:", "FROMLIST:"), na=False)
    targets = df[df["status"].eq("+") | prefixed]
    if targets.empty:
        return df
    arguments = ((idx, row["sha"], bool(prefixed.at[idx]), upstream_branch)
                 for idx, row in targets.iterrows())
    with Pool(min(cpu_count(), len(targets)), initializer=initialize_git_worker,
              initargs=(git.working_dir,)) as pool:
        for idx, updates in tqdm(pool.imap_unordered(extract_downstream_metadata_worker, arguments),
                                 total=len(targets), desc="Downstream metadata"):
            for column, value in updates.items():
                existing = df.at[idx, column] if column in df.columns else None
                if column.endswith("_link") and isinstance(existing, str) and existing.strip():
                    continue
                df.at[idx, column] = value
    return df


def extract_downstream_metadata_worker(arguments):
    assert _worker_git is not None
    idx, sha, prefixed, upstream_branch = arguments
    updates = {}
    try:
        body = _worker_git.show(sha, "--no-patch", "--format=%B")
    except GitCommandError as error:
        print(f"Warning: Failed to read commit {sha}: {error}", file=sys.stderr)
        return idx, updates

    if prefixed:
        trailers = re.findall(r"(?im)^[ \t]*Link:[ \t]*(.*)$", body)
        references = "\n".join(trailers) if trailers else body
        for source, internal in (("lore", False), ("internal_lore", True)):
            links = archives.posting_urls(references, internal=internal)
            if links:
                normalize = archives._internal_report_link if internal else archives._public_report_link
                updates[f"{source}_link"] = normalize(links[0][0])

    match = re.search(r"upstream ([a-f0-9]{40}) commit|commit ([a-f0-9]{40}) upstream", body, re.IGNORECASE)
    if match:
        upstream_sha = (match[1] or match[2]).lower()
        try:
            column = "status" if _worker_git.merge_base(upstream_sha, upstream_branch).strip() == upstream_sha else "backport sha"
        except Exception as error:
            print(f"Warning: Failed to check upstream SHA {upstream_sha} for commit {sha}: {error}", file=sys.stderr)
            column = "backport sha"
        updates[column] = upstream_sha
    return idx, updates
