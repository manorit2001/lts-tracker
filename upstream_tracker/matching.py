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

import json

import pandas as pd
from rapidfuzz import fuzz, process, utils
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

from .utils import load_local_config

_upstream_commits_list = ()
ADVISORY_SCHEMA = 3
HEADLINE_PREFIXES = tuple(
    getattr(load_local_config(), "HEADLINE_PREFIXES", ("UPSTREAM:", "FROMLIST:", "PENDING:"))
)
CANDIDATE_FIELDS = (
    "upstream closest headline", "upstream closest sha", "headline similarity",
    "upstream diff similarity", "upstream embedding cosine",
    "advisory_headline_candidates", "advisory_bm25_candidates", "advisory_embedding_candidates",
)


def initialize_matching_worker(upstream_commits):
    global _upstream_commits_list
    _upstream_commits_list = upstream_commits


def find_headline_matches(df, git, forked_branch, upstream_branch):
    df = df.drop(columns="score", errors="ignore").copy()
    for column in ("headline similarity", "upstream closest headline", "upstream closest sha"):
        df[column] = pd.Series(index=df.index, dtype=object)
    df["advisory_headline_candidates"] = ""
    targets = df[df["status"] == "+"]
    if targets.empty:
        return df
    merge_base = git.merge_base(forked_branch, upstream_branch)
    documents = [line.split(" ", 1) for line in
                 git.log("--format=%H %s", f"{merge_base}..{upstream_branch}").splitlines()]
    if not documents:
        return df
    normalized = tuple(strip_tracker_prefix(headline) for _, headline in documents)
    arguments = list(dict.fromkeys(targets["headline"].map(strip_tracker_prefix)))
    print("Shortlisting upstream headlines")
    with Pool(cpu_count(), initializer=initialize_matching_worker, initargs=(normalized,)) as pool:
        matches = dict(tqdm(pool.imap(partial_match, arguments), total=len(arguments)))
    for index, row in targets.iterrows():
        candidates = [
            {"sha": documents[position][0], "headline": documents[position][1],
             "headline_similarity": score}
            for _, score, position in matches[strip_tracker_prefix(row["headline"])]
        ]
        if candidates and candidates[0]["headline_similarity"] == 100:
            best = candidates[0]
            df.at[index, "status"] = "Headline match"
            df.at[index, "headline similarity"] = 100.0
            df.at[index, "upstream closest headline"] = best["headline"]
            df.at[index, "upstream closest sha"] = best["sha"]
        else:
            df.at[index, "advisory_headline_candidates"] = json.dumps(candidates, ensure_ascii=True)
    return df


def partial_match(x):
    """Match one normalized headline in the initialized worker process."""
    return (
        x,
        process.extract(
            x, _upstream_commits_list, scorer=fuzz.ratio, processor=utils.default_process, limit=5
        ),
    )


def headline_similarity(left, right):
    return fuzz.ratio(utils.default_process(strip_tracker_prefix(left)),
                      utils.default_process(strip_tracker_prefix(right)))


def strip_tracker_prefix(x):
    if any(x.startswith(prefix + " ") for prefix in HEADLINE_PREFIXES):
        return x.split(":", 1)[1]
    return x
