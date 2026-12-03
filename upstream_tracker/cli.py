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

from tqdm import tqdm
from git import Repo
from multiprocessing import Pool, cpu_count

from . import git_analysis
from . import matching
from . import bm25, patch_similarity
from . import embeddings
from . import classification
from . import archives, lore_citations, patch_series
from . import pass_summary
from .checkpoint import Checkpoint
from .utils import load_local_config, llm_config


git = None
upstream_branch = None
forked_branch = None
tag = None


def run_git_cherry(_df, config=None, checkpoint=None):
    df = git_analysis.git_cherry_to_pandas(upstream_branch, forked_branch, git)
    assert not df.duplicated(subset=["sha"]).any()
    return df


def run_headline_matching(df, config=None, checkpoint=None):
    df = matching.find_headline_matches(df, git, forked_branch, upstream_branch)
    assert not df.duplicated(subset=["sha"]).any()
    return df


def run_downstream_metadata(df, config=None, checkpoint=None):
    df = git_analysis.extract_downstream_metadata(df, git, upstream_branch)
    assert not df.duplicated(subset=["sha"]).any()
    return df


def run_tag_verification(df, config=None, checkpoint=None):
    return git_analysis.check_upstream_in_tag(df, tag, git, upstream_branch, forked_branch)


def run_advisory_candidates(df, config, checkpoint=None):
    df = bm25.add_candidates(df, git, forked_branch, upstream_branch)
    backend = getattr(config, "EMBEDDING_BACKEND", "local")
    if backend is not None:
        # Retain the edit-supported pool until both diff and embedding scoring finish.
        df = embeddings.add_reranking(
            df, git, backend, getattr(config, "SEND_PATCH_CONTENT_TO_EMBEDDING", False) is True
        )
    else:
        df["advisory_embedding_candidates"] = ""
    return df


def run_classification(df, config, checkpoint=None):
    number = next((n for n, name in checkpoint.passes.items() if name == "AI Classification"), None) if checkpoint else None
    return classification.classify_commits_with_ai(
        df, ".", classification.categories(config),
        resume=checkpoint is not None and checkpoint.partial is not None,
        save_progress=(lambda frame: checkpoint.save_partial(number, frame)) if checkpoint is not None else None,
    )


def run_author_extraction(df, config=None, checkpoint=None):
    author = []
    owner = []
    with Pool(
        cpu_count(),
        initializer=git_analysis.initialize_git_worker,
        initargs=(".",),
    ) as pool:
        for auth, own in tqdm(
            pool.imap(git_analysis.update_list_of_author_worker, df["sha"]),
            total=len(df["sha"]),
        ):
            author += [auth]
            owner += [own]

    df["author"] = author
    df["owner"] = owner

    return df


def run_public_b4(df, config=None, checkpoint=None):
    return archives.search_b4_for_patches(df)


def run_internal_b4(df, config=None, checkpoint=None):
    return archives.search_b4_for_patches(df, internal=True)


def run_lore_search(df, config=None, checkpoint=None):
    return archives.search_lore_for_patches(df, ".")


def run_internal_lore_search(df, config=None, checkpoint=None):
    return archives.search_internal_lore_for_patches(df, forked_branch)


def run_lore_citations(df, config=None, checkpoint=None):
    return lore_citations.search_lore_citations(df, ".")


PASSES = [
    ("Git Cherry", run_git_cherry),
    ("Downstream Metadata", run_downstream_metadata),
    ("Headline Matching", run_headline_matching),
    ("Tag Verification", run_tag_verification),
    ("Advisory Candidates", run_advisory_candidates),
    ("AI Classification", run_classification),
    ("Author Extraction", run_author_extraction),
    ("Public b4 Dig", run_public_b4),
    ("Internal b4 Dig", run_internal_b4),
    ("Lore Search", run_lore_search),
    ("Internal Lore Search", run_internal_lore_search),
    ("Lore Citation Verification", run_lore_citations),
]


def pass_names():
    return {number: name for number, (name, _) in enumerate(PASSES, 1)}


def checkpoint_settings(config, passes):
    names = pass_names()
    public = (archives.LORE_BASE, archives.LORE_SCOPE)
    internal = (archives.INTERNAL_LORE_BASE, archives.INTERNAL_LORE_SCOPE, archives.INTERNAL_LORE_LINK_BASE)
    llm = (llm_config.enabled, llm_config.base_url, llm_config.model)
    selected_names = {names[n] for n in passes}
    b4 = archives.b4_dig.B4_VERSION if selected_names & {"Public b4 Dig", "Internal b4 Dig"} and archives.b4_dig.available() else None
    lore = archives.lore_command() if selected_names & {"Lore Search", "Internal Lore Search", "Lore Citation Verification"} else None
    settings = {}
    for number, name in names.items():
        if number not in passes:
            continue
        if name == "Advisory Candidates":
            settings[number] = (patch_similarity.SCHEMA, embeddings.checkpoint_settings(config))
        elif name == "AI Classification":
            settings[number] = (llm, classification.categories(config))
        elif name == "Public b4 Dig":
            settings[number] = (*public, b4, patch_series.SERIES_SCHEMA)
        elif name == "Internal b4 Dig":
            settings[number] = (*internal, b4, patch_series.SERIES_SCHEMA)
        elif name == "Lore Search":
            settings[number] = (*public, lore, patch_series.SERIES_SCHEMA, archives.LORE_SEARCH_SCHEMA, patch_similarity.SCHEMA)
        elif name == "Internal Lore Search":
            settings[number] = (*internal, lore, archives.INTERNAL_LORE_PATCH_PREFIX, patch_series.SERIES_SCHEMA)
        elif name == "Lore Citation Verification":
            settings[number] = (*public, lore, lore_citations.LORE_CITATION_SCHEMA, patch_series.SERIES_SCHEMA)
        else:
            settings[number] = None
    return settings

def main(args):
    global git, upstream_branch, forked_branch, tag

    names = pass_names()
    numbers = {name: number for number, name in names.items()}
    config = load_local_config()
    llm_config.configure(config)
    skip = getattr(config, "SKIP_PASSES", ())
    if not isinstance(skip, (tuple, list, set)) or any(
        type(number) is not int or number == 1 or number not in names for number in skip
    ):
        raise SystemExit(f"config.py: SKIP_PASSES must be a list, tuple, or set of pass numbers from 2 to {len(PASSES)}; pass 1 is required.")
    if getattr(config, "EMBEDDING_BACKEND", "local") not in (None, "local", "remote"):
        raise SystemExit('config.py: EMBEDDING_BACKEND must be "local", "remote", or None.')

    upstream_branch = args.upstream_branch
    forked_branch = args.forked_branch
    tag = args.tag
    git = Repo(".").git

    advisory = numbers["Advisory Candidates"]
    ai = numbers["AI Classification"]
    authors = numbers["Author Extraction"]
    passes_to_run = [number for number in names if number not in skip]
    selected = {number: names[number] for number in passes_to_run}
    checkpoint = Checkpoint(
        git, (upstream_branch, forked_branch, tag), selected,
        checkpoint_settings(config, selected),
    )
    if args.reset_checkpoint is not None:
        try:
            checkpoint.reset(args.reset_checkpoint)
        except (OSError, ValueError) as error:
            raise SystemExit(f"Cannot reset checkpoint: {error}") from None
        position = f"after pass {args.reset_checkpoint}" if args.reset_checkpoint else "before pass 1"
        print(f"Checkpoint reset to {position}; use --resume to continue")
        return

    completed, df = checkpoint.load() if args.resume or args.status else (None, None)
    if args.status:
        if completed:
            print(f"Checkpoint: Pass {completed} ({names[completed]}) completed")
        elif completed == 0:
            print("Checkpoint: before pass 1")
        else:
            print("No matching checkpoint")
        if checkpoint.saved_passes:
            print("Saved passes: " + ", ".join(map(str, checkpoint.saved_passes)))
        if checkpoint.partial is not None:
            print(f"Partial checkpoint: Pass {checkpoint.partial['pass']} (resume continues saved batches)")
        return
    if args.resume:
        if completed:
            print(f"Resuming after pass {completed} ({names[completed]})")
        elif completed == 0:
            print("Resuming from pass 1")
        else:
            print("No matching checkpoint; starting from pass 1")
        if checkpoint.partial is not None:
            print(f"Continuing partial pass {checkpoint.partial['pass']} from saved batches")

    remaining = [number for number in passes_to_run if number > (completed or 0)]

    if completed and completed >= advisory and advisory in passes_to_run and checkpoint.candidate_schema != matching.ADVISORY_SCHEMA:
        print("Refreshing advisory candidates; keeping saved AI and archive results")
        before = pass_summary.snapshot(df)
        source_number = max((n for n in checkpoint.saved_passes if n < advisory), default=completed)
        source = checkpoint._frame(checkpoint.frames[str(source_number)]["frame"])
        updated = PASSES[advisory - 1][1](source.copy(), config, checkpoint)
        df = checkpoint.refresh_candidates(completed, updated, matching.CANDIDATE_FIELDS, matching.ADVISORY_SCHEMA, advisory)
        pass_summary.print_summary(before, df, names[advisory])

    print(f"Upstream branch: {git.describe(upstream_branch, always=True)}")
    print(f"Forked branch: {git.describe(forked_branch, always=True)}")
    if tag:
        print(f"Tag: {git.describe(tag, always=True)}")

    print(f"\nPasses to run: {', '.join(str(number) for number in remaining) or 'none'}")

    if ai in remaining and llm_config.enabled and all(classification.categories(config)):
        classification.preflight()

    for number, (_, run_pass) in enumerate(PASSES, 1):
        if number in remaining:
            print(f"\n=== Pass {number}: {names[number]} ===", flush=True)
            before = pass_summary.snapshot(df)
            df = run_pass(df, config, checkpoint)
            pass_summary.print_summary(before, df, names[number])
            if number == advisory:
                checkpoint.candidate_schema = matching.ADVISORY_SCHEMA
            checkpoint.save(number, df)
        if number == authors:
            # Archives and reports need final statuses even without author extraction.
            df["status"] = df["status"].replace({"-": "Upstreamed", "+": "Not Upstreamed"})

    print("\nOutput found in output.csv/output.xlsx now")
    df = archives.report_frame(df)
    df.to_csv("output.csv")
    df.to_excel("output.xlsx")
