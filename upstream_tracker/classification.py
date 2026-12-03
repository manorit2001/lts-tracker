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
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from git import Repo
from tqdm import tqdm
from .utils import llm_config, llm_call

CLASSIFICATION_WORKERS = 8


def categories(config):
    configured = []
    for name in ("CLASSIFICATION_TYPES", "CLASSIFICATION_COMPONENTS"):
        options = getattr(config, name, {})
        if not isinstance(options, dict) or any(
            not isinstance(label, str) or not label or label.strip() != label or len(label.splitlines()) != 1
            or not isinstance(description, str) or not description.strip()
            for label, description in options.items()
        ) or len({label.casefold() for label in options}) != len(options):
            raise SystemExit(f"config.py: {name} must map unique labels to descriptions.")
        configured.append(options)
    return tuple(configured)


def preflight():
    print(f"Checking LLM connectivity using model: {llm_config.model}", flush=True)
    if not llm_call("Reply OK.", max_tokens=100, temperature=0,
                    timeout=120, min_interval=3.1, max_retries=1, caching=False):
        raise SystemExit("LLM preflight failed; check the configured endpoint, model and key.")


def classify_commits_with_ai(df, repo_path, categories, *, resume=False, save_progress=None):
    """
    Classify all 'Not Upstreamed' commits using AI.
    Adds 'type' and 'component' columns to the DataFrame.
    """
    if not resume:
        df["type"] = ""
        df["component"] = ""
    if not all(categories):
        print("AI classification skipped (no taxonomy configured)")
        return df
    if not llm_config.enabled:
        print("AI classification skipped (LLM settings not configured in config.py)")
        return df

    print(f"AI Classification enabled using model: {llm_config.model}")

    # Filter for "Not Upstreamed" commits (status "+" or "Upstream not in <tag>")
    not_upstreamed = df[
        (df["status"] == "+") | (df["status"].astype("string").str.startswith("Upstream not in"))
    ]

    if len(not_upstreamed) == 0:
        print("No commits to classify")
        return df

    print(f"Classifying {len(not_upstreamed)} commits with AI")

    pending = not_upstreamed[(not_upstreamed["type"] == "") | (not_upstreamed["component"] == "")]
    arguments = [(row["sha"], row["headline"]) for _, row in pending.iterrows()]
    with tqdm(total=len(not_upstreamed), initial=len(not_upstreamed) - len(pending), desc="AI Classification") as progress:
        batches = iter(range(0, len(arguments), 20))
        with ThreadPoolExecutor(max_workers=CLASSIFICATION_WORKERS) as executor:
            active = {}

            def submit():
                start = next(batches, None)
                if start is not None:
                    future = executor.submit(classify_batch, arguments[start:start + 20], Repo(repo_path).git, categories)
                    active[future] = start

            for _ in range(CLASSIFICATION_WORKERS):
                submit()
            while active:
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    start = active.pop(future)
                    results = future.result()
                    for idx, (commit_type, component) in zip(pending.index[start:start + 20], results):
                        df.loc[idx, "type"] = commit_type
                        df.loc[idx, "component"] = component
                    if save_progress is not None:
                        save_progress(df)
                    progress.update(len(results))
                    submit()
    return df


def classify_batch(commits, git, categories):
    types, components = categories
    type_choices = "\n".join(f"- {label}: {description}" for label, description in types.items())
    component_choices = "\n".join(f"- {label}: {description}" for label, description in components.items())
    commit_details = "\n\n".join(
        f"ID: {index}\nCommit: {headline}\nFiles changed:\n{git.show(sha, '--stat')}"
        for index, (sha, headline) in enumerate(commits)
    )
    prompt = f"""Classify each commit using the configured labels:

TYPE (choose ONE):
{type_choices}

COMPONENT (choose ONE):
{component_choices}

{commit_details}

Reply with a JSON array only, one object per commit: {{"id": 0, "type": "<type label>", "component": "<component label>"}}.
Use the given ID for each commit and Unknown if no label fits."""

    expected = (f'Expected a JSON array with one object per commit, IDs 0 to {len(commits) - 1}, '
                'e.g. [{"id": 0, "type": "<configured type>", "component": "<configured component>"}].')
    for attempt in range(1, 4):
        response_text = llm_call(
            prompt, max_tokens=5000, temperature=0,
            timeout=120, min_interval=3.1, log_response=True, caching=False, max_retries=1,
        )
        try:
            return _parse_batch_response(response_text, len(commits), categories)
        except (ValueError, TypeError) as error:
            print(f"Warning: Invalid LLM classification batch (attempt {attempt}/3): {error}", file=sys.stderr)
    raise SystemExit(f"AI classification failed after 3 attempts. This batch was not saved; use --resume to retry.\n{expected}")


def _parse_batch_response(response_text, count, categories):
    text = (response_text or "").strip()
    if not text:
        raise ValueError("LLM returned no response text")
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    response = json.loads(text)
    if not isinstance(response, list):
        raise ValueError(f"JSON root is {type(response).__name__}, not an array")
    results = [None] * count
    choices = [{label.casefold(): label for label in labels} | {"unknown": "Unknown"} for labels in categories]
    for position, item in enumerate(response):
        if not isinstance(item, dict):
            raise ValueError(f"item {position} is not an object")
        if type(item.get("id")) is not int:
            raise ValueError(f"item {position} has a missing or non-integer id")
        index = item["id"]
        if index not in range(count):
            raise ValueError(f"id {index} is out of range")
        if results[index] is not None:
            raise ValueError(f"id {index} is duplicated")
        labels = []
        for field, allowed in zip(("type", "component"), choices):
            label = item.get(field)
            if not isinstance(label, str) or len(label.splitlines()) != 1:
                raise ValueError(f"id {index} has a missing or invalid type or component")
            normalized = label.strip().casefold()
            if normalized not in allowed:
                raise ValueError(f"id {index} has an unconfigured {field} label")
            labels.append(allowed[normalized])
        results[index] = tuple(labels)
    missing = [str(index) for index, result in enumerate(results) if result is None]
    if missing:
        raise ValueError(f"missing ids: {', '.join(missing)}")
    return results
