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

"""Local, advisory retrieval of upstream commits by message and changed paths."""

from functools import lru_cache
from multiprocessing import cpu_count
import json
import re
import subprocess
import tempfile

import bm25s
from git import GitCommandError
from tqdm import tqdm

from . import matching, patch_similarity


_TOKEN = re.compile(r"[a-z0-9]+")
_BODY_TRAILER = re.compile(
    r"^[ \t]*(?:signed-off-by|reviewed-by|acked-by|tested-by|reported-by|suggested-by|co-developed-by|"
    r"assisted-by|co-authored-by|sponsored-by|inspired-by|cc|link|fixes|base-commit|change-id|message-id|buglink|closes|references):", re.IGNORECASE,
)
_BODY_REFERENCE = re.compile(
    r"^[ \t]*(?:(?:upstream(?:[ -]+commit)?|commit)[ \t:]+[0-9a-f]{7,64}"
    r"(?:[ \t]+upstream)?[.!]?|\(?[ \t]*cherry[- ]picked from commit[ \t]+[0-9a-f]{7,64}[ \t]*\)?[.!]?)[ \t]*$",
    re.IGNORECASE,
)
_URL = re.compile(r"https?://[^\s<>\[\]()\x22\x27\x60]+", re.IGNORECASE)


def tokens(text):
    return _TOKEN.findall(text.lower())


def clean_body(body):
    lines = []
    trailer_start = None
    for line in body.split("\n"):
        reference = line.strip()
        if reference.startswith("[") and reference.endswith("]"):
            reference = reference[1:-1].strip()
        if _BODY_REFERENCE.fullmatch(reference):
            continue
        if _BODY_TRAILER.match(line):
            if trailer_start is None:
                trailer_start = len(lines)
        elif line.strip() and not (
            trailer_start is not None and line.startswith((" ", "\t")) and lines[-1].strip()
        ):
            trailer_start = None
        lines.append(line)
    return _URL.sub(" ", "\n".join(lines[:trailer_start]).rstrip())


def _retrieval_text(headline, body, paths):
    return "\n".join((matching.strip_tracker_prefix(headline), clean_body(body), *paths))


def _downstream_text(git, sha):
    fields = git.show("-z", "--format=%x00%s%x00%b", "--name-only", sha, stdout_as_string=False)
    fields = fields.decode("utf-8", "replace").split("\0")
    if len(fields) < 4 or fields[0] != "":
        raise ValueError("Invalid git show record boundary")
    headline, body = fields[1:3]
    paths = fields[3:]
    if paths and not paths[-1]:
        paths.pop()
    if paths and paths[0].startswith("\n"):
        paths[0] = paths[0][1:]
    return _retrieval_text(headline, body, paths)


class Index:
    def __init__(self, documents):
        self.documents = []
        corpus = []
        for sha, headline, text in tqdm(documents, desc="Reading upstream commits", unit="commit"):
            self.documents.append((sha, headline))
            corpus.append(tokens(text))

        self.retriever = None
        if any(corpus):
            # Keep the ATIRE term weights and Lucene IDF used for the shortlist.
            self.retriever = bm25s.BM25(k1=1.2, b=0.75, method="atire", idf_method="lucene")
            self.retriever.index(corpus, create_empty_token=False, leave_progress=True)

    def search(self, queries, limit=5):
        if not self.retriever or not queries:
            return [[] for _ in queries]
        # An empty string is out of vocabulary; bm25s requires at least one token per query.
        query_tokens = [sorted(set(tokens(query))) or [""] for query in queries]
        workers = min(4, cpu_count(), len(queries))
        documents, scores = self.retriever.retrieve(
            query_tokens, k=min(limit, len(self.documents)), n_threads=workers if workers > 1 else 0,
            backend_selection="numpy", leave_progress=True,
        )
        return [
            [
                {"sha": self.documents[number][0], "headline": self.documents[number][1],
                 "score": round(float(score), 4)}
                for number, score in zip(doc_ids, doc_scores) if score > 0
            ]
            for doc_ids, doc_scores in zip(documents, scores)
        ]


def upstream_documents(git, revision_range):
    command = ["git", "-C", git.working_dir, "log", "-z",
               "--format=%x00%H%x00%s%x00%b", "--name-only", revision_range]
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
        try:
            def fields():
                buffer = b""
                while chunk := process.stdout.read(65536):
                    parts = (buffer + chunk).split(b"\x00")
                    buffer = parts.pop()
                    yield from parts
                if buffer:
                    raise ValueError("Incomplete NUL-delimited git log output")

            stream = iter(fields())
            marker = next(stream, None)
            if marker not in (None, b""):
                raise ValueError("Invalid git log record boundary")
            while marker is not None:
                try:
                    sha = next(stream).decode("ascii")
                    headline = next(stream).decode("utf-8", "replace")
                    body = next(stream).decode("utf-8", "replace")
                except StopIteration as error:
                    raise ValueError("Incomplete git log record") from error
                if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", sha):
                    raise ValueError("Invalid git log object ID")
                paths = []
                marker = None
                for path in stream:
                    if not path:
                        marker = path
                        break
                    if not paths:
                        if not path.startswith(b"\n"):
                            raise ValueError("Invalid git log path boundary")
                        path = path[1:]
                    paths.append(path.decode("utf-8", "replace"))
                yield sha, headline, _retrieval_text(headline, body, paths)
        finally:
            process.stdout.close()
            status = process.wait()
            if status:
                errors.seek(0)
                raise GitCommandError(command, status, stderr=errors.read().decode("utf-8", "replace"))


def add_candidates(df, git, forked_branch, upstream_branch):
    if "score" in df:
        if "headline similarity" not in df:
            df["headline similarity"] = df["score"].where(df["score"].eq(100))
        df.drop(columns="score", inplace=True)
    for column in matching.CANDIDATE_FIELDS:
        if column not in df:
            df[column] = "" if column.startswith("advisory_") else None
        df[column] = df[column].astype(object)
    df["advisory_bm25_candidates"] = ""
    df["advisory_embedding_candidates"] = ""
    targets = df[df["status"].isin(("+", "Not Upstreamed"))]
    df.loc[targets.index, list(matching.CANDIDATE_FIELDS[:5])] = None
    if targets.empty:
        return df
    merge_base = git.merge_base(forked_branch, upstream_branch)
    index = Index(upstream_documents(git, f"{merge_base}..{upstream_branch}"))
    if not index.documents:
        return df
    queries = [
        _downstream_text(git, sha)
        for sha in tqdm(targets["sha"], desc="Reading downstream queries", unit="commit")
    ]
    shortlists = index.search(queries)
    matching.initialize_matching_worker(tuple(matching.strip_tracker_prefix(headline)
                                             for _, headline in index.documents))

    @lru_cache(maxsize=1024)
    def patch(sha):
        return patch_similarity.load_patch(
            "git", sha, git=git,
            options=("--unified=1", "--src-prefix=a/", "--dst-prefix=b/"),
        )[1]

    # Sample upstream diff vocabulary without reading every patch in the index.
    sample_step = max(1, (len(index.documents) + 511) // 512)
    measure = patch_similarity.similarity(patch(sha) for sha, _ in index.documents[::sample_step])
    for (row_index, sha), retrieved in tqdm(
        zip(targets["sha"].items(), shortlists), total=len(targets), desc="Comparing patch edits", unit="commit"
    ):
        headline = df.at[row_index, "headline"]
        headlines = json.loads(df.at[row_index, "advisory_headline_candidates"] or "[]")
        if not headlines:
            _, matches = matching.partial_match(matching.strip_tracker_prefix(headline))
            headlines = [{"sha": index.documents[position][0], "headline": index.documents[position][1],
                          "headline_similarity": score} for _, score, position in matches]
            df.at[row_index, "advisory_headline_candidates"] = json.dumps(headlines, ensure_ascii=True)
        candidates = {item["sha"]: {"sha": item["sha"], "headline": item["headline"],
                                   "bm25_score": item["score"]} for item in retrieved}
        for item in headlines:
            candidates.setdefault(item["sha"], {}).update(item)
        for item in candidates.values():
            item["headline_similarity"] = matching.headline_similarity(headline, item["headline"])
        ranked = patch_similarity.ranked_matches(
            patch(sha), ((item, patch(item["sha"])) for item in candidates.values()), measure
        )
        picks = [{**item, "patch_similarity": round(score, 6)} for score, item in ranked]
        df.at[row_index, "advisory_bm25_candidates"] = json.dumps(picks, ensure_ascii=True)
    return select_candidates(df)


def select_candidates(df):
    """Publish an unambiguous edit-supported winner, never a headline-only guess."""
    for column in matching.CANDIDATE_FIELDS[:5]:
        if column not in df:
            df[column] = None
    targets = df[df["status"].isin(("+", "Not Upstreamed"))]
    df.loc[targets.index, list(matching.CANDIDATE_FIELDS[:5])] = None
    for index, row in targets.iterrows():
        candidates = json.loads(row.get("advisory_embedding_candidates", "") or
                                row.get("advisory_bm25_candidates", "") or "[]")
        candidates.sort(key=lambda item: (item.get("patch_similarity", 0), item.get("cosine") is not None,
                                          item.get("cosine") or 0), reverse=True)
        if not candidates or candidates[0].get("patch_similarity", 0) < 0.4:
            continue
        if len(candidates) > 1 and round(candidates[0]["patch_similarity"] - candidates[1]["patch_similarity"], 6) < 0.05:
            continue
        best = candidates[0]
        df.at[index, "upstream closest sha"] = best["sha"]
        df.at[index, "upstream closest headline"] = best["headline"]
        df.at[index, "headline similarity"] = best.get("headline_similarity")
        df.at[index, "upstream diff similarity"] = 100 * best["patch_similarity"]
        df.at[index, "upstream embedding cosine"] = best.get("cosine")
    return df
