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

"""Optional advisory reranking of shortlisted patches."""

from importlib.metadata import PackageNotFoundError, version
import ipaddress
import json
import math
import numbers
import os
from pathlib import Path
import re
import time
from urllib.parse import urlsplit

import requests
from tqdm import tqdm

from .patch_similarity import read_diff
from .bm25 import select_candidates
from .setup import DEFAULT_MODEL_PATH, MODEL, MODEL_FILE
from .utils import configured_value, load_local_config
# shortcut: patch text is capped at 16 KiB; raise if later hunks are needed.
PATCH_LIMIT = 16384
LOCAL_CHUNK_BYTES = 2048
CPU_SYSFS = Path("/sys/devices/system/cpu")


def patch_text(git, sha):
    chunks, truncated = read_diff(git, sha, PATCH_LIMIT)
    lines = []
    in_hunk = False
    for line in chunks.decode("utf-8", "replace").splitlines():
        if line.startswith("diff --git "):
            lines.append("PATH " + line)
            in_hunk = False
        elif line.startswith("@@ "):
            lines.append("HUNK " + line)
            in_hunk = True
        elif not in_hunk and line.startswith(("--- ", "+++ ")):
            lines.append("PATH " + line)
        elif in_hunk and line.startswith("+"):
            lines.append("ADD " + line[1:])
        elif in_hunk and line.startswith("-"):
            lines.append("REMOVE " + line[1:])
        elif in_hunk and line.startswith(" "):
            lines.append("CONTEXT " + line[1:])
    text = "\n".join(lines)
    encoded = text.encode("utf-8")
    if len(encoded) > PATCH_LIMIT:
        text = encoded[:PATCH_LIMIT].decode("utf-8", "ignore")
        truncated = True
    supported = any(line.startswith(("ADD ", "REMOVE ")) for line in text.splitlines())
    if truncated:
        text += "\n[PATCH TRUNCATED]"
    return text, truncated, supported


def local_model_path(config):
    override = configured_value(config, "EMBEDDING_MODEL_PATH")
    return override, DEFAULT_MODEL_PATH if override is None else Path(override)


def checkpoint_settings(config):
    backend = getattr(config, "EMBEDDING_BACKEND", "local")
    if backend is None:
        return []
    if backend == "remote":
        return [backend, getattr(config, "SEND_PATCH_CONTENT_TO_EMBEDDING", False) is True,
                configured_value(config, "EMBEDDING_API_URL"), configured_value(config, "EMBEDDING_MODEL")]
    _, path = local_model_path(config)
    try:
        model = (path / MODEL_FILE).stat()
        model_info = [model.st_size, model.st_mtime_ns]
    except OSError:
        model_info = None
    try:
        fastembed_version = version("fastembed")
    except PackageNotFoundError:
        fastembed_version = None
    return [backend, str(path), model_info, fastembed_version]


def local_threads():
    try:
        allowed = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        return None
    # Counting SMT siblings separately slowed down local inference.
    try:
        siblings = {
            (CPU_SYSFS / f"cpu{cpu}/topology/thread_siblings_list").read_text().strip()
            for cpu in allowed
        }
    except OSError:
        pass
    else:
        if siblings and "" not in siblings:
            return len(siblings)
    # ONNX Runtime's automatic worker affinity can widen the process's CPU mask.
    total = os.cpu_count()
    return len(allowed) if total is None or len(allowed) < total else None


def local_model(config):
    override, path = local_model_path(config)
    if not (path / MODEL_FILE).is_file():
        if override is not None:
            raise ValueError(f"Local ONNX model not found at {path}; check EMBEDDING_MODEL_PATH")
        print("Local embedding reranking skipped (run `python3 upstream-tracker.py setup`)")
        return None
    try:
        from fastembed import TextEmbedding
    except ImportError:
        print("Local embedding reranking skipped (install requirements-embeddings.txt or run setup)")
        return None
    try:
        return TextEmbedding(
            model_name=MODEL,
            specific_model_path=str(path),
            local_files_only=True,
            threads=local_threads(),
            providers=["CPUExecutionProvider"],
        )
    except Exception:
        raise RuntimeError("Could not load or run the provisioned local embedding model") from None


def remote_vectors(texts, config, consent):
    if not consent:
        raise ValueError("Remote patch embedding requires SEND_PATCH_CONTENT_TO_EMBEDDING = True in config.py")
    url = configured_value(config, "EMBEDDING_API_URL")
    model = configured_value(config, "EMBEDDING_MODEL")
    key = configured_value(config, "EMBEDDING_API_KEY")
    try:
        parsed = urlsplit(url or "")
        host = parsed.hostname
        try:
            loopback = bool(host) and ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = host == "localhost"
        valid = parsed.scheme == "https" or (parsed.scheme == "http" and loopback)
        valid = valid and bool(host) and not (parsed.username or parsed.password or parsed.fragment or parsed.query)
        parsed.port
    except ValueError:
        valid = False
    if not url or not valid or not model:
        raise ValueError("Set EMBEDDING_API_URL to an HTTPS embedding endpoint (HTTP only for loopback) and EMBEDDING_MODEL")
    headers = {"Authorization": "Bearer " + key} if key else {}
    for attempt in range(4):
        try:
            response = requests.post(url, json={"model": model, "input": texts, "encoding_format": "float"},
                                     headers=headers, timeout=30, allow_redirects=False)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 3:
                raise RuntimeError("Embedding endpoint request failed") from None
        except requests.RequestException:
            raise RuntimeError("Embedding endpoint request failed") from None
        else:
            if 200 <= response.status_code < 300:
                try:
                    data = response.json()["data"]
                    if not isinstance(data, list) or len(data) != len(texts):
                        raise ValueError("Invalid embedding response count")
                    indexed = {}
                    for item in data:
                        index = item["index"]
                        if type(index) is not int or index not in range(len(texts)) or index in indexed:
                            raise ValueError("Invalid embedding response index")
                        indexed[index] = item["embedding"]
                    return [indexed[i] for i in range(len(texts))]
                except (KeyError, TypeError, ValueError):
                    raise ValueError("Invalid embedding endpoint response") from None
            # A gateway can temporarily return 404 for a configured model.
            retryable = response.status_code in (404, 408, 429) or 500 <= response.status_code < 600
            if not retryable or attempt == 3:
                raise RuntimeError(f"Embedding endpoint returned HTTP {response.status_code}")
        time.sleep(2 ** attempt)


def cosine_scores(vectors, count):
    if len(vectors) != count:
        raise ValueError("Embedding backend returned an unexpected vector count")
    normalized = []
    size = None
    for vector in vectors:
        try:
            if isinstance(vector, (str, bytes)) or any(not isinstance(value, numbers.Real) or isinstance(value, bool) for value in vector):
                raise ValueError("Invalid embedding vector")
            values = [float(value) for value in vector]
        except (TypeError, ValueError, OverflowError):
            raise ValueError("Invalid embedding vector") from None
        if not values or (size is not None and len(values) != size) or not all(math.isfinite(v) for v in values):
            raise ValueError("Invalid embedding dimensions or values")
        size = len(values)
        norm = math.hypot(*values)
        if not math.isfinite(norm) or not norm:
            raise ValueError("Embedding vector has invalid norm")
        normalized.append([v / norm for v in values])
    return [sum(a * b for a, b in zip(normalized[0], other)) for other in normalized[1:]]


def _local_patch_vector(model, text):
    chunks = []
    current = []
    current_bytes = 0
    for character in text:
        character_bytes = len(character.encode("utf-8"))
        if current_bytes + character_bytes > LOCAL_CHUNK_BYTES:
            chunks.append("".join(current))
            current = []
            current_bytes = 0
        current.append(character)
        current_bytes += character_bytes
    if current:
        chunks.append("".join(current))
    if not chunks:
        raise ValueError("Cannot embed empty patch text")

    try:
        # Batching changes the pinned quantized model's scores.
        vectors = list(model.embed(chunks, batch_size=1))
    except Exception:
        raise RuntimeError("Could not run the local embedding model") from None
    cosine_scores(vectors, len(chunks))
    if len(chunks) == 1:
        return vectors[0]

    weights = [len(chunk.encode("utf-8")) for chunk in chunks]
    total_bytes = sum(weights)
    return [
        sum(float(vector[index]) * weight for vector, weight in zip(vectors, weights))
        / total_bytes
        for index in range(len(vectors[0]))
    ]


def add_reranking(df, git, backend, remote_consent):
    work = []
    for row in df[df["status"].isin(("+", "Not Upstreamed"))].itertuples():
        candidates = json.loads(row.advisory_bm25_candidates or "[]")
        if candidates:
            work.append((row.Index, row.sha, candidates))
    if not work:
        df["advisory_embedding_candidates"] = ""
        return df
    if backend == "remote" and not remote_consent:
        raise ValueError("Remote patch embedding requires SEND_PATCH_CONTENT_TO_EMBEDDING = True in config.py")
    patches = {}
    vectors_cache = {}
    output = {}
    config = None
    model = None
    initialized = False
    for row_index, query_sha, candidates in tqdm(work, desc="Reranking patch candidates", unit="commit"):
        shas = list(dict.fromkeys([query_sha] + [item["sha"] for item in candidates]))
        for sha in shas:
            if sha not in patches:
                patches[sha] = patch_text(git, sha)
        query_supported = patches[query_sha][2]
        eligible = [candidate for candidate in candidates if query_supported and patches[candidate["sha"]][2]]
        if eligible:
            if not initialized:
                config = load_local_config()
                if backend == "local":
                    model = local_model(config)
                    if model is None:
                        df["advisory_embedding_candidates"] = ""
                        return df
                initialized = True
            needed = list(dict.fromkeys([query_sha] + [candidate["sha"] for candidate in eligible]))
            missing = [sha for sha in needed if sha not in vectors_cache]
            if missing:
                texts = [patches[sha][0] for sha in missing]
                if backend == "local":
                    vectors = [_local_patch_vector(model, text) for text in texts]
                else:
                    vectors = remote_vectors(texts, config, remote_consent)
                cosine_scores(vectors, len(texts))
                vectors_cache.update(zip(missing, vectors))
            scores = iter(cosine_scores([vectors_cache[query_sha]] + [vectors_cache[c["sha"]] for c in eligible], len(eligible) + 1))
        else:
            scores = iter(())
        result = []
        for candidate in candidates:
            supported = query_supported and patches[candidate["sha"]][2]
            reason = "scored" if supported else ("unsupported_query" if not query_supported else "unsupported_patch")
            result.append({**candidate, "cosine": round(next(scores), 6) if supported else None,
                           "status": reason, "patch_tracker_truncated": patches[candidate["sha"]][1],
                           "query_tracker_truncated": patches[query_sha][1], "backend_truncation": "unknown"})
        result.sort(key=lambda item: (item.get("patch_similarity", 0), item["cosine"] is not None,
                                      item["cosine"] or 0), reverse=True)
        output[row_index] = json.dumps(result, ensure_ascii=True)
    df["advisory_embedding_candidates"] = ""
    for row_index, value in output.items():
        df.at[row_index, "advisory_embedding_candidates"] = value
    return select_candidates(df)
