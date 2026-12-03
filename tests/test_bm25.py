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
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from git import Repo, GitCommandError
from rapidfuzz import fuzz, process, utils

from upstream_tracker import bm25, cli, main, matching


DOCUMENTS = [
    ("adapted", "net: fix receive descriptor ownership", "net fix receive descriptor ownership prevent dma buffer leak drivers net ethernet controller.c"),
    ("wrong-soc", "arm64: dts: board: enable usb on board-a", "arm64 dts board enable usb on board-a arch arm64 boot dts board soc board-a.dtsi"),
    ("opposite", "regulator: disable suspend mode", "regulator disable suspend mode drivers regulator foo.c"),
    ("unrelated", "net: fix receive timeout warning", "net fix receive timeout warning drivers net wireless other.c"),
    ("expected-soc", "arm64: dts: board: add usb support for board-b", "arm64 dts board add usb support for board-b arch arm64 boot dts board soc board-b.dtsi"),
]


def test_bm25_reports_candidates_not_equivalence():
    index = bm25.Index(DOCUMENTS)
    unmatched, blank, net, soc, opposite = index.search([
        "tokens not in corpus", "???", "net fix",
        "board-b usb arch arm64 boot dts board soc board-b.dtsi",
        "regulator enable suspend mode drivers regulator foo.c",
    ])
    assert unmatched == blank == []
    assert 0 < len(net) <= 5 and all(item["score"] > 0 for item in net)
    assert soc[0]["sha"] == "expected-soc"
    # Lexical retrieval cannot distinguish an opposite action from a fix.
    assert opposite[0]["sha"] == "opposite"


def test_empty_or_tokenless_index_returns_no_candidates():
    assert bm25.Index([]).search(["query"]) == [[]]
    assert bm25.Index([("empty", "...", "...")]).search(["query"]) == [[]]


def test_clean_body_removes_trailers_and_explicit_references_only():
    sha = "0123456789abcdef0123456789abcdef01234567"
    trailers = ("Signed-off-by", "Reviewed-by", "Acked-by", "Tested-by", "Reported-by",
                "Suggested-by", "Co-developed-by", "Cc", "Link", "Fixes", "base-commit",
                "Change-Id", "Message-Id", "BugLink", "Closes", "References")
    body = (
        f"Use register 0xdeadbeef, literal 12345678, and diagnostic object {sha}.\n"
        f"commit {sha} upstream.\n(cherry picked from commit {sha})\n"
        f"Upstream: {sha}\nDocumentation: https://example.invalid/patch\n\n"
        + "\n".join(f"{trailer}: reference {sha}" for trailer in trailers)
        + "\n  wrapped trailer detail\n"
    )

    cleaned = bm25.clean_body(body)

    assert "0xdeadbeef" in cleaned and "12345678" in cleaned
    assert f"diagnostic object {sha}" in cleaned
    assert "example.invalid" not in cleaned
    assert all(f"{trailer}:" not in cleaned for trailer in trailers)
    assert "cherry picked" not in cleaned and "upstream" not in cleaned
    assert "wrapped trailer detail" not in cleaned


def test_cleanup_keeps_indented_evidence_and_delimited_url_suffix():
    body = (
        "MMIO layout:\n    write deadbeef to 12345678\n"
        "    see <https://example.invalid/ref>,CTRL_ENABLE and [doc](https://example.invalid/doc):STATUS\n"
        "Signed-off-by: A <a@example.invalid>\n[ upstream commit: 0123456789ab ]"
    )
    assert bm25.tokens(bm25.clean_body(body)) == [
        "mmio", "layout", "write", "deadbeef", "to", "12345678", "see", "ctrl", "enable", "and", "doc", "status",
    ]


def test_downstream_and_index_decode_non_utf8_path_identically(tmp_path):
    repo = Repo.init(tmp_path)
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test")
        cfg.set_value("user", "email", "test@example.invalid")
    path = os.fsdecode(b"driver-\xff.c")
    (tmp_path / path).write_bytes(b"data")
    repo.git.add("--all")
    repo.git.commit("-m", "driver: add register")
    sha, title, indexed = next(bm25.upstream_documents(repo.git, "HEAD"))
    assert "driver-\ufffd.c" in indexed and bm25._downstream_text(repo.git, sha) == indexed


def test_retrieval_normalizes_only_existing_title_prefixes():
    upstream = bm25._retrieval_text("UPSTREAM: net: fix descriptor leak", "", ["drivers/net/demo.c"])
    downstream = bm25._retrieval_text("FROMLIST: net: fix descriptor leak", "", ["drivers/net/demo.c"])

    assert bm25.tokens(upstream) == bm25.tokens(downstream)
    assert "drivers/net/demo.c" in upstream


def test_real_retrieval_cleans_both_messages_and_keeps_paths(tmp_path, monkeypatch):
    repo = Repo.init(tmp_path)
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test")
        cfg.set_value("user", "email", "test@example.invalid")
    path = "drivers/net/demo.c"
    ref = "0123456789abcdef0123456789abcdef01234567"
    base = commit(repo, path, "before();\nleak();\nafter();\n", "base")
    repo.create_head("upstream", base)
    repo.git.checkout("upstream")
    upstream = commit(
        repo, path, "before();\nrelease();\nafter();\n", "UPSTREAM: net: prevent descriptor leak",
        f"fix dma ownership; preserve 0xdeadbeef and 12345678.\ncommit {ref} upstream.\n"
        f"https://example.invalid/reference\n\nSigned-off-by: Test <test@example.invalid>",
    )
    repo.git.checkout("-b", "fork", base.hexsha)
    downstream = commit(
        repo, path, "before();\nrelease();\nafter();\nlocal_log();\n", "FROMLIST: net: repair descriptor ring",
        f"fix dma ownership; preserve 0xdeadbeef and 12345678.\n(cherry picked from commit {ref})\n\n"
        "Acked-by: Test <test@example.invalid>",
    )

    upstream_text = list(bm25.upstream_documents(repo.git, "upstream"))[0][2]
    downstream_text = bm25._downstream_text(repo.git, downstream.hexsha)
    assert "drivers/net/demo.c" in upstream_text and "drivers/net/demo.c" in downstream_text
    assert "example.invalid" not in upstream_text and "example.invalid" not in downstream_text
    assert f"commit {ref} upstream" not in upstream_text
    assert f"cherry picked from commit {ref}" not in downstream_text
    assert "0xdeadbeef" in upstream_text and "12345678" in downstream_text

    monkeypatch.setattr(matching, "cpu_count", lambda: 1)
    frame = pd.DataFrame([{"sha": downstream.hexsha, "headline": downstream.summary, "status": "+"}])
    result = bm25.add_candidates(frame, repo.git, "fork", "upstream")
    assert json.loads(result.loc[0, "advisory_bm25_candidates"])[0]["sha"] == upstream.hexsha


def test_labeled_retrieval_against_headline_baseline():
    cases = [
        ("net: fix rx ring leak", "net fix rx ring leak descriptor ownership dma buffer drivers net ethernet controller.c", "adapted"),
        ("arm64: dts: board: enable usb on board-b", "arm64 dts board enable usb board-b arch arm64 boot dts board soc board-b.dtsi", "expected-soc"),
    ]
    index = bm25.Index(DOCUMENTS)
    baseline = sum(DOCUMENTS[process.extractOne(title, [d[1] for d in DOCUMENTS], scorer=fuzz.ratio, processor=utils.default_process)[2]][0] == expected for title, _, expected in cases)
    results = index.search([query for _, query, _ in cases])
    top1 = sum(items[0]["sha"] == expected for items, (_, _, expected) in zip(results, cases))
    retrieved = sum(any(item["sha"] == expected for item in items) for items, (_, _, expected) in zip(results, cases))
    print(f"labeled examples: headline top-1 {baseline}/{len(cases)}; BM25 top-1 {top1}/{len(cases)}, recall@5 {retrieved}/{len(cases)}")
    assert retrieved == len(cases)


def commit(repo, path, content, title, body=""):
    filename = Path(repo.working_tree_dir) / path
    filename.parent.mkdir(parents=True, exist_ok=True)
    filename.write_text(content)
    repo.index.add([path])
    return repo.index.commit(title + ("\n\n" + body if body else ""))


def test_real_repository_advisory_does_not_change_matching_or_status(tmp_path, monkeypatch):
    repo = Repo.init(tmp_path)
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test")
        cfg.set_value("user", "email", "test@example.invalid")
    path = "drivers/net/ethernet/controller.c"
    base = commit(repo, path, "before();\nleak();\nafter();\n", "base")
    repo.create_head("upstream", base)
    repo.git.checkout("upstream")
    upstream = commit(repo, path, "before();\nrelease();\nafter();\n", "net: prevent descriptor leak", "fix dma ownership")
    repo.git.checkout("-b", "fork", base.hexsha)
    downstream = commit(repo, path, "before();\nrelease();\nafter();\nlocal_log();\n", "net: repair rx ring", "fix dma ownership")
    frame = pd.DataFrame([{"sha": downstream.hexsha, "headline": downstream.summary, "status": "+"}])
    monkeypatch.setattr(matching, "cpu_count", lambda: 1)
    monkeypatch.chdir(tmp_path)
    baseline = matching.find_headline_matches(frame.copy(), repo.git, "fork", "upstream")
    ranked = bm25.add_candidates(frame.copy(), repo.git, "fork", "upstream")
    result = matching.find_headline_matches(ranked, repo.git, "fork", "upstream")
    assert result[baseline.columns].equals(baseline)
    candidates = json.loads(result.loc[0, "advisory_bm25_candidates"])
    assert candidates[0]["sha"] == upstream.hexsha
    assert result.loc[0, "status"] == "+"


def test_empty_target_does_not_start_git():
    frame = pd.DataFrame([{"sha": "x", "headline": "h", "status": "-"}])
    assert bm25.add_candidates(frame, None, "fork", "upstream").loc[0, "advisory_bm25_candidates"] == ""


def test_cli_writes_bm25_candidates_without_embedding_setup(tmp_path):
    repo = Repo.init(tmp_path)
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test")
        cfg.set_value("user", "email", "test@example.invalid")
    path = "drivers/net/demo.c"
    base = commit(repo, path, "before();\nleak();\nafter();\n", "base")
    repo.git.checkout("-b", "upstream", base.hexsha)
    upstream = commit(repo, path, "before();\nrelease();\nafter();\n", "net: prevent descriptor leak", "fix dma ownership")
    repo.git.checkout("-b", "fork", base.hexsha)
    downstream = commit(repo, path, "before();\nrelease();\nafter();\nlocal_log();\n", "net: repair rx ring", "fix dma ownership")
    project = Path(__file__).resolve().parents[1]
    app = tmp_path / "app"
    app.mkdir()
    shutil.copy2(project / "upstream-tracker.py", app)
    shutil.copytree(project / "upstream_tracker", app / "upstream_tracker", ignore=shutil.ignore_patterns("__pycache__"))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLM_", "ANTHROPIC_", "LORE_", "INTERNAL_LORE_", "EMBEDDING_"))}
    env.update(PYTHONDONTWRITEBYTECODE="1", LITELLM_LOCAL_MODEL_COST_MAP="True")
    env["LORE_BASE"] = "http://127.0.0.1:1"
    result = subprocess.run([sys.executable, str(app / "upstream-tracker.py"), "track", "upstream", "fork"], cwd=tmp_path, env=env, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    output = pd.read_csv(tmp_path / "output.csv").set_index("sha")
    candidates = json.loads(output.loc[downstream.hexsha, "advisory_bm25_candidates"])
    assert len(candidates) == 1 and candidates[0]["sha"] == upstream.hexsha
    assert 0 < candidates[0]["patch_similarity"] < 1
    assert "=== Pass 4: Tag Verification ===" in result.stdout
    assert "=== Pass 5: Advisory Candidates ===" in result.stdout
    assert "Reading upstream commits" in result.stderr
    assert "BM25S Retrieve" in result.stderr
    assert "run `python3 upstream-tracker.py setup`" in result.stdout
    assert pd.isna(output.loc[downstream.hexsha, "advisory_embedding_candidates"])
    assert output.loc[downstream.hexsha, "status"] == "Not Upstreamed"


def test_pass_two_defers_bm25(monkeypatch):
    frame = pd.DataFrame([{"sha": "a" * 40, "status": "+"}])

    def forbidden(*args, **kwargs):
        raise AssertionError("BM25 must wait until advisory pass 5")

    monkeypatch.setattr(cli.matching, "find_headline_matches", lambda df, *args: df)
    monkeypatch.setattr(cli.bm25, "add_candidates", forbidden)
    monkeypatch.setattr(cli.embeddings, "add_reranking", forbidden)
    monkeypatch.setattr(cli, "git", None, raising=False)
    monkeypatch.setattr(cli, "forked_branch", "fork", raising=False)
    monkeypatch.setattr(cli, "upstream_branch", "upstream", raising=False)

    result = cli.run_headline_matching(frame)
    assert "advisory_bm25_candidates" not in result


def test_tag_verification_does_not_run_advisory_matching(monkeypatch):
    frame = pd.DataFrame()
    monkeypatch.setattr(cli.git_analysis, "check_upstream_in_tag", lambda df, *args: df)
    monkeypatch.setattr(cli.bm25, "add_candidates", lambda *args: pytest.fail("BM25 runs in pass 5"))
    assert cli.run_tag_verification(frame) is frame


def test_config_can_disable_reranking_without_disabling_bm25(monkeypatch):
    frame = pd.DataFrame()
    bm25_called = []
    monkeypatch.setattr(cli.bm25, "add_candidates", lambda df, *args: bm25_called.append(df) or df)
    monkeypatch.setattr(cli.embeddings, "add_reranking", lambda *args: pytest.fail("reranking is disabled"))
    assert cli.run_advisory_candidates(frame, SimpleNamespace(EMBEDDING_BACKEND=None)) is frame
    assert len(bm25_called) == 1


def test_sha_and_tag_resolution_precede_bm25_index(tmp_path, monkeypatch):
    repo = Repo.init(tmp_path)
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test")
        cfg.set_value("user", "email", "test@example.invalid")
    base = commit(repo, "base", "base", "base")
    repo.create_head("upstream", base)
    repo.git.checkout("upstream")
    upstream = commit(repo, "drivers/net/demo.c", "upstream version", "arm64: add board support")
    repo.create_tag("v1", upstream)
    repo.git.checkout("-b", "fork", base.hexsha)
    downstream = commit(
        repo,
        "drivers/net/demo.c",
        "backport with local changes",
        "net: repair unrelated ring",
        f"upstream {upstream.hexsha} commit",
    )

    calls = []
    add_candidates = bm25.add_candidates

    def after_verification(df, *args):
        calls.append(df.loc[df["sha"] == downstream.hexsha, "status"].iloc[0])
        return add_candidates(df, *args)

    def forbidden_index(*args, **kwargs):
        raise AssertionError("resolved SHA must not initialize the BM25 index")

    monkeypatch.setattr(cli.bm25, "add_candidates", after_verification)
    monkeypatch.setattr(cli.bm25, "Index", forbidden_index)
    monkeypatch.setattr(cli.embeddings, "local_model", forbidden_index)
    monkeypatch.setattr(cli.embeddings.requests, "post", forbidden_index)
    monkeypatch.setattr(cli, "load_local_config", lambda: None)
    monkeypatch.chdir(tmp_path)

    main(["track", "upstream", "fork", "v1"])

    output = pd.read_csv(tmp_path / "output.csv").set_index("sha")
    assert calls == [upstream.hexsha]
    assert output.loc[downstream.hexsha, "status"] == upstream.hexsha


def test_merge_refreshes_advisory_without_changing_status(tmp_path):
    old = tmp_path / "old.xlsx"
    new = tmp_path / "new.xlsx"
    output = tmp_path / "merged.xlsx"
    pd.DataFrame([{"sha": "a", "headline": "fix", "status": "Reviewed"}]).to_excel(old, index=False)
    pd.DataFrame([{"sha": "a", "headline": "fix", "status": "", "advisory_bm25_candidates": '[{"sha":"candidate"}]'}]).to_excel(new, index=False)
    main(["merge-reports", str(old), str(new), "--output", str(output)])
    row = pd.read_excel(output).iloc[0]
    assert row["status"] == "Reviewed"
    assert json.loads(row["advisory_bm25_candidates"])[0]["sha"] == "candidate"


def test_git_log_nul_framing_handles_record_separator_and_unusual_paths(tmp_path):
    repo = Repo.init(tmp_path)
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test")
        cfg.set_value("user", "email", "test@example.invalid")
    first = commit(repo, 'drivers/odd "quoted"\nname.c', "one", "Fix receive ring", "Body has separator: \x1e followed by text")
    second = repo.index.commit("empty commit")
    records = list(bm25.upstream_documents(repo.git, "HEAD"))
    assert [record[0] for record in records] == [second.hexsha, first.hexsha]
    assert "separator: \x1e followed" in records[1][2]
    assert 'drivers/odd "quoted"\nname.c' in records[1][2]
    query = bm25._downstream_text(repo.git, first.hexsha)
    assert "separator: \x1e followed" in query
    assert 'drivers/odd "quoted"\nname.c' in query
    assert bm25.tokens(bm25._downstream_text(repo.git, second.hexsha)) == ["empty", "commit"]


def test_git_log_failure_is_not_treated_as_empty_history(tmp_path):
    repo = Repo.init(tmp_path)
    with pytest.raises(GitCommandError):
        list(bm25.upstream_documents(repo.git, "not-a-valid-revision"))


def test_advisory_pass_skips_bm25_index_after_exact_headline_match(tmp_path):
    repo = Repo.init(tmp_path)
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test")
        cfg.set_value("user", "email", "test@example.invalid")
        cfg.set_value("core", "abbrev", "12")
    base = commit(repo, "base", "base", "base")
    repo.git.checkout("-b", "upstream", base.hexsha)
    commit(repo, "drivers/demo.c", "upstream", "net: fix receive ring")
    repo.git.checkout("-b", "fork", base.hexsha)
    downstream = commit(repo, "drivers/demo.c", "fork", "net: fix receive ring")
    project = Path(__file__).resolve().parents[1]
    app = tmp_path / "app"
    app.mkdir()
    shutil.copytree(project / "upstream_tracker", app / "upstream_tracker", ignore=shutil.ignore_patterns("__pycache__"))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLM_", "ANTHROPIC_", "LORE_", "INTERNAL_LORE_", "EMBEDDING_"))}
    env.update(PYTHONPATH=str(app), PYTHONDONTWRITEBYTECODE="1", LITELLM_LOCAL_MODEL_COST_MAP="True")
    code = """
import sys
from upstream_tracker import bm25, cli, main, matching
matching.cpu_count = lambda: 1
def forbidden(*args, **kwargs):
    raise AssertionError('BM25 index should not be built')
bm25.Index = forbidden
main(["track", "upstream", "fork"])
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    output = pd.read_csv(tmp_path / "output.csv").set_index("sha")
    assert output.loc[downstream.hexsha, "status"] == "Headline match"
    assert pd.isna(output.loc[downstream.hexsha, "advisory_bm25_candidates"])


def test_git_log_large_stderr_does_not_deadlock(tmp_path, monkeypatch):
    executable = tmp_path / "git"
    executable.write_text(f"#!{sys.executable}\nimport sys\nsys.stderr.write('x' * 1000000)\nsys.exit(3)\n")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ.get("PATH", ""))
    with pytest.raises(GitCommandError) as error:
        list(bm25.upstream_documents(SimpleNamespace(working_dir=str(tmp_path)), "HEAD"))
    assert error.value.status == 3


def test_merge_clears_old_suggestions_when_fresh_pass_abstains(tmp_path):
    old, new, output = (tmp_path / name for name in ("old.xlsx", "new.xlsx", "merged.xlsx"))
    row = {"sha": "a", "headline": "fix", "status": "Not Upstreamed"}
    pd.DataFrame([{
        **row, "advisory_bm25_candidates": '[{"sha":"off-target"}]',
        "advisory_embedding_candidates": '[{"sha":"off-target","cosine":0.99}]',
    }]).to_excel(old, index=False)
    pd.DataFrame([{
        **row, "advisory_bm25_candidates": "[]", "advisory_embedding_candidates": "",
    }]).to_excel(new, index=False)
    main(["merge-reports", str(old), str(new), "--output", str(output)])
    merged = pd.read_excel(output).iloc[0]
    assert merged["status"] == row["status"]
    assert merged["advisory_bm25_candidates"] == "[]"
    assert pd.isna(merged["advisory_embedding_candidates"])
