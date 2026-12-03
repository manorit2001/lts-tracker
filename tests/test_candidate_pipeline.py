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
from types import SimpleNamespace

import pandas as pd
import pytest
from git import Repo

from upstream_tracker import archives, bm25, checkpoint, cli, embeddings, main, matching, series_report
from tests.test_bm25 import commit
from tests.pass_helpers import set_pass


@pytest.fixture
def repo(tmp_path, monkeypatch):
    result = Repo.init(tmp_path)
    with result.config_writer() as config:
        config.set_value("user", "name", "Test")
        config.set_value("user", "email", "test@example.invalid")
    commit(result, "drivers/net/demo.c", "before();\nleak();\nafter();\n", "base")
    result.create_head("upstream")
    result.create_head("fork")
    monkeypatch.setattr(matching, "cpu_count", lambda: 1)
    return result


def test_headline_shortlist_is_not_a_published_patch_match(repo):
    repo.git.checkout("upstream")
    upstream = commit(repo, "drivers/net/demo.c", "unrelated();\n", "net: repair ring")
    repo.git.checkout("fork")
    downstream = commit(repo, "drivers/usb/demo.c", "usb();\n", "net: repair rings")
    frame = pd.DataFrame([{"sha": downstream.hexsha, "headline": downstream.summary, "status": "+"}])
    result = matching.find_headline_matches(frame, repo.git, "fork", "upstream")
    assert "score" not in result
    assert pd.isna(result.loc[0, "upstream closest sha"])
    assert pd.isna(result.loc[0, "headline similarity"])
    assert json.loads(result.loc[0, "advisory_headline_candidates"])[0]["sha"] == upstream.hexsha
    result = bm25.add_candidates(result, repo.git, "fork", "upstream")
    assert pd.isna(result.loc[0, "upstream closest sha"])
    assert json.loads(result.loc[0, "advisory_bm25_candidates"]) == []
    assert result.loc[0, "status"] == "+"


def test_exact_headline_policy_survives_different_patches(repo):
    repo.git.checkout("upstream")
    upstream = commit(repo, "drivers/net/demo.c", "upstream();\n", "net: repair ring")
    repo.git.checkout("fork")
    downstream = commit(repo, "drivers/usb/demo.c", "different();\n", "FROMLIST: net: repair ring")
    frame = pd.DataFrame([{"sha": downstream.hexsha, "headline": downstream.summary, "status": "+"}])
    result = matching.find_headline_matches(frame, repo.git, "fork", "upstream")
    assert result.loc[0, "status"] == "Headline match"
    assert result.loc[0, "upstream closest sha"] == upstream.hexsha
    assert result.loc[0, "upstream closest headline"] == upstream.summary
    assert result.loc[0, "headline similarity"] == 100


def test_headline_candidates_reach_diff_scoring_when_bm25_misses(repo, monkeypatch):
    repo.git.checkout("upstream")
    upstream = commit(repo, "drivers/net/demo.c", "before();\nrelease();\nafter();\n", "net: repair ring")
    unrelated = commit(repo, "drivers/usb/demo.c", "unrelated();\n", "usb: repair endpoint")
    repo.git.checkout("fork")
    downstream = commit(repo, "drivers/net/demo.c", "before();\nrelease();\nafter();\nlocal_log();\n", "net: repair rings")
    frame = pd.DataFrame([{"sha": downstream.hexsha, "headline": downstream.summary, "status": "+"}])
    frame = matching.find_headline_matches(frame, repo.git, "fork", "upstream")
    monkeypatch.setattr(bm25.Index, "search", lambda *_: [[{
        "sha": unrelated.hexsha, "headline": unrelated.summary, "score": 99,
    }]])
    result = bm25.add_candidates(frame, repo.git, "fork", "upstream")
    assert result.loc[0, "upstream closest sha"] == upstream.hexsha
    assert 40 <= result.loc[0, "upstream diff similarity"] <= 100
    picks = json.loads(result.loc[0, "advisory_bm25_candidates"])
    assert len(picks) == 1 and picks[0]["sha"] == upstream.hexsha
    assert "bm25_score" not in picks[0]
    assert pd.isna(result.loc[0, "upstream embedding cosine"])
    assert result.loc[0, "status"] == "+"


def test_embeddings_cannot_override_stronger_diff_and_score_every_candidate(monkeypatch):
    query, strong, weak = (letter * 40 for letter in "abc")
    candidates = [
        {"sha": weak, "headline": "weak", "patch_similarity": 0.5, "headline_similarity": 90},
        {"sha": strong, "headline": "strong", "patch_similarity": 0.95, "headline_similarity": 30},
    ]
    frame = pd.DataFrame([{"sha": query, "status": "Not Upstreamed",
                           "advisory_bm25_candidates": json.dumps(candidates)}])
    monkeypatch.setattr(embeddings, "patch_text", lambda _, sha: (sha, False, True))
    monkeypatch.setattr(embeddings, "load_local_config", lambda: None)
    monkeypatch.setattr(embeddings, "local_model", lambda _: object())
    scored = []

    def vector(_, text):
        scored.append(text)
        return [0, 1] if text == strong else [1, 0]

    monkeypatch.setattr(embeddings, "_local_patch_vector", vector)
    result = embeddings.add_reranking(frame, None, "local", False)
    assert set(scored) == {query, strong, weak}
    assert result.loc[0, "upstream closest sha"] == strong
    assert result.loc[0, "upstream diff similarity"] == 95
    assert result.loc[0, "upstream embedding cosine"] == 0
    assert result.loc[0, "headline similarity"] == 30
    assert json.loads(result.loc[0, "advisory_embedding_candidates"])[0]["sha"] == strong


def test_ambiguous_diff_matches_stay_blank_even_with_large_cosine_gap():
    candidates = [
        {"sha": "a", "headline": "first", "patch_similarity": 0.8, "cosine": 1},
        {"sha": "b", "headline": "second", "patch_similarity": 0.78, "cosine": 0.1},
    ]
    frame = pd.DataFrame([{"sha": "q", "status": "+", "upstream closest headline": "stale",
                           "advisory_embedding_candidates": json.dumps(candidates)}])
    result = bm25.select_candidates(frame)
    assert pd.isna(result.loc[0, "upstream closest headline"])
    assert pd.isna(result.loc[0, "upstream diff similarity"])


@pytest.mark.parametrize("first,second", [(0.85, 0.8), (0.8, 0.75)])
def test_exact_five_point_margin_is_not_a_floating_point_ambiguity(first, second):
    frame = pd.DataFrame([{"sha": "q", "status": "+", "advisory_bm25_candidates": json.dumps([
        {"sha": "a", "headline": "first", "patch_similarity": first},
        {"sha": "b", "headline": "second", "patch_similarity": second},
    ])}])
    assert bm25.select_candidates(frame).loc[0, "upstream closest sha"] == "a"


def test_scored_negative_cosine_precedes_missing_cosine_when_diffs_tie(monkeypatch):
    query, scored, unsupported = (letter * 40 for letter in "abc")
    frame = pd.DataFrame([{"sha": query, "status": "+", "advisory_bm25_candidates": json.dumps([
        {"sha": unsupported, "headline": "unsupported", "patch_similarity": 0.8},
        {"sha": scored, "headline": "scored", "patch_similarity": 0.8},
    ])}])
    monkeypatch.setattr(embeddings, "patch_text", lambda _, sha: (sha, False, sha != unsupported))
    monkeypatch.setattr(embeddings, "load_local_config", lambda: None)
    monkeypatch.setattr(embeddings, "local_model", lambda _: object())
    monkeypatch.setattr(embeddings, "_local_patch_vector", lambda _, text: [-1, 0] if text == scored else [1, 0])
    result = embeddings.add_reranking(frame, None, "local", False)
    candidates = json.loads(result.loc[0, "advisory_embedding_candidates"])
    assert candidates[0]["sha"] == scored and candidates[0]["cosine"] == -1
    assert candidates[1]["cosine"] is None


@pytest.mark.parametrize("internal", [False, True])
def test_export_normalizes_patch_and_series_links_without_rewriting_other_hosts(monkeypatch, internal):
    monkeypatch.setattr(archives, "LORE_BASE", "http://mirror.test:8080/")
    monkeypatch.setattr(archives, "INTERNAL_LORE_BASE", "http://mirror.test:8081/")
    monkeypatch.setattr(archives, "INTERNAL_LORE_SCOPE", "all")
    monkeypatch.setattr(archives, "INTERNAL_LORE_LINK_BASE", "https://internal.test/archive/")
    source = "internal_lore" if internal else "lore"
    base = "http://mirror.test:8081" if internal else "http://mirror.test:8080"
    canonical = "https://internal.test/archive" if internal else "https://lore.kernel.org"
    frame = pd.DataFrame({
        f"{source}_link": [base + "/all/patch@example.test/", base + ".evil/all/patch/", None],
        f"{source}_series_link": [base + "/all/cover@example.test/", "https://other.test/cover/", ""],
    })
    before = frame.copy()
    result = archives.normalize_report_links(frame)
    scope = "" if internal else "/all"
    assert result.loc[0, f"{source}_link"] == canonical + scope + "/patch@example.test/"
    assert result.loc[0, f"{source}_series_link"] == canonical + scope + "/cover@example.test/"
    assert result.loc[1, f"{source}_link"] == base + ".evil/all/patch/"
    assert result.loc[1, f"{source}_series_link"] == "https://other.test/cover/"
    assert pd.isna(result.loc[2, f"{source}_link"])
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("public_base", [None, "", 123])
def test_report_export_does_not_require_optional_archive_configuration(monkeypatch, public_base):
    monkeypatch.setattr(archives, "LORE_BASE", public_base)
    monkeypatch.setattr(archives, "INTERNAL_LORE_BASE", None)
    monkeypatch.setattr(archives, "INTERNAL_LORE_LINK_BASE", "https://internal.test/")
    frame = pd.DataFrame({"lore_link": [None, "https://other.test/patch/"],
                          "internal_lore_series_link": ["", "https://other.test/cover/"]})
    pd.testing.assert_frame_equal(archives.normalize_report_links(frame), frame)


def test_series_conversion_repairs_saved_public_mirror_links(tmp_path, monkeypatch):
    monkeypatch.setattr(archives, "LORE_BASE", "http://mirror.test/")
    source, output = tmp_path / "output.xlsx", tmp_path / "series.xlsx"
    pd.DataFrame([{"sha": "q", "headline": "patch", "status": "Not Upstreamed",
                   "lore_series_id": "cover@example.test",
                   "lore_series_link": "http://mirror.test/all/cover@example.test/"}]).to_excel(source, index=False)
    series_report.convert_to_series(source, output)
    assert pd.read_excel(output).loc[0, "Series Link"] == "https://lore.kernel.org/all/cover@example.test/"


@pytest.mark.parametrize("scheme,path", [
    ("http", "/linux-patch-review/all"),
    ("https", "/linux-patch-review/all"),
    ("http", "/lore/linux-patch-review/all"),
    ("https", "/lore/linux-patch-review/all"),
    ("https", "/lore/linux-patch-review"),
    ("http", "/linux-patch-review"),
])
def test_export_repairs_already_exported_serenity_links(monkeypatch, scheme, path):
    monkeypatch.setattr(archives, "INTERNAL_LORE_BASE", "http://mirror.test:8081/")
    monkeypatch.setattr(archives, "INTERNAL_LORE_SCOPE", "all")
    monkeypatch.setattr(archives, "INTERNAL_LORE_LINK_BASE", "http://serenity.test/linux-patch-review/")
    link = f"{scheme}://serenity.test{path}/patch@example.test/?x=1#reply"
    expected = "http://serenity.test/linux-patch-review/patch@example.test/?x=1#reply"
    frame = pd.DataFrame({"internal_lore_link": [link], "internal_lore_series_link": [link]})
    assert archives.normalize_report_links(frame).iloc[0].tolist() == [expected, expected]
    assert archives._internal_report_link("http://serenity.test.evil/linux-patch-review/all/patch/") == "http://serenity.test.evil/linux-patch-review/all/patch/"


def test_legacy_export_drops_unverified_closest_headlines_but_keeps_exact_policy():
    frame = pd.DataFrame({"score": [80, 100], "upstream closest headline": ["noise", "match"],
                          "upstream closest sha": ["wrong", "accepted"]})
    result = archives.report_frame(frame)
    assert "score" not in result
    assert pd.isna(result.loc[0, "upstream closest headline"])
    assert pd.isna(result.loc[0, "headline similarity"])
    assert result.loc[1, "upstream closest sha"] == "accepted"
    assert result.loc[1, "headline similarity"] == 100
    assert frame.loc[0, "upstream closest headline"] == "noise"


def test_raw_headline_retrieval_is_saved_but_not_exposed_as_a_recommendation():
    frame = pd.DataFrame({"advisory_headline_candidates": ['[{"headline": "unverified"}]'],
                          "advisory_bm25_candidates": ["[]"]})
    result = archives.report_frame(frame)
    assert "advisory_headline_candidates" not in result
    assert "advisory_headline_candidates" in frame
    assert result.loc[0, "advisory_bm25_candidates"] == "[]"


def test_readable_reports_hide_unselected_pools_but_preserve_checkpoint_evidence():
    ambiguous = '[{"sha":"other-panel","patch_similarity":0.7}]'
    supported = '[{"sha":"supported","patch_similarity":0.9}]'
    frame = pd.DataFrame({"upstream closest sha": [None, "supported"],
                          "upstream diff similarity": [None, 90],
                          "advisory_bm25_candidates": [ambiguous, supported],
                          "advisory_embedding_candidates": [ambiguous, supported]})
    result = archives.report_frame(frame)
    assert result.loc[0, "advisory_bm25_candidates"] == "[]"
    assert result.loc[0, "advisory_embedding_candidates"] == "[]"
    assert result.loc[1, "advisory_bm25_candidates"] == supported
    assert frame.loc[0, "advisory_bm25_candidates"] == ambiguous


@pytest.mark.parametrize("missing_metrics", [False, True])
def test_modern_merge_clears_stale_guesses_and_scores_without_losing_notes(tmp_path, missing_metrics):
    old, new, output = (tmp_path / name for name in ("old.xlsx", "new.xlsx", "merged.xlsx"))
    pd.DataFrame([{"sha": "q", "headline": "patch", "status": "Not Upstreamed", "score": 80,
                   "upstream closest sha": "unrelated", "upstream closest headline": "unrelated title",
                   "upstream diff similarity": 60, "upstream embedding cosine": 0.9,
                   "Developer Comments": "keep my review"}]).to_excel(old, index=False)
    incoming = pd.DataFrame([{"sha": "q", "headline": "patch", "status": "Not Upstreamed",
                   "headline similarity": None, "upstream closest sha": None, "upstream closest headline": None,
                   "upstream diff similarity": None, "upstream embedding cosine": None,
                   "advisory_bm25_candidates": '[{"sha":"other-panel"}]'}])
    if missing_metrics:
        incoming.drop(columns=["upstream diff similarity", "upstream embedding cosine"], inplace=True)
    incoming.to_excel(new, index=False)
    main(["merge-reports", str(old), str(new), "--output", str(output)])
    result = pd.read_excel(output)
    assert "score" not in result
    assert result.loc[0, "Developer Comments"] == "keep my review"
    assert result.loc[0, "advisory_bm25_candidates"] == "[]"
    for column in ("headline similarity", "upstream closest sha", "upstream closest headline",
                   "upstream diff similarity", "upstream embedding cosine"):
        assert pd.isna(result.loc[0, column])


def test_candidate_refresh_preserves_saved_passes_and_partial_ai(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    git = SimpleNamespace(rev_parse=lambda ref: ref)
    cache = checkpoint.Checkpoint(git, ("upstream", "fork", None), {4: "tag", 5: "candidates", 6: "AI"}, {})
    base = pd.DataFrame([{"sha": "q", "headline": "patch", "status": "+", "score": 70}])
    cache.save(4, base)
    cache.save(5, base)
    cache.save_partial(6, base.assign(type="Code", ai_classification_complete=True, lore_link="https://existing.test/patch"))
    updated = base.drop(columns="score").copy()
    for column in matching.CANDIDATE_FIELDS:
        updated[column] = "[]" if column.startswith("advisory_") else None
    updated["upstream closest sha"] = "supported"
    updated["upstream diff similarity"] = 75.0
    cache.refresh_candidates(5, updated, matching.CANDIDATE_FIELDS, matching.ADVISORY_SCHEMA, 5)
    loaded = checkpoint.Checkpoint(git, ("upstream", "fork", None), cache.passes, {})
    number, frame = loaded.load()
    assert number == 5 and loaded.saved_passes == [4, 5]
    assert frame is not None
    assert loaded.candidate_schema == matching.ADVISORY_SCHEMA
    assert frame.loc[0, "ai_classification_complete"]
    assert frame.loc[0, "type"] == "Code"
    assert frame.loc[0, "lore_link"] == "https://existing.test/patch"
    assert frame.loc[0, "upstream closest sha"] == "supported"
    assert "score" not in frame
    assert "score" in checkpoint.Checkpoint._frame(loaded.frames["4"]["frame"])


def test_completed_resume_refreshes_candidates_once_without_rerunning_ai(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    git = SimpleNamespace(rev_parse=lambda ref: ref, describe=lambda ref, **_: ref)
    config = SimpleNamespace(SKIP_PASSES=tuple(n for n in cli.pass_names() if n not in (1, 5)), EMBEDDING_BACKEND=None)
    monkeypatch.setattr(cli, "Repo", lambda _: SimpleNamespace(git=git))
    monkeypatch.setattr(cli, "load_local_config", lambda: config)
    monkeypatch.setattr(cli.embeddings, "checkpoint_settings", lambda _: [])
    calls = []
    frame = pd.DataFrame([{"sha": "q", "headline": "patch", "status": "+", "type": "saved"}])
    set_pass(monkeypatch, 1, lambda _, *_args: frame.copy())

    def candidates(df, *_):
        calls.append(5)
        for column in matching.CANDIDATE_FIELDS:
            df[column] = "" if column.startswith("advisory_") else None
        return df

    set_pass(monkeypatch, 5, candidates)
    args = SimpleNamespace(upstream_branch="upstream", forked_branch="fork", tag=None,
                           reset_checkpoint=None, resume=False, status=False)
    cli.main(args)
    saved = json.loads(next(checkpoint.CHECKPOINT_DIR.glob("*.json")).read_text())
    saved.pop("candidate_schema")
    next(checkpoint.CHECKPOINT_DIR.glob("*.json")).write_text(json.dumps(saved))
    args.resume = True
    cli.main(args)
    cli.main(args)
    assert calls == [5, 5]
    assert pd.read_csv("output.csv").loc[0, "type"] == "saved"
