# SPDX-License-Identifier: GPL-2.0-only
#
# Copyright (C) 2026 Texas Instruments Incorporated - https://www.ti.com/

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from upstream_tracker import archives, checkpoint, classification, cli, main, matching
from upstream_tracker.classification import classify_batch as real_classify_batch
from tests.pass_helpers import set_pass


def saved_checkpoint():
    path, = checkpoint.CHECKPOINT_DIR.glob("*.json")
    return path


@pytest.fixture
def run_tracker(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    git = MagicMock()
    git.rev_parse.side_effect = lambda name: name + "-sha"
    cfg = SimpleNamespace(SKIP_PASSES=tuple(number for number in cli.pass_names() if number not in (1, 2)))
    monkeypatch.setattr(cli, "Repo", lambda _: SimpleNamespace(git=git))
    monkeypatch.setattr(cli, "load_local_config", lambda: cfg)
    calls = []
    frame = pd.DataFrame({"sha": ["abc"], "status": ["+"], "headline": ["patch"]}, index=[10])

    def first(_, *_args):
        calls.append(1)
        return frame.copy()

    def second(df, *_args):
        assert df.equals(frame)
        calls.append(2)
        return df.assign(score=42)

    set_pass(monkeypatch, 1, first)
    set_pass(monkeypatch, 2, second)

    def run(*args):
        return main(["track", "upstream", "fork", *args])

    return run, calls, git, cfg


def test_resume_skips_finished_work_and_rewrites_reports(run_tracker, monkeypatch, tmp_path, capsys):
    run, calls, _, _ = run_tracker

    def interrupted(_, *_args):
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        set_pass(patch, 2, interrupted)
        with pytest.raises(RuntimeError, match="interrupted"):
            run()

    run("--status")
    assert "Pass 1" in capsys.readouterr().out
    assert not (tmp_path / "output.csv").exists()

    run("--resume")
    assert calls == [1, 2]
    report = tmp_path / "output.csv"
    expected = report.read_text()
    assert "Not Upstreamed" in expected
    report.unlink()
    run("--resume")
    assert calls == [1, 2]
    assert report.read_text() == expected

    run()
    assert calls == [1, 2, 1, 2]


def test_every_executed_pass_prints_a_summary_and_resume_does_not_replay_it(run_tracker, capsys):
    run, _, _, _ = run_tracker
    run()
    output = capsys.readouterr().out
    assert output.count("Remaining:") == 2
    assert output.index("=== Pass 1:") < output.index("Commits checked:") < output.index("=== Pass 2:")
    assert "UPSTREAM found:" in output
    run("--resume")
    assert "Remaining:" not in capsys.readouterr().out


def test_llm_preflight_runs_before_any_pass_and_not_for_status(run_tracker, monkeypatch):
    run, calls, _, cfg = run_tracker
    cfg.SKIP_PASSES = tuple(number for number in cli.pass_names() if number not in (1, 6))
    cfg.ANTHROPIC_BASE_URL = "https://local.invalid"
    cfg.LLM_API_KEY = "test"
    cfg.LLM_MODEL = "test"
    cfg.CLASSIFICATION_TYPES = {"Code": "Source files"}
    cfg.CLASSIFICATION_COMPONENTS = {"Core": "Core code"}
    preflights = []
    monkeypatch.setattr(cli.classification, "preflight", lambda: preflights.append(list(calls)))
    set_pass(monkeypatch, 6, lambda df, config, checkpoint: df)
    run("--status")
    assert preflights == []
    run()
    assert preflights == [[]]
    run("--resume")
    assert preflights == [[]]


def test_failed_llm_preflight_stops_before_any_pass(run_tracker, monkeypatch):
    run, calls, _, cfg = run_tracker
    cfg.SKIP_PASSES = tuple(number for number in cli.pass_names() if number not in (1, 6))
    cfg.ANTHROPIC_BASE_URL = "https://local.invalid"
    cfg.LLM_API_KEY = "test"
    cfg.LLM_MODEL = "test"
    cfg.CLASSIFICATION_TYPES = {"Code": "Source files"}
    cfg.CLASSIFICATION_COMPONENTS = {"Core": "Core code"}
    def fail():
        raise SystemExit("preflight failed")
    monkeypatch.setattr(cli.classification, "preflight", fail)
    with pytest.raises(SystemExit, match="preflight failed"):
        run()
    assert calls == []


@pytest.mark.parametrize(("target", "rerun"), [("0", [1, 2]), ("1", [2])])
def test_reset_moves_between_saved_passes_without_running_them(run_tracker, tmp_path, capsys, target, rerun):
    run, calls, _, _ = run_tracker
    run()
    calls.clear()
    capsys.readouterr()
    report = tmp_path / "output.csv"
    expected = report.read_text()
    report.unlink()

    run("--reset-checkpoint", target)
    run("--status")
    status = capsys.readouterr().out
    assert ("Checkpoint: before pass 1" if target == "0" else "Checkpoint: Pass 1") in status
    assert "Saved passes: 1, 2" in status
    assert not calls
    assert not report.exists()

    run("--reset-checkpoint", "2")
    run("--resume")
    assert not calls
    assert report.read_text() == expected

    run("--reset-checkpoint", target)
    run("--resume")
    assert calls == rerun
    assert report.read_text() == expected


def test_reset_refuses_unavailable_passes_without_changing_checkpoint(run_tracker, monkeypatch):
    run, _, git, _ = run_tracker

    with pytest.raises(SystemExit, match="No matching checkpoint"):
        run("--reset-checkpoint", "0")

    def interrupted(_, *_args):
        raise RuntimeError("interrupted")

    set_pass(monkeypatch, 2, interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        run()

    path = saved_checkpoint()
    original = path.read_bytes()
    with pytest.raises(SystemExit, match="No saved checkpoint after pass 2"):
        run("--reset-checkpoint", "2")
    with pytest.raises(SystemExit, match="Pass 3 is skipped"):
        run("--reset-checkpoint", "3")
    git.rev_parse.side_effect = lambda name: name + "-new"
    with pytest.raises(SystemExit, match="No matching checkpoint"):
        run("--reset-checkpoint", "1")
    assert path.read_bytes() == original


def test_rewound_resume_discards_superseded_checkpoints(run_tracker, monkeypatch, capsys):
    run, _, _, cfg = run_tracker
    cfg.SKIP_PASSES = tuple(number for number in cli.pass_names() if number not in (1, 2, 3))
    set_pass(monkeypatch, 3, lambda df, *_: df)
    run()
    run("--reset-checkpoint", "1")

    def interrupted(_, *_args):
        raise RuntimeError("interrupted")

    set_pass(monkeypatch, 3, interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        run("--resume")

    run("--status")
    assert "Saved passes: 1, 2\n" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="No saved checkpoint after pass 3"):
        run("--reset-checkpoint", "3")


def test_completed_checkpoints_survive_other_comparisons(run_tracker, capsys):
    run, calls, git, _ = run_tracker
    run()
    original = saved_checkpoint()
    contents = original.read_bytes()

    git.rev_parse.side_effect = lambda name: name + "-new"
    run("--resume")
    assert len(list(checkpoint.CHECKPOINT_DIR.glob("*.json"))) == 2
    assert original.read_bytes() == contents
    assert calls == [1, 2, 1, 2]

    git.rev_parse.side_effect = lambda name: name + "-sha"
    run("--resume")
    assert calls == [1, 2, 1, 2]
    assert "Resuming after pass 2" in capsys.readouterr().out


@pytest.mark.parametrize("first_affected", [3, 5, 10, 11])
def test_resume_reuses_passes_before_headline_prefix_change(run_tracker, monkeypatch, first_affected):
    run, calls, _, cfg = run_tracker
    selected = {1, 2, 9, 12}
    selected.update(n for n in (3, 5, 10, 11) if n >= first_affected)
    cfg.SKIP_PASSES = tuple(n for n in cli.pass_names() if n not in selected)
    monkeypatch.setattr(matching, "HEADLINE_PREFIXES", ("OLD:",))
    for number in sorted(selected - {1, 2}):
        def record_pass(df, *_args, number=number):
            calls.append(number)
            return df

        set_pass(monkeypatch, number, record_pass)

    run()
    assert calls == sorted(selected)
    calls.clear()
    monkeypatch.setattr(matching, "HEADLINE_PREFIXES", ("NEW:",))
    run("--resume")
    assert calls == sorted(n for n in selected if n >= first_affected)


@pytest.mark.parametrize(
    ("setting", "value", "last_reusable", "rerun"),
    [
        ("INTERNAL_LORE_BASE", "https://internal.invalid", 8, [9, 10, 11, 12]),
        ("INTERNAL_LORE_PATCH_PREFIX", "new-prefix", 10, [11, 12]),
        ("INTERNAL_LORE_BRANCH_TAG_PATTERN", r"release-{major}[.]{minor}", 10, [11, 12]),
    ],
)
def test_resume_rewinds_completed_run_after_internal_lore_config_changes(
    run_tracker, monkeypatch, tmp_path, capsys, setting, value, last_reusable, rerun,
):
    run, calls, _, cfg = run_tracker
    cfg.SKIP_PASSES = (3, 4, 5, 6, 7)
    monkeypatch.setattr(archives, "INTERNAL_LORE_BASE", None)
    monkeypatch.setattr(archives, "INTERNAL_LORE_PATCH_PREFIX", "")
    monkeypatch.setattr(archives, "INTERNAL_LORE_BRANCH_TAG_PATTERN", "")
    for number in (8, 9, 10, 11, 12):
        def archive_pass(df, *_args, number=number):
            assert df.loc[10, "status"] == "Not Upstreamed"
            assert f"pass {number}" not in df
            calls.append(number)
            df[f"pass {number}"] = str(getattr(archives, setting))
            return df

        set_pass(monkeypatch, number, archive_pass)

    run()
    assert (tmp_path / "output.xlsx").exists()
    original = saved_checkpoint()
    calls.clear()

    monkeypatch.setattr(archives, setting, value)
    run("--status")
    assert f"Checkpoint: Pass {last_reusable} " in capsys.readouterr().out
    assert not calls
    run("--resume")
    assert calls == rerun
    assert saved_checkpoint() == original
    report = pd.read_csv(tmp_path / "output.csv")
    assert report.loc[0, f"pass {last_reusable}"] != value
    assert report.loc[0, "pass 11"] == value


def test_delete_all_checkpoints_leaves_reports_and_other_caches(run_tracker, monkeypatch, tmp_path, capsys):
    run, calls, git, _ = run_tracker
    run()
    git.rev_parse.side_effect = lambda name: name + "-new"
    run()
    snapshots = list(checkpoint.CHECKPOINT_DIR.glob("*.json"))
    legacy = checkpoint.CACHE_DIR / "checkpoint.json"
    legacy.touch()
    other = (
        checkpoint.CACHE_DIR / "model",
        checkpoint.CHECKPOINT_DIR / "notes.json",
        tmp_path / "output.csv",
        tmp_path / "output.xlsx",
    )
    for path in other:
        path.touch()

    def unexpected(*_):
        pytest.fail("Deleting checkpoints should not load the config or open Git")

    monkeypatch.setattr(cli, "load_local_config", unexpected)
    monkeypatch.setattr(cli, "Repo", unexpected)
    calls.clear()
    capsys.readouterr()
    main(["track", "--delete-all-checkpoints"])
    assert not calls
    assert "Deleted 3 checkpoint file(s)" in capsys.readouterr().out
    assert not any(path.exists() for path in (*snapshots, legacy))
    assert all(path.exists() for path in other)
    main(["track", "--delete-all-checkpoints"])
    assert "Deleted 0 checkpoint file(s)" in capsys.readouterr().out


def test_delete_checkpoints_does_not_follow_symlinked_cache(run_tracker, tmp_path):
    other_dir = tmp_path / "elsewhere"
    other_dir.mkdir()
    snapshot = other_dir / ("a" * 64 + ".json")
    snapshot.touch()
    checkpoint.CACHE_DIR.mkdir()
    checkpoint.CHECKPOINT_DIR.symlink_to(other_dir, target_is_directory=True)

    with pytest.raises(SystemExit, match="Checkpoint directory is a symlink"):
        main(["track", "--delete-all-checkpoints"])
    assert snapshot.exists()


@pytest.mark.parametrize("args", [
    ["--delete-all-checkpoints", "upstream", "fork"],
    ["--delete-all-checkpoints", "--resume"],
    ["--delete-all-checkpoints", "--status"],
    ["--delete"],
    ["--resume", "upstream"],
])
def test_checkpoint_cli_rejects_invalid_invocations(args):
    with pytest.raises(SystemExit) as error:
        main(["track", *args])
    assert error.value.code == 2


def test_resume_starts_fresh_when_checkpoint_is_invalid(run_tracker):
    run, calls, _, _ = run_tracker
    run()
    saved_checkpoint().write_text('{"pass":')
    run("--resume")
    assert calls == [1, 2, 1, 2]


def test_reordering_passes_updates_execution_help_and_checkpoint_identity(run_tracker, monkeypatch, capsys):
    run, calls, _, cfg = run_tracker
    cfg.SKIP_PASSES = tuple(n for n in cli.pass_names() if n not in (1, 2, 3))

    def third(df, *_):
        calls.append(3)
        return df

    set_pass(monkeypatch, 3, third)
    run()
    original = cli.PASSES.copy()
    monkeypatch.setattr(cli, "PASSES", [original[0], original[2], original[1], *original[3:]])
    capsys.readouterr()
    run("--status")
    assert "Checkpoint: Pass 1" in capsys.readouterr().out
    calls.clear()
    run("--resume")
    assert calls == [3, 2]

    with pytest.raises(SystemExit) as error:
        main(["track", "--help"])
    assert error.value.code == 0
    help_text = capsys.readouterr().out
    assert f"2: {original[2][0]}" in help_text
    assert f"3: {original[1][0]}" in help_text


@pytest.mark.parametrize("change", ["commit", "config", "passes", "invalid"])
def test_resume_starts_fresh_when_checkpoint_no_longer_matches(run_tracker, monkeypatch, change):
    run, calls, git, cfg = run_tracker
    run()
    if change == "commit":
        git.rev_parse.side_effect = lambda name: name + "-new"
    elif change == "config":
        monkeypatch.setattr(archives, "LORE_BASE", "https://other.invalid")
    elif change == "passes":
        cfg.SKIP_PASSES = tuple(number for number in cli.pass_names() if number != 1)
    else:
        saved_checkpoint().write_text('{"key":')

    run("--resume")
    assert calls == ([1, 2] if change in ("passes", "config") else [1, 2, 1, 2])


def test_checkpoint_write_is_atomic_and_preserves_previous_pass(run_tracker, monkeypatch):
    run, _, _, _ = run_tracker
    run()
    path = saved_checkpoint()
    original = path.read_bytes()

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(checkpoint.os, "replace", fail)
    with pytest.raises(SystemExit, match="Cannot reset checkpoint: disk full"):
        run("--reset-checkpoint", "1")
    assert path.read_bytes() == original
    run()
    assert saved_checkpoint().read_bytes() == original
    assert set(saved_checkpoint().parent.iterdir()) == {
        saved_checkpoint(), saved_checkpoint().parent / "pass-1", saved_checkpoint().parent / "pass-2",
    }
    assert json.loads(original)["pass"] == 2


def test_resume_finalizes_status_when_author_extraction_is_skipped(run_tracker, monkeypatch):
    run, calls, _, cfg = run_tracker
    lore = next(number for number, name in cli.pass_names().items() if name == "Lore Search")
    cfg.SKIP_PASSES = tuple(number for number in cli.pass_names() if number not in (1, 2, lore))

    def search(df, *_args):
        assert df.loc[10, "status"] == "Not Upstreamed"
        calls.append(lore)
        return df

    with monkeypatch.context() as patch:
        def interrupted(_, *_args):
            raise RuntimeError("interrupted")
        set_pass(patch, lore, interrupted)
        with pytest.raises(RuntimeError, match="interrupted"):
            run()

    set_pass(monkeypatch, lore, search)
    run("--resume")
    assert calls == [1, 2, lore]


def test_dig_passes_run_before_lore_searches_and_can_be_skipped(run_tracker, monkeypatch):
    run, calls, _, cfg = run_tracker
    cfg.SKIP_PASSES = (2, 3, 4, 5, 6, 7)
    for number in (8, 9, 10, 11, 12):
        def archive_pass(df, *_args, number=number):
            assert df.loc[10, "status"] == "Not Upstreamed"
            calls.append(number)
            return df

        set_pass(monkeypatch, number, archive_pass)

    run()
    assert calls == [1, 8, 9, 10, 11, 12]
    calls.clear()

    cfg.SKIP_PASSES += (8, 9)
    run("--resume")
    assert calls == [10, 11, 12]


@pytest.fixture
def ai_tracker(run_tracker, monkeypatch):
    monkeypatch.setattr(classification, "CLASSIFICATION_WORKERS", 1)
    run, calls, git, cfg = run_tracker
    cfg.SKIP_PASSES = tuple(number for number in cli.pass_names() if number not in (1, 6))
    cfg.ANTHROPIC_BASE_URL = "https://local.invalid"
    cfg.LLM_API_KEY = "test"
    cfg.LLM_MODEL = "test"
    cfg.CLASSIFICATION_TYPES = {"Code": "Source files"}
    cfg.CLASSIFICATION_COMPONENTS = {"Core": "Core code"}
    frame = pd.DataFrame({
        "sha": [f"sha-{n}" for n in range(46)],
        "status": ["+"] * 45 + ["-"],
        "headline": [f"patch {n}" for n in range(46)],
    }, index=range(100, 146))

    def first(_, *_args):
        calls.append(1)
        return frame.copy()

    batches = []

    def classify(commits, _git, categories):
        batches.append([sha for sha, _ in commits])
        return [("Unknown", "Unknown") if sha == "sha-0" else ("Code", "Core") for sha, _ in commits]

    set_pass(monkeypatch, 1, first)
    monkeypatch.setattr(classification, "Repo", lambda _: SimpleNamespace(git=git))
    monkeypatch.setattr(classification, "preflight", lambda: None)
    monkeypatch.setattr(classification, "classify_batch", classify)
    return run, calls, cfg, batches


def interrupt_classification(run, batches, monkeypatch):
    classify = classification.classify_batch

    def interrupted(*args):
        if len(batches) == 1:
            raise KeyboardInterrupt
        return classify(*args)

    with monkeypatch.context() as patch:
        patch.setattr(classification, "classify_batch", interrupted)
        with pytest.raises(KeyboardInterrupt):
            run()


def test_reordered_classification_saves_partial_progress_at_its_new_number(ai_tracker, monkeypatch):
    run, _, cfg, batches = ai_tracker
    passes = cli.PASSES.copy()
    passes[4], passes[5] = passes[5], passes[4]
    monkeypatch.setattr(cli, "PASSES", passes)
    cfg.SKIP_PASSES = tuple(n for n in cli.pass_names() if n not in (1, 5))
    interrupt_classification(run, batches, monkeypatch)
    saved = json.loads(saved_checkpoint().read_text())
    assert saved["partial"]["pass"] == 5
    run("--resume")
    assert len(batches) == 3


def test_ai_resume_keeps_completed_batches_including_unknown(ai_tracker, monkeypatch, capsys):
    run, calls, _, batches = ai_tracker
    interrupt_classification(run, batches, monkeypatch)
    saved = json.loads(saved_checkpoint().read_text())
    assert saved["pass"] == 1
    assert saved["partial"]["pass"] == 6
    partial = checkpoint.Checkpoint._frame(saved["partial"]["frame"])
    assert partial.loc[100, "type"] == "Unknown"
    assert (partial.loc[101:119, "type"] == "Code").all()
    assert (partial.loc[120:, "type"] == "").all()
    reports = saved_checkpoint().parent / "pass-6"
    csv = pd.read_csv(reports / "output.csv", index_col=0, keep_default_na=False)
    excel = pd.read_excel(reports / "output.xlsx", index_col=0, keep_default_na=False)
    pd.testing.assert_frame_equal(csv, partial)
    pd.testing.assert_frame_equal(excel, partial)
    assert (saved_checkpoint().parent / "pass-1" / "output.xlsx").exists()
    run("--status")
    assert "Partial checkpoint: Pass 6" in capsys.readouterr().out
    assert len(batches) == 1

    run("--resume")
    assert calls == [1]
    assert batches == [[f"sha-{n}" for n in range(start, min(start + 20, 45))] for start in (0, 20, 40)]
    saved = json.loads(saved_checkpoint().read_text())
    assert saved["pass"] == 6
    assert saved["partial"] is None
    final = checkpoint.Checkpoint._frame(saved["frames"]["6"]["frame"])
    assert final.loc[100, "type"] == "Unknown"
    assert (final.loc[101:144, "type"] == "Code").all()
    assert final.loc[145, "type"] == ""
    run("--resume")
    assert len(batches) == 3


@pytest.mark.parametrize("restart", ["fresh", "reset", "model", "labels"])
def test_ai_partial_progress_is_not_reused_after_restart(ai_tracker, monkeypatch, restart):
    run, calls, cfg, batches = ai_tracker
    interrupt_classification(run, batches, monkeypatch)
    if restart == "reset":
        run("--reset-checkpoint", "1")
        assert json.loads(saved_checkpoint().read_text())["partial"] is None
    elif restart == "model":
        cfg.LLM_MODEL = "changed"
    elif restart == "labels":
        cfg.CLASSIFICATION_TYPES["Docs"] = "Documentation"
    run(*([] if restart == "fresh" else ["--resume"]))
    assert batches[0] == batches[1]
    assert len(batches) == 4
    assert calls == ([1, 1] if restart == "fresh" else [1])


def test_ai_partial_checkpoint_write_failure_preserves_last_batch(ai_tracker, monkeypatch, capsys):
    run, _, _, batches = ai_tracker
    interrupt_classification(run, batches, monkeypatch)
    original = saved_checkpoint().read_bytes()
    classify = classification.classify_batch

    def interrupted(*args):
        if len(batches) == 2:
            raise KeyboardInterrupt
        return classify(*args)

    def fail(*args):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint.os, "replace", fail)
        patch.setattr(classification, "classify_batch", interrupted)
        with pytest.raises(KeyboardInterrupt):
            run("--resume")
    assert "could not save checkpoint: disk full" in capsys.readouterr().out
    assert saved_checkpoint().read_bytes() == original
    assert set(saved_checkpoint().parent.iterdir()) == {
        saved_checkpoint(), saved_checkpoint().parent / "pass-1", saved_checkpoint().parent / "pass-6",
    }


def test_failed_ai_batch_is_not_saved_as_unknown(ai_tracker, monkeypatch):
    run, _, _, batches = ai_tracker
    classify = classification.classify_batch
    llm_calls = []

    def empty(*args, **kwargs):
        llm_calls.append(1)
        return None

    def fail_second(commits, git, categories):
        if batches:
            return real_classify_batch(commits, git, categories)
        return classify(commits, git, categories)

    monkeypatch.setattr(classification, "llm_call", empty)
    monkeypatch.setattr(classification, "classify_batch", fail_second)
    with pytest.raises(SystemExit, match="failed after 3 attempts"):
        run()
    assert llm_calls == [1, 1, 1]
    saved = json.loads(saved_checkpoint().read_text())
    partial = checkpoint.Checkpoint._frame(saved["partial"]["frame"])
    assert (partial.loc[120:, "type"] == "").all()
