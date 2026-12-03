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

import sys
import shutil
import subprocess
from pathlib import Path
from multiprocessing import Pool, get_all_start_methods, get_context
import os
import re

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from git import Repo as GitRepo
from unittest.mock import patch, MagicMock
import importlib
import pandas as pd
import upstream_tracker.git_analysis as git_analysis
import upstream_tracker.matching as matching
import upstream_tracker.classification as classification
import upstream_tracker.utils as tracker_utils
from types import SimpleNamespace

with patch.object(tracker_utils, "load_local_config", return_value=None):
    import upstream_tracker.archives as archives

from upstream_tracker import main, patch_similarity

tracker = importlib.import_module("upstream_tracker.cli")


def _git_patch(monkeypatch, old="old", new="new"):
    diff = ("diff --git a/file b/file\n--- a/file\n+++ b/file\n@@ -1 +1 @@ configure()\n"
            f"-{old}\n+{new}\n")
    monkeypatch.setattr(patch_similarity, "read_diff", lambda *args: (diff.encode(), False))
    return diff, patch_similarity.parse(diff), patch_similarity.stable_patch_id(diff)


def isolated_project(tmp_path, config_source=None):
    project = Path(__file__).resolve().parents[1]
    app = tmp_path / "app"
    app.mkdir()
    shutil.copy2(project / "upstream-tracker.py", app)
    shutil.copytree(
        project / "upstream_tracker",
        app / "upstream_tracker",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    if config_source is not None:
        (app / "config.py").write_text(config_source)

    external = tmp_path / "external"
    external.mkdir()
    (external / "config.py").write_text("raise RuntimeError('WRONG_REPOSITORY_CONFIG')\n")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(app) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    for name in ("LORE_BASE", "LORE_SCOPE", "INTERNAL_LORE_BASE", "INTERNAL_LORE_SCOPE", "INTERNAL_LORE_PATCH_PREFIX", "INTERNAL_LORE_LINK_BASE"):
        env.pop(name, None)
    return app, external, env


def run_fixture_python(app, external, env, arguments):
    return subprocess.run(
        [sys.executable, *arguments],
        cwd=external,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


class TestImportSafety:
    def test_import_does_not_parse_arguments_or_open_repository(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["upstream-tracker.py", "--not-a-real-option"])
        with patch("git.Repo") as mock_repo:
            importlib.reload(tracker)
            mock_repo.assert_not_called()


class TestMainPassExecution:
    def test_pass_one_uses_configured_branches(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            sys, "argv", ["upstream-tracker.py", "track", "upstream", "fork"]
        )
        git = MagicMock()
        git.describe.side_effect = lambda branch, **kwargs: branch
        git.rev_parse.side_effect = lambda branch: branch + "-sha"
        monkeypatch.setattr(tracker, "Repo", MagicMock(return_value=MagicMock(git=git)))
        monkeypatch.setattr(tracker, "load_local_config", lambda: SimpleNamespace(SKIP_PASSES=tuple(number for number in tracker.pass_names() if number != 1)))
        monkeypatch.setattr(pd.DataFrame, "to_csv", lambda *a, **kw: None)
        monkeypatch.setattr(pd.DataFrame, "to_excel", lambda *a, **kw: None)
        with patch.object(
            git_analysis,
            "git_cherry_to_pandas",
            return_value=pd.DataFrame({"status": ["+"], "sha": ["sha"]}),
        ) as cherry:
            main()
        cherry.assert_called_once_with("upstream", "fork", git)


class TestStripPatchPrefix:
    def test_adjacent_tags_and_plain_label(self):
        assert archives.strip_patch_prefix("[releaseU26.01][PATCHv2 1/3] arm: fix") == "arm: fix"
        assert archives.strip_patch_prefix("[releaseU26.01] TEAM: board: update") == "TEAM: board: update"

    def test_strips_simple_patch(self):
        assert (
            archives.strip_patch_prefix("[PATCH] arm: dts: fix something")
            == "arm: dts: fix something"
        )

    def test_strips_numbered_patch(self):
        assert (
            archives.strip_patch_prefix("[PATCH 1/3] arm: dts: fix") == "arm: dts: fix"
        )

    def test_strips_rfc_patch(self):
        assert (
            archives.strip_patch_prefix("[RFC PATCH 3/3] arm: dts: soc-board: Add bootph")
            == "arm: dts: soc-board: Add bootph"
        )

    def test_strips_versioned_patch(self):
        assert (
            archives.strip_patch_prefix("[PATCH v2 1/5] driver: update")
            == "driver: update"
        )

    def test_no_prefix(self):
        assert archives.strip_patch_prefix("no prefix here") == "no prefix here"

    def test_strips_re_prefix(self):
        assert archives.strip_patch_prefix("Re: [PATCH v2] arm: fix") == "arm: fix"

    def test_strips_nested_re_prefix(self):
        assert (
            archives.strip_patch_prefix("Re: Re: Re: [PATCH v3] arm: fix") == "arm: fix"
        )

    def test_strips_fwd_prefix(self):
        assert archives.strip_patch_prefix("Fwd: [PATCH] arm: fix") == "arm: fix"

    def test_strips_fwd_re_combo(self):
        assert archives.strip_patch_prefix("Fwd: Re: [PATCH v2] arm: fix") == "arm: fix"

    def test_strips_net_next_variant(self):
        assert (
            archives.strip_patch_prefix("[PATCH net-next v7 02/16] net: build socket")
            == "net: build socket"
        )

    def test_strips_resend_variant(self):
        assert (
            archives.strip_patch_prefix("[PATCH RESEND v2 01/10] dmaengine: fix")
            == "dmaengine: fix"
        )


class TestGetPatchVersion:
    def test_compact_version_stays_inside_tags(self):
        assert archives.get_patch_version("[releaseU26.01][PATCHv2 1/3] arm: fix") == 2
        assert archives.get_patch_version("[PATCH] arm: fix v9 configuration") == 1

    def test_extracts_v2(self):
        assert archives.get_patch_version("[PATCH v2 1/3] arm: fix") == 2

    def test_extracts_v7(self):
        assert archives.get_patch_version("[PATCH v7 7/8] drm/display-controller: Update") == 7

    def test_default_v1_no_version(self):
        assert archives.get_patch_version("[PATCH 1/3] arm: fix") == 1

    def test_default_v1_simple_patch(self):
        assert archives.get_patch_version("[PATCH] arm: fix") == 1

    def test_rfc_patch_version(self):
        assert archives.get_patch_version("[RFC PATCH v5 4/6] drm/display-controller: Add") == 5

    def test_net_next_version(self):
        assert archives.get_patch_version("[PATCH net-next v7 02/16] net: build") == 7

    def test_resend_version(self):
        assert archives.get_patch_version("[PATCH RESEND v2 01/10] dmaengine: fix") == 2

    def test_re_prefix_version(self):
        assert archives.get_patch_version("Re: [PATCH v3 1/2] arm: fix") == 3


class TestFilterLatestVersions:
    def test_new_posting_outranks_older_higher_revision(self):
        results = [
            {"subject": "[PATCH v4 1/2] FROMLIST: board: fix", "date": "2025-01-31T00:00:00Z", "url": "old"},
            {"subject": "[releaseU26.01 PATCH v1 1/2] PENDING: board: fix", "date": "2026-02-10T00:00:00Z", "url": "new"},
        ]
        assert archives.filter_latest_versions(results) == [results[1]]

    def test_equal_dates_use_revision(self):
        results = [
            {"subject": "[PATCHv2] fix", "date": "2026-02-10T00:00:00Z"},
            {"subject": "[PATCHv3] fix", "date": "2026-02-10T00:00:00Z"},
        ]
        assert archives.filter_latest_versions(results) == [results[1]]

    def test_configured_branch_tag_preference(self, monkeypatch):
        monkeypatch.setattr(
            archives, "INTERNAL_LORE_BRANCH_TAG_PATTERN",
            r"\brelease[a-z]{0,1}\s?{major}\.{minor}(?!\d)",
        )
        results = [
            {"subject": "[releaseU26.01 PATCH RESEND 2/2] PENDING: board: fix", "date": "2026-05-05T00:00:00Z"},
            {"subject": "[releaseU25.01 PATCH 2/3] PENDING: board: fix", "date": "2026-05-12T00:00:00Z"},
            {"subject": "[other PATCH] board: fix", "date": "2026-06-01T00:00:00Z"},
        ]
        tag = archives.branch_tag_pattern("origin/project-u-boot-2026.01")
        assert archives.filter_latest_versions(results, tag) == [results[0]]
        assert archives.filter_latest_versions(results) == [results[2]]

    @pytest.mark.parametrize(("branch", "subject", "matches"), [
        ("project-u-boot-2026.01", "[PATCH releaseU2026.01 6/8]", True),
        ("project-u-boot-2026.01", "[releaseU26.01][PATCHv2 3/3]", True),
        ("project-u-boot-2026.01", "[releaseU26.011 PATCH]", False),
        ("project-u-boot-2026.01", "[releaseU25.01 PATCH]", False),
        ("project-linux-6.12.y", "[releaseL6.12 PATCH v4 0/8]", True),
        ("project-linux-6.12.y", "[releaseL6.1 PATCH]", False),
    ])
    def test_configured_branch_tag_pattern(self, monkeypatch, branch, subject, matches):
        monkeypatch.setattr(
            archives, "INTERNAL_LORE_BRANCH_TAG_PATTERN",
            r"\brelease[a-z]{0,1}\s?{major}\.{minor}(?!\d)",
        )
        assert bool(re.search(archives.branch_tag_pattern(branch), subject, re.IGNORECASE)) is matches

    def test_branch_without_version_has_no_preference(self, monkeypatch):
        monkeypatch.setattr(
            archives, "INTERNAL_LORE_BRANCH_TAG_PATTERN",
            r"\brelease[a-z]{0,1}\s?{major}\.{minor}(?!\d)",
        )
        assert archives.branch_tag_pattern("upstream-next") == ""

    def test_empty_results(self):
        assert archives.filter_latest_versions([]) == []
        assert archives.filter_latest_versions(None) is None

    def test_keeps_higher_version(self):
        results = [
            {"subject": "[PATCH v1 1/3] drm/display-controller: Power up PM domains", "url": "v1"},
            {"subject": "[PATCH v2 1/3] drm/display-controller: Power up PM domains", "url": "v2"},
        ]
        filtered = archives.filter_latest_versions(results)
        assert len(filtered) == 1
        assert filtered[0]["url"] == "v2"

    def test_collapses_re_replies(self):
        results = [
            {"subject": "[PATCH v3 2/3] drm/display-controller: Power up", "url": "v3"},
            {"subject": "Re: [PATCH v3 2/3] drm/display-controller: Power up", "url": "re-v3"},
            {
                "subject": "Re: Re: [PATCH v3 2/3] drm/display-controller: Power up",
                "url": "re-re-v3",
            },
        ]
        filtered = archives.filter_latest_versions(results)
        assert len(filtered) == 1

    def test_keeps_v3_over_v2_with_re_replies(self):
        results = [
            {"subject": "[PATCH v3 2/3] drm/display-controller: Power up", "url": "v3"},
            {"subject": "Re: [PATCH v3 2/3] drm/display-controller: Power up", "url": "re-v3"},
            {"subject": "Re: [PATCH v2 2/3] drm/display-controller: Power up", "url": "re-v2"},
            {"subject": "[PATCH v2 2/3] drm/display-controller: Power up", "url": "v2"},
        ]
        filtered = archives.filter_latest_versions(results)
        assert len(filtered) == 1
        assert archives.get_patch_version(filtered[0]["subject"]) == 3

    def test_different_patches_preserved(self):
        results = [
            {"subject": "[PATCH v2 09/11] drm/display-controller: IRQ code cleanup", "url": "irq"},
            {
                "subject": "[PATCH v7 7/8] drm/display-controller: Update encoder/bridge",
                "url": "encoder",
            },
            {
                "subject": "[PATCH v4 6/7] drm/display-controller: Move to newer connector",
                "url": "connector",
            },
        ]
        filtered = archives.filter_latest_versions(results)
        assert len(filtered) == 3

    def test_handles_dict_subject_html(self):
        results = [
            {
                "subject": {
                    "#text": "[PATCH 7/7] drm/display-controller: Rename lock",
                    "@_type": "html",
                },
                "url": "html",
            },
            {"subject": "[PATCH v2 1/5] arm64: dts: board: Add memory pool", "url": "v2"},
        ]
        filtered = archives.filter_latest_versions(results)
        assert len(filtered) == 2

    def test_skips_empty_subject(self):
        results = [
            {"subject": "", "url": "empty"},
            {"subject": None, "url": "none"},
            {"subject": "[PATCH v1] Valid patch", "url": "valid"},
        ]
        filtered = archives.filter_latest_versions(results)
        assert len(filtered) == 1
        assert filtered[0]["url"] == "valid"

    def test_real_cli_data_irq_cleanup(self):
        results = [
            {"subject": "[PATCH 09/10] drm/display-controller: IRQ code cleanup", "url": "v1"},
            {"subject": "[PATCH v2 09/11] drm/display-controller: IRQ code cleanup", "url": "v2"},
        ]
        filtered = archives.filter_latest_versions(results)
        assert len(filtered) == 1
        assert archives.get_patch_version(filtered[0]["subject"]) == 2

    def test_real_cli_data_encoder_bridge(self):
        results = [
            {
                "subject": "[PATCH v6 7/8] drm/display-controller: Update encoder/bridge chain connect model",
                "url": "v6",
            },
            {
                "subject": "[PATCH v7 7/8] drm/display-controller: Update encoder/bridge chain connect model",
                "url": "v7",
            },
        ]
        filtered = archives.filter_latest_versions(results)
        assert len(filtered) == 1
        assert archives.get_patch_version(filtered[0]["subject"]) == 7

    def test_real_cli_data_connector_model_multi_version(self):
        results = [
            {
                "subject": "[PATCH 1/5] drm/display-controller: Move to newer connector model",
                "url": "v1",
            },
            {
                "subject": "[PATCH v2 5/6] drm/display-controller: Move to newer connector model",
                "url": "v2",
            },
            {
                "subject": "[PATCH v3 5/6] drm/display-controller: Move to newer connector model",
                "url": "v3",
            },
            {
                "subject": "[PATCH v4 6/7] drm/display-controller: Move to newer connector model",
                "url": "v4",
            },
        ]
        filtered = archives.filter_latest_versions(results)
        assert len(filtered) == 1
        assert archives.get_patch_version(filtered[0]["subject"]) == 4

    def test_fwd_prefix_collapsed(self):
        results = [
            {"subject": "[PATCH v2] Important fix", "url": "v2"},
            {"subject": "Fwd: [PATCH v2] Important fix", "url": "fwd"},
            {"subject": "Fwd: Re: [PATCH v1] Important fix", "url": "fwd-re-v1"},
        ]
        filtered = archives.filter_latest_versions(results)
        assert len(filtered) == 1
        assert archives.get_patch_version(filtered[0]["subject"]) == 2


class TestArchiveOptIn:
    def test_missing_local_config_ignores_external_config(self, tmp_path):
        app, external, env = isolated_project(tmp_path)
        commands = [
            [str(app / "upstream-tracker.py"), "--help"],
            ["-m", "upstream_tracker", "--help"],
            [str(app / "upstream-tracker.py"), "series-report", "--help"],
        ]
        for arguments in commands:
            result = run_fixture_python(app, external, env, arguments)
            assert result.returncode == 0, result.stdout + result.stderr

        probe = run_fixture_python(
            app, external, env,
            ["-c", "import upstream_tracker.archives as a; assert a.local_config is None"],
        )
        assert probe.returncode == 0, probe.stdout + probe.stderr

    def test_entrypoints_load_tracker_root_config_not_cwd_or_sys_modules(self, tmp_path):
        app_config = "LORE_BASE = 'https://tracker.example'\nINTERNAL_LORE_BASE = 'https://internal.tracker.example'\nINTERNAL_LORE_LINK_BASE = 'https://links.tracker.example'\n"
        app, external, env = isolated_project(tmp_path, app_config)
        for arguments in [
            [str(app / "upstream-tracker.py"), "--help"],
            ["-m", "upstream_tracker", "--help"],
            [str(app / "upstream-tracker.py"), "series-report", "--help"],
        ]:
            result = run_fixture_python(app, external, env, arguments)
            assert result.returncode == 0, result.stdout + result.stderr

        probe = run_fixture_python(
            app, external, env,
            ["-c", "import upstream_tracker.archives as a; print(a.LORE_BASE); print(a.INTERNAL_LORE_BASE); print(a.INTERNAL_LORE_LINK_BASE)"],
        )
        assert probe.returncode == 0, probe.stdout + probe.stderr
        assert probe.stdout.splitlines() == [
            "https://tracker.example",
            "https://internal.tracker.example",
            "https://links.tracker.example",
        ]

        module_probe = run_fixture_python(
            app, external, env,
            ["-c", "import sys, types; wrong=types.ModuleType('config'); wrong.LORE_BASE='https://sysmodule.example'; sys.modules['config']=wrong; import upstream_tracker.archives as a; assert a.LORE_BASE == 'https://tracker.example'; assert sys.modules['config'] is not wrong"],
        )
        assert module_probe.returncode == 0, module_probe.stdout + module_probe.stderr

    @pytest.mark.parametrize(
        ("config_source", "message"),
        [
            ("invalid =\n", "SyntaxError"),
            ("import missing_local_config_dependency_for_test\n", "missing_local_config_dependency_for_test"),
            ("raise ImportError('APP_CONFIG_IMPORT_ERROR')\n", "APP_CONFIG_IMPORT_ERROR"),
        ],
    )
    def test_local_config_errors_propagate(self, tmp_path, config_source, message):
        app, external, env = isolated_project(tmp_path, config_source)
        result = run_fixture_python(app, external, env, ["-c", "import upstream_tracker.archives"])
        assert result.returncode != 0
        assert message in result.stderr

    def test_bad_tracker_root_config_fails_both_entrypoints(self, tmp_path):
        app, external, env = isolated_project(
            tmp_path, "raise RuntimeError('APP_CONFIG_BODY_ERROR')\n"
        )
        for arguments in [
            [str(app / "upstream-tracker.py"), "track", "upstream", "fork"],
            ["-m", "upstream_tracker", "track", "upstream", "fork"],
        ]:
            result = run_fixture_python(app, external, env, arguments)
            assert result.returncode != 0
            assert "APP_CONFIG_BODY_ERROR" in result.stderr

    def test_internal_lore_environment_setting_overrides_local_config(self, monkeypatch):
        config = SimpleNamespace(INTERNAL_LORE_BASE="https://config.example")
        monkeypatch.setenv("INTERNAL_LORE_BASE", "https://environment.example")
        assert archives.configured_value(config, "INTERNAL_LORE_BASE") == "https://environment.example"

    def test_internal_lore_setting_uses_local_config_when_environment_is_unset(self, monkeypatch):
        monkeypatch.delenv("INTERNAL_LORE_BASE", raising=False)
        config = SimpleNamespace(INTERNAL_LORE_BASE="https://config.example")
        assert archives.configured_value(config, "INTERNAL_LORE_BASE") == "https://config.example"

    def test_lore_search_works_without_internal_lore_configuration(self, monkeypatch):
        monkeypatch.setattr(archives, "lore_command", lambda: ["/bin/node", "/tracker/lore-cli.js"])
        monkeypatch.setattr(archives, "LORE_BASE", "https://lore.kernel.org")
        monkeypatch.setattr(archives, "INTERNAL_LORE_BASE", None)
        monkeypatch.setattr(archives, "sleep", lambda _: None)
        result = MagicMock(stdout='[{"subject":"test","from":"Author","url":"https://lore.kernel.org/test","messageId":"id"}]')
        with patch.object(archives.subprocess, "run", return_value=result) as run:
            assert archives.search_lore("s:test") == [{
                "subject": "test", "author": "Author", "date": "",
                "url": "https://lore.kernel.org/test", "message_id": "id",
            }]
        assert run.call_args.args[0] == ["/bin/node", "/tracker/lore-cli.js", "search", "--q", "s:test", "--n", "20"]

    def test_internal_lore_matches_prefixed_subject_with_patch_evidence(self, monkeypatch):
        _diff, patch, patch_id = _git_patch(monkeypatch)
        monkeypatch.setattr(archives, "INTERNAL_LORE_BASE", "https://internal.example")
        monkeypatch.setattr(archives, "INTERNAL_LORE_SCOPE", "private-list")
        monkeypatch.setattr(archives, "INTERNAL_LORE_PATCH_PREFIX", "TEAM")
        posting = {
            "subject": "[PATCH] TEAM: fix demo", "url": "ignored", "author": "Sender",
            "message_id": "patch@example.test",
        }
        queries = []
        monkeypatch.setattr(archives, "search_internal_lore", lambda query, **_: queries.append(query) or [posting])
        monkeypatch.setattr(archives, "_series_for_match", lambda *_: ("", "", ""))
        result = archives.find_best_internal_lore_match(
            ("a" * 40, "fix demo", "Author"), MagicMock(),
            lambda _: (posting["subject"], "Sender", patch_id, patch),
        )
        assert result == (
            "a" * 40, "https://internal.example/private-list/patch@example.test/",
            posting["subject"], "Sender", ("", "", ""),
        )
        assert all(query.startswith("TEAM ") for query in queries)



    def test_internal_lore_search_requires_its_own_endpoint(self, monkeypatch):
        monkeypatch.setattr(archives, "lore_command", lambda: ["/bin/node", "/tracker/lore-cli.js"])
        monkeypatch.setattr(archives, "INTERNAL_LORE_BASE", None)
        with patch.object(archives.subprocess, "run") as run:
            assert archives.search_internal_lore("s:test") == []
        run.assert_not_called()

    def test_subprocess_env_excludes_llm_key_keeps_proxy_and_ca(self, monkeypatch):
        monkeypatch.setenv("LLM_API_KEY", "sentinel")
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example")
        monkeypatch.setenv("SSL_CERT_FILE", "/ca.pem")
        env = archives.archive_cli_env("https://archive.example/", "private-list")
        assert "LLM_API_KEY" not in env
        assert env["HTTPS_PROXY"] == "http://proxy.example"
        assert env["SSL_CERT_FILE"] == "/ca.pem"
        assert env["LORE_BASE"] == "https://archive.example"
        assert env["LORE_SCOPE"] == "private-list"
        assert env["PATH"] == os.devnull

    def test_lore_search_skips_without_installed_cli(self, monkeypatch, capsys):
        monkeypatch.setattr(archives, "lore_command", lambda: None)
        with patch.object(archives, "ThreadPoolExecutor") as pool:
            df = pd.DataFrame(
                {"status": ["Not Upstreamed"], "sha": ["sha"], "headline": ["fix"], "author": ["A"]}
            )
            result = archives.search_lore_for_patches(df, ".")
        pool.assert_not_called()
        assert "run upstream-tracker.py setup" in capsys.readouterr().err
        assert result.loc[0, "lore_link"] == ""
        assert result.loc[0, "lore_match_score"] == ""

    @pytest.mark.parametrize("error", [
        "search failed: Error: Search failed: 404 Not Found",
        "node:internal/modules/run_main:107\nError [ERR_MODULE_NOT_FOUND]: dependency missing",
    ])
    def test_internal_lore_preflight_failure_does_not_start_workers(self, monkeypatch, capsys, error):
        monkeypatch.setattr(archives, "lore_command", lambda: ["/bin/node", "/tracker/lore-cli.js"])
        monkeypatch.setattr(archives, "INTERNAL_LORE_BASE", "https://internal.example")
        monkeypatch.setattr(archives, "INTERNAL_LORE_SCOPE", "private-list")
        failure = subprocess.CalledProcessError(1, [], stderr=error)
        with patch.object(archives.subprocess, "run", side_effect=failure) as run, patch.object(archives, "Pool") as pool:
            df = pd.DataFrame({"status": ["Not Upstreamed"] * 2, "headline": ["private one", "private two"]})
            result = archives.search_internal_lore_for_patches(df)

        pool.assert_not_called()
        run.assert_called_once()
        assert run.call_args.args[0][-4:] == ["--q", "s:patch", "--n", "1"]
        assert run.call_args.kwargs["env"]["LORE_BASE"] == "https://internal.example"
        assert run.call_args.kwargs["env"]["LORE_SCOPE"] == "private-list"
        assert (result["internal_lore_link"] == "").all()
        assert capsys.readouterr().err.splitlines() == [
            f"Internal Lore search skipped (https://internal.example/private-list): {error.splitlines()[-1]}"
        ]

    def test_configured_archives_search_without_author_extraction(self, monkeypatch, tmp_path):
        GitRepo.init(tmp_path)
        monkeypatch.setattr(archives, "lore_command", lambda: ["/bin/node", "/tracker/lore-cli.js"])
        monkeypatch.setattr(archives, "LORE_BASE", "https://lore.kernel.org")
        monkeypatch.setattr(archives, "INTERNAL_LORE_BASE", "https://internal.example")
        monkeypatch.setattr(archives, "INTERNAL_LORE_LINK_BASE", None)
        run = MagicMock(return_value=MagicMock(stdout="[]"))
        monkeypatch.setattr(archives.subprocess, "run", run)
        monkeypatch.setattr(archives, "_series_for_match", lambda *_: ("", "", ""))

        def search(query, limit):
            assert 'f:"' not in query
            return [{"subject": "[PATCH] fix demo", "url": "https://archive.example/patch"}]

        monkeypatch.setattr(archives, "search_lore", search)
        monkeypatch.setattr(archives, "search_internal_lore", search)
        pool = MagicMock()
        pool.__enter__.return_value = pool
        pool.imap_unordered.side_effect = lambda worker, args: [worker(arg) for arg in args]
        monkeypatch.setattr(archives, "Pool", lambda *args, **kwargs: pool)
        monkeypatch.setattr(
            archives, "_indexed_internal_lore_search",
            lambda item: (
                item[0], ("sha", "https://archive.example/patch", "[PATCH] fix demo", "Sender", ("", "", "")), "",
            ),
        )
        df = pd.DataFrame({"status": ["Not Upstreamed"], "sha": ["sha"], "headline": ["fix demo"]})
        assert archives.search_lore_for_patches(df.copy(), tmp_path).loc[0, "lore_match_score"] == 0
        result = archives.search_internal_lore_for_patches(df.copy())
        assert result.loc[0, "internal_lore_link"] == "https://archive.example/patch"
        assert [call.kwargs["env"]["LORE_BASE"] for call in run.call_args_list] == [
            "https://lore.kernel.org", "https://internal.example",
        ]


    def test_empty_archive_results_keep_real_zero_score(self, monkeypatch):
        with patch.object(archives, "search_lore", return_value=[]):
            result = archives.find_best_lore_match(("sha", "Fix headline", "Author"), MagicMock())
        assert result[4] == 0

    def test_internal_lore_search_skips_without_endpoint(self, monkeypatch):
        monkeypatch.setattr(archives, "lore_command", lambda: ["/bin/node", "/tracker/lore-cli.js"])
        monkeypatch.setattr(archives, "INTERNAL_LORE_BASE", None)
        with patch.object(archives, "search_internal_lore") as search:
            df = pd.DataFrame(
                {"status": ["Not Upstreamed"], "sha": ["sha"], "headline": ["fix"], "author": ["A"]}
            )
            result = archives.search_internal_lore_for_patches(df)
        search.assert_not_called()
        assert result.loc[0, "internal_lore_link"] == ""


@pytest.mark.parametrize("internal", [False, True])
def test_search_query_404_is_quiet(monkeypatch, capsys, internal):
    monkeypatch.setattr(archives, "lore_command", lambda: ["lore-mcp"])
    monkeypatch.setattr(archives, "INTERNAL_LORE_BASE", "https://internal.example")
    monkeypatch.setattr(archives, "sleep", lambda _: None)
    error = subprocess.CalledProcessError(
        1, [], stderr="search failed: Error: Search failed: 404 Not Found",
    )
    with patch.object(archives.subprocess, "run", side_effect=error):
        search = archives.search_internal_lore if internal else archives.search_lore
        assert search("s:missing") == []
    assert capsys.readouterr().err == ""


def test_internal_worker_cache_is_scoped_to_its_archive(monkeypatch):
    monkeypatch.setattr(archives, "_INTERNAL_LORE_PATCH_CACHE", None)
    calls = []
    cache = object()
    monkeypatch.setattr(
        archives, "_lore_patch_cache",
        lambda base, scope: calls.append((base, scope)) or cache,
    )

    archives._initialize_internal_lore_search_worker("https://private.example", "private-list")

    assert calls == [("https://private.example", "private-list")]
    assert archives._INTERNAL_LORE_PATCH_CACHE is cache

@pytest.mark.parametrize("error", [
    "search failed: Error: Search failed: 500 Internal Server Error",
    "search failed: Error: Search failed: 401 Unauthorized",
    "Error [ERR_MODULE_NOT_FOUND]: module 404 Not Found",
])
def test_internal_search_worker_preserves_real_failures(monkeypatch, tmp_path, error):
    GitRepo.init(tmp_path)
    monkeypatch.setattr(archives, "lore_command", lambda: ["lore-mcp"])
    monkeypatch.setattr(archives, "INTERNAL_LORE_BASE", "https://internal.example")
    monkeypatch.setattr(archives, "sleep", lambda _: None)
    failure = subprocess.CalledProcessError(1, [], stderr=error)
    with patch.object(archives.subprocess, "run", side_effect=failure) as run:
        idx, result, detail = archives._indexed_internal_lore_search(
            (7, (("sha", "fix demo", ""), str(tmp_path)))
        )
    assert idx == 7 and result is None
    assert detail == error
    run.assert_called_once()


@pytest.mark.parametrize("missing_404", [False, True])
def test_internal_search_summary_separates_missing_failures_and_existing_links(monkeypatch, capsys, missing_404):
    monkeypatch.setattr(archives, "INTERNAL_LORE_BASE", "https://internal.example")
    monkeypatch.setattr(archives, "INTERNAL_LORE_LINK_BASE", None)

    def search(query, *_):
        if query == "s:patch":
            return []
        if "missing demo" in query:
            if missing_404:
                raise archives.ArchiveSearchNotFound("Search failed: 404 Not Found")
            return []
        if "failed demo" in query:
            raise RuntimeError("Search failed: 500 Internal Server Error")
        if "existing demo" in query:
            pytest.fail("Existing internal matches must not be searched")
        if "replaced demo" in query:
            pytest.fail("Internal b4 matches must not be searched")
        assert "matched demo" in query
        return [{"subject": "[PATCH] matched demo", "url": "matched-link", "message_id": "matched@example.test"}]

    monkeypatch.setattr(archives, "_search_archive", search)
    _, patch, patch_id = _git_patch(monkeypatch)
    monkeypatch.setattr(
        patch_similarity, "load_patch",
        lambda source, identifier, **kwargs: (b"diff", patch) if source == "git" else
        (None, kwargs["loader"](identifier)),
    )
    monkeypatch.setattr(
        archives, "_lore_patch_cache",
        lambda *args: lambda _: ("[PATCH] matched demo", "Sender", patch_id, patch),
    )
    monkeypatch.setattr(archives, "_series_for_match", lambda *_: ("", "", ""))
    pool = MagicMock()
    pool.__enter__.return_value = pool
    pool.imap_unordered.side_effect = lambda worker, args: reversed([worker(arg) for arg in args])
    monkeypatch.setattr(archives, "Pool", lambda *args, **kwargs: pool)
    df = pd.DataFrame({
        "status": ["Not Upstreamed"] * 5 + ["Upstreamed"],
        "sha": ["existing", "replaced", "missing", "matched", "failed", "upstreamed"],
        "headline": ["existing demo", "replaced demo", "missing demo", "matched demo", "failed demo", "upstreamed demo"],
        "internal_lore_link": ["earlier-link", "b4-link", "", "", "", None],
    })

    result = archives.search_internal_lore_for_patches(df)
    assert result["internal_lore_link"].tolist() == [
        "earlier-link", "b4-link", "", "https://internal.example/all/matched@example.test/", "", None,
    ]
    output = capsys.readouterr()
    assert "1 matched, 1 not found (404 or no exact match), 1 failed" in output.out
    assert "Total patches linked in internal lore: 3" in output.out
    assert "Internal Lore search failed for failed (failed demo): Search failed: 500" in output.err
    assert "404" not in output.err


@pytest.mark.parametrize("reply_prefix", ["Re:", "Re: Re:", "Fwd:", " rE:"])
def test_internal_versions_do_not_replace_patches_with_newer_replies(reply_prefix):
    original = {"subject": "[PATCH v2] demo", "url": "original", "date": "2026-01-01"}
    reply = {"subject": f"{reply_prefix} [PATCH v2] demo", "url": "reply", "date": "2026-11-01"}
    assert archives.filter_latest_versions([reply, original]) == [original]
    assert archives.filter_latest_versions([reply]) == []


@pytest.mark.parametrize("include_original", [False, True])
def test_internal_match_uses_patch_evidence_not_replies_or_reverts(monkeypatch, include_original):
    headline = "PENDING: board: am67a: Add android bootflow support"
    diff, patch, patch_id = _git_patch(monkeypatch)
    wrong_diff = diff.replace("+new", "+reverted")
    wrong_patch = patch_similarity.parse(wrong_diff)
    wrong_id = patch_similarity.stable_patch_id(wrong_diff)
    monkeypatch.setattr(archives, "INTERNAL_LORE_BASE", "https://internal.example")
    monkeypatch.setattr(archives, "INTERNAL_LORE_SCOPE", "list")
    original = {
        "subject": f"[PATCH] {headline}", "url": "original", "author": "Sender",
        "date": "2026-01-01", "message_id": "original@example.test",
    }
    candidates = [
        {
            "subject": f"Re: [PATCH] {headline}", "url": "reply",
            "date": "2026-11-01", "message_id": "reply@example.test",
        },
        {
            "subject": f'[PATCH] Revert "{headline}"', "url": "revert",
            "date": "2026-11-02", "message_id": "revert@example.test",
        },
    ]
    if include_original:
        candidates.append(original)
    monkeypatch.setattr(archives, "search_internal_lore", lambda *args, **kwargs: candidates)
    monkeypatch.setattr(archives, "_series_for_match", lambda *args: ("", "", ""))
    def fetch(message_id):
        if message_id == "original@example.test":
            return original["subject"], "Sender", patch_id, patch
        return candidates[1]["subject"], "Sender", wrong_id, wrong_patch
    result = archives.find_best_internal_lore_match(("a" * 40, headline, ""), MagicMock(), fetch)
    assert result[1:4] == (("https://internal.example/list/original@example.test/", original["subject"], "Sender")
                           if include_original else ("", "", ""))


def test_public_shortlist_excludes_replies():
    candidates = [
        {"subject": "[PATCH] demo", "message_id": "original@example.test"},
        {"subject": "Re: [PATCH v9] demo", "message_id": "reply@example.test"},
        {"subject": "Fwd: [PATCH v9] demo", "message_id": "forward@example.test"},
    ]
    assert archives._lore_shortlist("demo", candidates) == ["original@example.test"]


class TestTrackerPrefixes:
    @pytest.mark.parametrize("headline", [
        'Revert "PENDING: board: Add bootflow support"',
        "board: Mention UPSTREAM: settings without removing the subject",
    ])
    def test_preserves_nonleading_prefixes(self, headline):
        assert matching.strip_tracker_prefix(headline) == headline

    def test_strips_configured_prefix(self, monkeypatch):
        monkeypatch.setattr(matching, "HEADLINE_PREFIXES", (*matching.HEADLINE_PREFIXES, "TEAM:"))
        assert matching.strip_tracker_prefix("TEAM: arm: dts: fix") == " arm: dts: fix"

    @pytest.mark.parametrize("prefix", ["UPSTREAM:", "FROMLIST:", "PENDING:"])
    def test_strips_default_prefixes(self, prefix):
        assert matching.strip_tracker_prefix(prefix + " arm: dts: fix") == " arm: dts: fix"

    def test_no_prefix(self):
        assert matching.strip_tracker_prefix("arm: dts: fix") == "arm: dts: fix"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])



@pytest.mark.parametrize("status", [None, "-", "Upstreamed"])
def test_headline_match_skips_pool_and_keeps_schema_without_targets(monkeypatch, status):
    rows = [] if status is None else [{"sha": "sha", "headline": "already done", "status": status}]
    df = pd.DataFrame(rows, columns=["sha", "headline", "status"])
    git = MagicMock()
    pool = MagicMock(side_effect=AssertionError("no jobs should not start a pool"))
    monkeypatch.setattr(matching, "Pool", pool)

    result = matching.find_headline_matches(df, git, "fork", "upstream")

    assert result["status"].tolist() == df["status"].tolist()
    assert {"headline similarity", "upstream closest headline", "upstream closest sha"} <= set(result.columns)
    assert "score" not in result
    assert result.loc[:, "sha"].tolist() == df["sha"].tolist()
    git.merge_base.assert_not_called()
    pool.assert_not_called()


@pytest.mark.parametrize("scenario", ["empty", "one_downstream", "all_upstreamed", "skip_passes"])
def test_default_run_and_conversion_without_tags(tmp_path, scenario):
    project = Path(__file__).resolve().parents[1]
    app = tmp_path / "app"
    app.mkdir()
    shutil.copy2(project / "upstream-tracker.py", app)
    shutil.copytree(
        project / "upstream_tracker",
        app / "upstream_tracker",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    if scenario == "skip_passes":
        (app / "config.py").write_text("SKIP_PASSES = (2, 3, 5, 6, 7, 8, 9, 11)\n")

    repo_path = tmp_path / "repo"
    repo_path.mkdir()
    repo = GitRepo.init(repo_path)
    with repo.config_writer() as config:
        config.set_value("user", "name", "Test User")
        config.set_value("user", "email", "test@example.invalid")
    tracked_file = repo_path / "change.txt"
    tracked_file.write_text("base\n")
    repo.index.add(["change.txt"])
    base = repo.index.commit("base")
    upstream = repo.create_head("upstream", base)
    downstream = repo.create_head("downstream", base)
    repo.git.checkout("downstream")
    if scenario != "empty":
        tracked_file.write_text("downstream change\n")
        repo.index.add(["change.txt"])
        downstream_commit = repo.index.commit("Downstream change")
        if scenario == "all_upstreamed":
            repo.git.checkout("upstream")
            repo.git.cherry_pick(downstream_commit.hexsha)
            repo.git.commit("--amend", "-m", "Equivalent upstream commit")
            repo.git.checkout("downstream")
    assert not list(repo.tags)
    cherry = repo.git.cherry("upstream", "downstream", "-v").strip()
    if scenario == "empty":
        assert not cherry
    else:
        marker = "-" if scenario == "all_upstreamed" else "+"
        assert cherry.startswith(f"{marker} {downstream_commit.hexsha}")

    home = tmp_path / "home"
    home.mkdir()
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(home),
        "LORE_BASE": "http://127.0.0.1:1",
        "GIT_CONFIG_NOSYSTEM": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    }
    result = subprocess.run(
        [sys.executable, str(app / "upstream-tracker.py"), "track", "upstream", "downstream"],
        cwd=repo_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    workbook = pd.read_excel(repo_path / "output.xlsx")
    if scenario == "skip_passes":
        assert "Passes to run: 1, 4, 10, 12\n" in result.stdout
        assert workbook.loc[0, "status"] == "Not Upstreamed"
        assert "advisory_bm25_candidates" not in workbook
        assert "author" not in workbook and "internal_lore_series_id" not in workbook
    else:
        assert "Passes to run: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12" in result.stdout
    assert len(workbook) == (0 if scenario == "empty" else 1)
    assert (repo_path / "output.csv").exists()

    converted = subprocess.run(
        [sys.executable, str(app / "upstream-tracker.py"), "series-report", "--input", str(repo_path / "output.xlsx"), "--output", str(repo_path / "series.xlsx")],
        cwd=repo_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert converted.returncode == 0, converted.stdout + converted.stderr
    assert (repo_path / "series.xlsx").exists()
    if scenario == "empty":
        assert pd.read_excel(repo_path / "series.xlsx").empty
    assert (repo_path / "output.xlsx").exists()


@pytest.mark.parametrize("skip", [(1,), (13,), ("5",), "5,7"])
def test_invalid_skip_configuration_is_rejected(monkeypatch, skip):
    monkeypatch.setattr(sys, "argv", ["upstream-tracker.py", "track", "upstream", "fork"])
    monkeypatch.setattr(tracker, "load_local_config", lambda: SimpleNamespace(SKIP_PASSES=skip))
    with pytest.raises(SystemExit, match="SKIP_PASSES"):
        main()


def test_module_entrypoint_shows_help():
    project = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "upstream_tracker", "--help"],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "usage:" in result.stdout


def test_git_analysis_worker_initializes_in_child_process(tmp_path):
    repo = GitRepo.init(tmp_path)
    with repo.config_writer() as config:
        config.set_value("user", "name", "Test User")
        config.set_value("user", "email", "test@example.invalid")
    commit = repo.index.commit("worker test")

    with Pool(
        1,
        initializer=git_analysis.initialize_git_worker,
        initargs=(str(tmp_path),),
    ) as pool:
        result = pool.map(git_analysis.update_list_of_author_worker, [commit.hexsha])

    assert result == [("Test User", "Test User")]


def test_matching_worker_initializes_in_child_process():
    with Pool(
        1,
        initializer=matching.initialize_matching_worker,
        initargs=(("matching headline", "nearby headline"),),
    ) as pool:
        result = pool.map(matching.partial_match, ["matching headline"])

    assert result[0][0] == "matching headline"
    assert result[0][1][0] == ("matching headline", 100, 0)


def test_classification_batches_and_matches_out_of_order_responses(monkeypatch):
    import json
    df = pd.DataFrame([{"status": "+", "sha": str(i), "headline": f"commit {i}"} for i in range(21)])
    config = SimpleNamespace(
        CLASSIFICATION_TYPES={"Source": "Text files", "Source Test": "Test source files"},
        CLASSIFICATION_COMPONENTS={"Example Team": "Maintains the example"},
    )
    monkeypatch.setattr(classification, "llm_config", SimpleNamespace(enabled=True, model="test"))
    git = MagicMock()
    git.show.side_effect = lambda sha, _: f"stat for {sha}"
    monkeypatch.setattr(classification, "Repo", MagicMock(return_value=SimpleNamespace(git=git)))
    calls = []

    def llm_stub(prompt, **kwargs):
        assert "- Source Test: Test source files" in prompt
        assert "- Example Team: Maintains the example" in prompt
        assert kwargs["min_interval"] >= 3
        assert kwargs["log_response"] is True
        assert "thinking" not in kwargs
        assert kwargs["temperature"] == 0
        calls.append(prompt)
        count = prompt.count("\nID: ")
        return json.dumps([{"id": i, "type": "source test" if i == 0 else "Source", "component": "Example Team"} for i in reversed(range(count))])

    monkeypatch.setattr(classification, "llm_call", llm_stub)
    result = classification.classify_commits_with_ai(df, ".", classification.categories(config))
    assert len(calls) == 2
    assert result["type"].tolist() == ["Source Test"] + ["Source"] * 19 + ["Source Test"]
    assert result["component"].tolist() == ["Example Team"] * 21



def test_classification_skips_without_local_taxonomy(monkeypatch):
    df = pd.DataFrame([{"status": "+", "sha": "demo", "headline": "worker test"}])
    monkeypatch.setattr(classification, "llm_config", SimpleNamespace(enabled=True, model="test"))
    with patch.object(classification, "Repo") as repo:
        result = classification.classify_commits_with_ai(df, ".", classification.categories(None))
    repo.assert_not_called()
    assert result[["type", "component"]].iloc[0].tolist() == ["", ""]


def test_classification_rejects_unknown_suffix_in_llm_label(monkeypatch, capsys):
    monkeypatch.setattr(classification, "llm_call", lambda *a, **kw: '[{"id": 0, "type": "Source Extra", "component": "Example Team"}]')
    with pytest.raises(SystemExit, match="failed after 3 attempts"):
        classification.classify_batch([("sha", "Headline")], MagicMock(), (
            {"Source": "Code files"}, {"Example Team": "Maintains the example"},
        ))
    assert "id 0 has an unconfigured type label" in capsys.readouterr().err


@pytest.mark.parametrize(("response", "reason"), [
    (None, "LLM returned no response text"),
    ("private response", "Expecting value: line 1 column 1"),
    ("{}", "JSON root is dict, not an array"),
    ("[]", "missing ids: 0"),
    ('[{"id": 0, "type": "Source", "component": "Example"}, {"id": 0, "type": "Source", "component": "Example"}]', "id 0 is duplicated"),
    ('[{"id": 1, "type": "Source", "component": "Example"}]', "id 1 is out of range"),
    ('[{"id": "0", "type": "Source", "component": "Example"}]', "item 0 has a missing or non-integer id"),
    ('[{"id": false, "type": "Source", "component": "Example"}]', "item 0 has a missing or non-integer id"),
    ('[null]', "item 0 is not an object"),
    ('[{"id": -1, "type": "Source", "component": "Example"}]', "id -1 is out of range"),
    ('[{"id": 0, "type": "Source"}]', "id 0 has a missing or invalid type or component"),
    ('[{"id": 0, "type": "Source\\nInjected", "component": "Example"}]', "id 0 has a missing or invalid type or component"),
])
def test_classification_rejects_invalid_batches(monkeypatch, capsys, response, reason):
    call = MagicMock(return_value=response)
    monkeypatch.setattr(classification, "llm_call", call)
    with pytest.raises(SystemExit, match="failed after 3 attempts") as failure:
        classification.classify_batch([("sha", "Headline")], MagicMock(), ({"Source": "Code"}, {"Example": "Team"}))
    assert call.call_count == 3
    error = capsys.readouterr().err
    assert reason in error
    assert 'Expected a JSON array' in str(failure.value)
    assert '{"id": 0, "type": "<configured type>", "component": "<configured component>"}' in str(failure.value)
    assert "private response" not in error


def test_classification_retries_incomplete_response_without_accepting_partial_results(monkeypatch):
    call = MagicMock(side_effect=[
        '```json\n[{"id": 1, "type": "Source", "component": "Example"}]\n```',
        '[{"id": 0, "type": "Unknown", "component": "Example"}, {"id": 1, "type": "Source", "component": "Unknown"}]',
    ])
    monkeypatch.setattr(classification, "llm_call", call)
    result = classification.classify_batch([("a", "First"), ("b", "Second")], MagicMock(), ({"Source": "Code"}, {"Example": "Team"}))
    assert result == [("Unknown", "Example"), ("Source", "Unknown")]
    assert call.call_count == 2
    for _, kwargs in call.call_args_list:
        assert kwargs["caching"] is False
        assert kwargs["max_retries"] == 1


def test_classification_retries_empty_response(monkeypatch):
    call = MagicMock(side_effect=[None, '[{"id": 0, "type": "Source", "component": "Example"}]'])
    monkeypatch.setattr(classification, "llm_call", call)
    assert classification.classify_batch([("a", "First")], MagicMock(), ({"Source": "Code"}, {"Example": "Team"})) == [("Source", "Example")]
    assert call.call_count == 2


def test_classification_rejects_duplicate_labels():
    config = SimpleNamespace(CLASSIFICATION_TYPES={"Source": "Code", "source": "Tests"})
    with pytest.raises(SystemExit, match="CLASSIFICATION_TYPES"):
        classification.categories(config)
