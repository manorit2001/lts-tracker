# SPDX-License-Identifier: GPL-2.0-only
#
# Copyright (C) 2026 Texas Instruments Incorporated - https://www.ti.com/

from email.message import EmailMessage
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from unittest.mock import MagicMock
from types import SimpleNamespace

import pandas as pd
import pytest
from git import Repo

from upstream_tracker import archives, patch_series, patch_similarity


@pytest.fixture
def archive():
    routes = {}
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def respond(self):
            requests.append((self.command, self.path))
            status, headers, body = routes.get((self.command, self.path.split("?")[0]), (404, {}, b""))
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        do_GET = do_HEAD = do_POST = respond

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", routes, requests
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("internal", [False, True])
def test_dig_resolves_threaded_cover(archive, monkeypatch, internal):
    base, routes, requests = archive
    scope = "list"
    prefix = f"{base}/inbox"
    endpoint = f"{prefix}/{scope}"
    raw_path = "/inbox/list/patch%40example.test/raw"
    mbox_path = "/inbox/list/patch%40example.test/t.mbox.gz"
    sender = b"From: Alice <alice@example.test>\n"
    patch = b"Message-ID: <patch@example.test>\nSubject: [team v2 02/02] Fix\n" + sender
    cover = (
        b"Message-ID: <cover@example.test>\n"
        b"Subject: [team v2 00/02] =?UTF-8?Q?Caf=C3=A9?=\n continued\n"
        + sender
    )
    linked = patch + b"In-Reply-To: <cover@example.test>\n"
    envelope = b"From test Thu Jan  1 00:00:00 1970\n"
    link = f"{endpoint}/patch@example.test/"
    monkeypatch.setattr(archives.subprocess, "run", lambda *_, **__: SimpleNamespace(stdout=link))
    monkeypatch.setattr(archives, "LORE_BASE", prefix)
    monkeypatch.setattr(archives, "INTERNAL_LORE_BASE", prefix)
    monkeypatch.setattr(archives, "INTERNAL_LORE_SCOPE", scope)
    monkeypatch.setattr(archives, "INTERNAL_LORE_LINK_BASE", "https://links.example")
    monkeypatch.setattr(archives, "LORE_RATE_LIMIT_DELAY", 0)

    def dig(message):
        routes[("GET", raw_path)] = (200, {}, message + b"\nbody\n")
        mbox = envelope + cover + b"\nbody\n>From escaped\n" + envelope + message + b"\nbody\n"
        routes[("GET", mbox_path)] = (200, {}, gzip.compress(mbox))
        return archives._dig_commit("sha", endpoint, prefix, scope, internal)

    result = dig(linked)
    series_base = "https://links.example" if internal else "https://lore.kernel.org/list"
    assert result[-3:] == (
        "cover@example.test", f"{series_base}/cover@example.test/", "[team v2 00/02] Café continued",
    )
    assert ("GET", raw_path) in requests
    assert ("GET", mbox_path) in requests
    assert dig(patch)[-3:] == ("", "", "")


def test_archive_requests_allow_same_origin_redirect_but_not_external(archive):
    base, routes, requests = archive
    inbox = "/list/patch%40example.test/raw"
    routes[("GET", inbox)] = (302, {"Location": "/same-origin"}, b"")
    routes[("GET", "/same-origin")] = (200, {"X-Archive-Upstream": "https://lore.kernel.org"}, b"message")
    assert archives._archive_message(base, "list", "patch@example.test", 3) == b"message"

    routes[("GET", inbox)] = (302, {"Location": base.replace("127.0.0.1", "localhost") + "/external"}, b"")
    with pytest.raises(archives.LibloreError, match="left its configured origin"):
        archives._archive_message(base, "list", "patch@example.test", 3)
    assert ("GET", "/external") not in requests


def test_archive_session_sets_timeout_for_b4_and_honors_liblore_timeout(monkeypatch):
    import requests

    monkeypatch.setattr(requests.Session, "send", lambda _, request, **kwargs: kwargs["timeout"])
    with archives.ArchiveSession("https://archive.example") as session:
        assert session.head("https://archive.example/list/patch/") == 15
        assert session.get("https://archive.example/list/patch/raw", timeout=10) == 10


def test_real_b4_uses_configured_archive_and_populates_existing_fields(archive, tmp_path, monkeypatch):
    base, routes, requests = archive
    repo = Repo.init(tmp_path)
    monkeypatch.chdir(tmp_path)
    with repo.config_writer() as config:
        config.set_value("user", "name", "Alice")
        config.set_value("user", "email", "alice@example.test")
        config.set_value("b4", "searchmask", "http://localhost:1/?x=m&q=%s")
        config.set_value("b4", "midmask", "http://localhost:1/%s")
    path = tmp_path / "file.txt"
    path.write_text("before\n")
    repo.index.add([path.name])
    repo.index.commit("Initial")
    path.write_text("after\n")
    repo.index.add([path.name])
    commit = repo.index.commit("Fix demo")
    formatted = repo.git.format_patch("-1", "--stdout", commit.hexsha)
    first, rest = formatted.split("\n", 1)
    raw = ("Message-ID: <patch@example.test>\n" + rest + "\n").encode()
    mbox = gzip.compress(first.encode() + b"\n" + raw)
    routes[("POST", "/inbox/list/")] = (200, {}, mbox)
    routes[("HEAD", "/inbox/list/patch@example.test/")] = (200, {}, b"")
    routes[("GET", "/inbox/list/patch@example.test/t.mbox.gz")] = (200, {}, mbox)
    routes[("GET", "/inbox/list/patch%40example.test/raw")] = (200, {}, raw)
    monkeypatch.setattr(archives, "LORE_BASE", base + "/inbox")
    monkeypatch.setattr(archives, "LORE_SCOPE", "list")
    df = pd.DataFrame({"sha": [commit.hexsha], "status": ["Not Upstreamed"]})

    result = archives.search_b4_for_patches(df)

    assert result.loc[0, "lore_link"] == "https://lore.kernel.org/list/patch@example.test/"
    assert result.loc[0, "lore_subject"] == "[PATCH] Fix demo"
    assert result.loc[0, "lore_sender"] == "Alice <alice@example.test>"
    assert result.loc[0, "lore_match_score"] == ""
    assert result.loc[0, "status"] == "Not Upstreamed"
    assert any(method == "POST" and "patchid" in path for method, path in requests)

    # A linked thread on a different origin must not get even a HEAD request.
    requests.clear()
    routes[("HEAD", "/inbox/list/patch@example.test/")] = (
        302, {"Location": base.replace("127.0.0.1", "localhost") + "/external/"}, b"",
    )
    df["lore_link"] = ""
    assert archives.search_b4_for_patches(df).loc[0, "lore_link"] == ""
    assert not any("/external/" in path for _, path in requests)


def test_public_archive_passes_skip_without_an_endpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(archives, "LORE_BASE", None)
    monkeypatch.setattr(archives.b4_dig, "available", lambda: True)
    monkeypatch.setattr(archives, "lore_command", lambda: ["lore-mcp"])
    dig = MagicMock(side_effect=AssertionError("unexpected public b4 dig"))
    preflight = MagicMock(side_effect=AssertionError("unexpected public Lore preflight"))
    monkeypatch.setattr(archives, "_dig_commit", dig)
    monkeypatch.setattr(archives, "_archive_ready", preflight)
    df = pd.DataFrame({"sha": ["private"], "headline": ["Private subject"], "status": ["Not Upstreamed"]})

    archives.search_b4_for_patches(df)
    archives.search_lore_for_patches(df, tmp_path)

    dig.assert_not_called()
    preflight.assert_not_called()


@pytest.mark.parametrize("internal", [False, True])
def test_lore_search_is_fallback_for_gaps_only(monkeypatch, internal, tmp_path):
    Repo.init(tmp_path)
    prefix = "internal_lore" if internal else "lore"
    link = prefix + "_link"
    df = pd.DataFrame({
        "status": ["Not Upstreamed", "Not Upstreamed", "Upstream not in v1", "Upstreamed"],
        "sha": ["existing", "dig-hit", "dig-miss", "upstreamed"],
        "headline": ["Existing", "Dig hit", "Dig miss", "Upstreamed"],
        link: ["existing-link", None, "", ""],
    })
    columns = archives.INTERNAL_LORE_COLUMNS if internal else archives.LORE_COLUMNS
    for column in columns[1:]:
        df[column] = ""
        df.loc[0, column] = f"existing {column}"
    protected = df.loc[0].copy()
    monkeypatch.setattr(archives.b4_dig, "available", lambda: True)
    monkeypatch.setattr(archives, "LORE_BASE", "https://lore.kernel.org")
    monkeypatch.setattr(archives, "INTERNAL_LORE_BASE", "https://internal.example")
    monkeypatch.setattr(archives, "INTERNAL_LORE_LINK_BASE", None)
    monkeypatch.setattr(archives, "lore_command", lambda: ["lore-mcp"])
    monkeypatch.setattr(archives, "_search_archive", lambda *args: [])
    dig_calls = []

    def dig(sha, archive, *args):
        dig_calls.append(sha)
        assert archive.startswith("https://internal.example/" if internal else "https://lore.kernel.org/")
        if sha == "dig-hit":
            match = ("dig-link", "Dig hit", "Sender")
            series = ("cover@example.test", "series-link", "Series")
            return (*match, *series) if internal else (*match, "", *series)
        return None

    def public_match(commit_data, git, fetch_patch, **kwargs):
        sha, headline, _ = commit_data
        assert (sha, headline) == ("dig-miss", "Dig miss")
        return sha, "search-link", "Dig miss", "Sender", 100, False, ("", "", "")

    monkeypatch.setattr(archives, "_dig_commit", dig)
    monkeypatch.setattr(archives, "find_best_lore_match", public_match)
    if internal:
        def internal_match(item):
            idx, (commit_data, _) = item
            sha, headline, *_ = commit_data
            return idx, (sha, "search-link", headline, "Sender", ("", "", "")), ""
        pool = MagicMock()
        pool.__enter__.return_value = pool
        pool.imap_unordered.side_effect = lambda worker, args: [worker(arg) for arg in args]
        monkeypatch.setattr(archives, "Pool", lambda *args, **kwargs: pool)
        monkeypatch.setattr(archives, "_indexed_internal_lore_search", internal_match)
    result = archives.search_b4_for_patches(df, internal=internal)
    result = (archives.search_internal_lore_for_patches(result, repo_path=tmp_path) if internal
              else archives.search_lore_for_patches(result, tmp_path))
    assert sorted(dig_calls) == ["dig-hit", "dig-miss"]
    pd.testing.assert_series_equal(result.loc[0], protected)
    assert result[link].tolist() == ["existing-link", "dig-link", "search-link", ""]
    assert result.loc[1, prefix + "_subject"] == "Dig hit"
    assert result[prefix + "_series_id"].tolist() == [f"existing {prefix}_series_id", "cover@example.test", "", ""]
    assert result.loc[1, prefix + "_sender"] == "Sender"
    assert result.loc[1, prefix + "_series_link"] == "series-link"
    assert result.loc[1, prefix + "_series_subject"] == "Series"
    if not internal:
        assert result["lore_match_score"].tolist() == ["existing lore_match_score", "", 100, ""]

def test_internal_lore_uses_its_archive_and_injected_stripper(archive, monkeypatch, tmp_path):
    base, routes, requests = archive
    scope = "private-list"
    monkeypatch.setattr(archives, "INTERNAL_LORE_BASE", "https://configured.internal.invalid")
    monkeypatch.setattr(archives, "INTERNAL_LORE_SCOPE", scope)
    monkeypatch.setattr(archives, "INTERNAL_LORE_PATCH_PREFIX", "TEAM")
    monkeypatch.setattr(archives, "INTERNAL_LORE_LINK_BASE", None)
    monkeypatch.setattr(archives, "LORE_BASE", "https://public.invalid")
    monkeypatch.setattr(archives, "LORE_RATE_LIMIT_DELAY", 0)
    repo = Repo.init(tmp_path)
    with repo.config_writer() as config:
        config.set_value("user", "name", "Test User")
        config.set_value("user", "email", "test@example.invalid")
    path = tmp_path / "change.c"
    path.write_text("int mode = 1;\n")
    repo.index.add([path.name])
    repo.index.commit("base")
    path.write_text("int mode = 2;\n")
    repo.index.add([path.name])
    commit = repo.index.commit("PENDING: fix demo")
    diff = repo.git.show("--format=", "--no-color", commit.hexsha) + "\n"
    message = EmailMessage()
    message["Message-ID"] = "<patch@example.test>"
    message["Subject"] = "[PATCH] PENDING: fix demo"
    message["From"] = "Alice <alice@example.test>"
    message.set_content(diff, cte="quoted-printable")
    routes[("GET", f"/{scope}/patch%40example.test/raw")] = (200, {}, message.as_bytes())
    posting = {"subject": message["Subject"], "message_id": "patch@example.test"}
    queries = []
    def search(query, limit, base_url, archive_scope, timeout):
        assert (base_url, archive_scope, timeout) == (base, scope, 15)
        queries.append(query)
        return [posting]
    monkeypatch.setattr(archives, "_search_archive", search)
    stripped = []
    def strip(email):
        stripped.append(email)
        return patch_series.message_patch(email)
    monkeypatch.setattr(archives, "_series_for_match", lambda *_: ("", "", ""))

    result = archives.find_best_internal_lore_match(
        (commit.hexsha, "PENDING: fix demo", ""), repo.git, archive_url=base,
        scope=scope, lore_strip=strip,
    )

    assert result[1] == f"{base}/{scope}/patch@example.test/"
    assert result[2] == "[PATCH] PENDING: fix demo"
    assert len(stripped) == 1 and stripped[0]["Message-ID"] == "<patch@example.test>"
    assert queries and all(query.startswith("TEAM ") for query in queries)
    assert [(method, path) for method, path in requests] == [("GET", f"/{scope}/patch%40example.test/raw")]

@pytest.mark.parametrize("scenario", [
    "exact", "approximate", "different-format", "missing", "oversized", "wrong-id", "tie",
])
def test_public_lore_checks_shortlisted_diffs(archive, monkeypatch, tmp_path, scenario):
    base, routes, requests = archive
    scope = "linux-media"
    monkeypatch.setattr(archives, "LORE_BASE", base)
    monkeypatch.setattr(archives, "LORE_SCOPE", scope)
    monkeypatch.setattr(archives, "LORE_RATE_LIMIT_DELAY", 0)
    monkeypatch.setattr(archives, "_archive_ready", lambda *args: True)
    repo = Repo.init(tmp_path)
    with repo.config_writer() as config:
        config.set_value("user", "name", "Test User")
        config.set_value("user", "email", "test@example.invalid")

    original = "return set_camera_capture_format(DEVICE_CAPTURE_MODE_DEFAULT, RAW8, RGB);"
    desired = original.replace("RAW8, RGB", "RAW10, RGBIr")
    wrong = original.replace("RAW8, RGB", "RAW12, BAYER")
    path = tmp_path / "driver.c"

    def commit(code, note):
        path.write_text(f"static int configure_camera(void)\n{{\n\t{code}\n}}\n")
        repo.index.add([path.name])
        return repo.index.commit(note).hexsha

    commit(original, "base")
    sha = commit(desired, "media: add RGBIr")
    diff = repo.git.show("--format=", "--no-color", sha) + "\n"

    def add_posting(key, subject, patch, *, header_key=None):
        message_id = f"{key}@example.test"
        message = EmailMessage()
        message["Message-ID"] = f"<{header_key or key}@example.test>"
        message["Subject"] = subject
        message["From"] = "Alice <alice@example.test>"
        message.set_content(patch, cte="quoted-printable")
        routes[("GET", f"/{scope}/{key}%40example.test/raw")] = (200, {}, message.as_bytes())
        return {"subject": subject, "message_id": message_id}

    wrong_post = add_posting("wrong", "[PATCH v4] media: add RGBIr", diff.replace(desired, wrong))
    amended = diff.replace(desired, desired.replace("DEVICE_CAPTURE_MODE_DEFAULT", "CAPTURE_MODE_DEFAULT"))
    target = add_posting("target", "[PATCH v2] media: add RGBIr support",
                         diff if scenario == "exact" else amended,
                         header_key="elsewhere" if scenario == "wrong-id" else None)
    route = ("GET", f"/{scope}/target%40example.test/raw")
    if scenario == "missing":
        del routes[route]
    if scenario == "oversized":
        routes[route] = (200, {}, b"x" * (4 * patch_similarity.PATCH_LIMIT + 1))
    results = [wrong_post, wrong_post]
    if scenario != "different-format":
        results.append(target)
    if scenario == "tie":
        results.append(add_posting("tie", target["subject"], amended))
    results.extend([
        {"subject": "Re: [PATCH v9] media: add RGBIr", "message_id": "reply@example.test"},
        {"subject": "[PATCH v9 0/2] media: add RGBIr", "message_id": "cover@example.test"},
        *({"subject": f"[PATCH] unrelated {i}", "message_id": f"extra{i}@example.test"} for i in range(10)),
    ])

    # Populate filler results without errors; they are valid postings for another format.
    for i in range(10):
        add_posting(f"extra{i}", f"[PATCH] unrelated {i}", diff.replace(desired, wrong))
    def search(query, limit):
        assert "RGBIr" in query and "DEVICE_CAPTURE_MODE_DEFAULT" not in query
        return results
    monkeypatch.setattr(archives, "search_lore", search)
    # Distinct commits with identical diffs exercise the per-pass shared cache.
    first = repo.commit(sha)
    second = repo.git.commit_tree(first.tree.hexsha, "-p", first.parents[0].hexsha, "-m", "second commit")
    frame = pd.DataFrame({
        "status": ["Not Upstreamed", "Upstream not in v1"],
        "sha": [sha, second],
        "headline": ["media: add RGBIr"] * 2,
    })
    result = archives.search_lore_for_patches(frame.copy(), str(tmp_path))
    assert result["status"].tolist() == frame["status"].tolist()
    paths = [path for verb, path in requests if verb == "GET"]
    assert len(paths) == len(set(paths)) <= archives.LORE_DIFF_SHORTLIST
    assert f"/{scope}/wrong%40example.test/raw" in paths
    assert not any("cover%" in path or "reply%" in path for path in paths)
    if scenario in ("exact", "approximate"):
        assert result["lore_link"].tolist() == [f"https://lore.kernel.org/{scope}/target@example.test/"] * 2
        scores = result["lore_match_score"]
        assert (scores == 100).all() if scenario == "exact" else scores.between(40, 99.99).all()
    else:
        assert result["lore_link"].tolist() == ["", ""]
        assert result["lore_match_score"].tolist() == [0, 0]
