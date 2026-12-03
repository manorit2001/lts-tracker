import json
import subprocess

import pytest

from upstream_tracker.intent import DIRECTORY, FILES, Extractor, main, passages


def test_trailers_and_diff_do_not_supply_a_reason():
    msg = "minor update\n\nReviewed-by: Person <me@example.org>\nFixes: abc (fix timer)\n---\ndiff --git a/a b/a\n+ fix something"
    assert passages(msg) == ["minor update"]
    assert passages("Fixes: 1234567\nSigned-off-by: Author") == []


def test_missing_model_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="--setup"):
        Extractor(tmp_path)


@pytest.mark.skipif(not all((DIRECTORY / f).is_file() for f in FILES),
                    reason="offline integration requires the provisioned QA weights")
def test_git_input_and_no_answer(tmp_path, capsys):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    git = ["git", "-C", str(tmp_path)]
    subprocess.run(git + ["init", "-q"], check=True)
    commit = git + ["-c", "user.name=Example", "-c", "user.email=example@example.org",
                    "-c", "commit.gpgsign=false", "commit", "--allow-empty", "-qm"]
    reason = "Change the LVTS commands array to static const in preparation for adding different commands."
    subprocess.run(commit + ["thermal: change commands array", "-m", reason], check=True)
    subprocess.run(commit + ["minor updates"], check=True)
    assert main(["--repo", str(tmp_path), "HEAD~", "HEAD"]) == 0
    stated, missing = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert "adding different commands" in stated["intent"]
    assert stated["intent"] in stated["evidence"] and stated["evidence"] in reason
    assert missing["intent"] is None and missing["evidence"] is None
    assert stated["sha"] != missing["sha"]
