"""Extract the stated purpose of a Git message, locally, as source evidence."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

MODEL = "onnx-community/roberta-base-squad2-ONNX"
REVISION = "6d1aeed784b6386659454d3be72de76fad8b73db"
DIRECTORY = Path(__file__).resolve().parents[1] / ".upstream-tracker-cache" / "intent" / REVISION
# This conversion of deepset/roberta-base-squad2 (CC BY 4.0) uses FacebookAI/roberta-base.
FILES = ("onnx/model_int8.onnx", "tokenizer.json")
TRAILER = re.compile(r"^(?:[\w-]+-by|Fixes|Link|Closes|Cc|Change-Id|Message-Id):\s", re.I)


def passages(message):
    """Preserve source context without treating trailers or email diffs as intent."""
    lines = []
    for line in message.strip().splitlines():
        if line == "---" or line.startswith("diff --git "):
            break
        if not TRAILER.match(line):
            lines.append(line)
    return [" ".join(p.split()) for p in re.split(r"\n\s*\n", "\n".join(lines)) if p.strip()]


class Extractor:
    def __init__(self, directory=DIRECTORY):
        if not all((directory / f).is_file() for f in FILES):
            raise ValueError("Missing intent model. Run python -m upstream_tracker.intent --setup first.")
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(directory / FILES[1]))
        self.tokenizer.enable_truncation(max_length=384, stride=96, strategy="only_second")
        options = ort.SessionOptions()
        # Short messages run serially; keep a single extraction on one CPU thread.
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(directory / FILES[0]), options,
                                            providers=["CPUExecutionProvider"])

    def _answer(self, context, question):
        import numpy as np

        encoded = self.tokenizer.encode(question, context)
        best = 0.0
        span = None
        for window in [encoded, *encoded.overflowing]:
            ids = np.array([window.ids], dtype=np.int64)
            start, end = (v[0] for v in self.session.run(
                ["start_logits", "end_logits"], {"input_ids": ids, "attention_mask": np.ones_like(ids)}
            ))
            positions = np.flatnonzero([s == 1 for s in window.sequence_ids])
            if not positions.size:
                continue
            i = positions[:, None]
            j = positions[None, :]
            # Compare valid contiguous spans with the model's no-answer (CLS) score.
            scores = np.where((i <= j) & (j - i < 45), start[i] + end[j], -np.inf)
            left, right = np.unravel_index(scores.argmax(), scores.shape)
            margin = float(scores[left, right] - start[0] - end[0])
            if margin > best:
                best = margin
                span = window.offsets[positions[left]][0], window.offsets[positions[right]][1]
        return best, span

    def extract(self, message):
        parts = passages(message)
        if not parts:
            return {"subject": "", "intent": None, "evidence": None}
        # A long description can hide a short rationale. Ask about each paragraph
        # before asking about the entire message, keeping no-answer as a valid result.
        choices = parts[1:] or parts
        for question, contexts in (("Why was this change made?", choices),
                                   ("What is the problem?", choices),
                                   ("What problem does this change fix?", ["\n\n".join(parts)])):
            answers = [(self._answer(text, question), text) for text in contexts]
            (_, span), text = max(answers, key=lambda a: a[0][0])
            if span is None:
                continue
            lo, hi = span
            # Return the complete sentence, not a fragment that may omit the subject or negation.
            cuts = [0, *(m.end() for m in re.finditer(r"(?<!e\.g\.)(?<!i\.e\.)(?<=[.!?]) +(?=[A-Z])|\n\n", text)), len(text)]
            begin = max(i for i in cuts if i <= lo)
            end = min(i for i in cuts if i >= hi)
            left = text.rfind("\n\n", 0, lo)
            right = text.find("\n\n", hi)
            evidence = text[0 if left < 0 else left + 2:len(text) if right < 0 else right]
            return {"subject": parts[0], "intent": text[begin:end].strip(), "evidence": evidence}
        return {"subject": parts[0], "intent": None, "evidence": None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", action="store_true", help="Download the pinned QA weights and tokenizer")
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Git repository containing the revisions")
    parser.add_argument("revisions", nargs="*", help="Commit revisions; with none, read one message from stdin")
    args = parser.parse_args(argv)
    try:
        if args.setup:
            if args.revisions:
                parser.error("--setup does not take commit revisions")
            from huggingface_hub import snapshot_download
            snapshot_download(MODEL, revision=REVISION, allow_patterns=list(FILES), local_dir=DIRECTORY)
            Extractor()  # Do not report a partial or incompatible download as ready.
            return 0
        model = Extractor()
        if not args.revisions:
            if sys.stdin.isatty():
                parser.error("supply a Git revision or pipe a commit message on stdin")
            print(json.dumps(model.extract(sys.stdin.read()), ensure_ascii=False))
        for revision in args.revisions:
            cmd = ["git", "-C", str(args.repo)]
            sha = subprocess.check_output(cmd + ["rev-parse", "--verify", "--end-of-options", revision + "^{commit}"],
                                          text=True).strip()
            message = subprocess.check_output(cmd + ["show", "-s", "--no-notes", "--format=%B", sha, "--"])
            print(json.dumps({"sha": sha, **model.extract(message.decode("utf-8", "replace"))}, ensure_ascii=False))
        return 0
    except (ImportError, ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"intent: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
