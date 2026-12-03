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

"""Store tracking progress for an explicit resume."""

import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from .archives import report_frame


CACHE_DIR = Path(".upstream-tracker-cache")
CHECKPOINT_DIR = CACHE_DIR / "checkpoints"
SCHEMA_VERSION = 2


def _digest(value):
    return hashlib.sha256(json.dumps(value, default=os.fspath).encode()).hexdigest()


def delete_all_checkpoints():
    if CACHE_DIR.is_symlink() or CHECKPOINT_DIR.is_symlink():
        raise ValueError("Checkpoint directory is a symlink")
    files = [path for path in CHECKPOINT_DIR.glob("*.json") if re.fullmatch(r"[0-9a-f]{64}\.json", path.name)]
    files.append(CACHE_DIR / "checkpoint.json")
    deleted = 0
    for path in files:
        if not path.is_symlink() and path.is_file():
            path.unlink()
            deleted += 1
    return deleted


class Checkpoint:
    def __init__(self, git, refs, passes, settings):
        self.passes = passes
        self.frames = {}
        self.partial = None
        self.candidate_schema = 0
        key = _digest([SCHEMA_VERSION, [(ref, git.rev_parse(ref)) for ref in refs if ref is not None]])
        self.path = CHECKPOINT_DIR / f"{key}.json"
        self.pass_keys = {}
        for number, name in passes.items():
            # A snapshot is reusable only if the entire pass prefix still matches.
            key = _digest([key, number, name, settings.get(number)])
            self.pass_keys[str(number)] = key

    @property
    def saved_passes(self):
        return [number for number in self.passes if str(number) in self.frames]

    @staticmethod
    def _frame(saved):
        frame = pd.DataFrame(**saved)
        if not {"status", "sha", "headline"} <= set(frame.columns):
            raise ValueError("Missing checkpoint columns")
        return frame

    def load(self):
        self.frames = {}
        self.partial = None
        self.candidate_schema = 0
        try:
            with self.path.open(encoding="utf-8") as stream:
                saved = json.load(stream)
            number = saved["pass"]
            snapshots = saved["frames"]
            if not isinstance(snapshots, dict) or type(number) is not int or (number and str(number) not in snapshots):
                return None, None
            frames = {
                step: snapshot for step, snapshot in snapshots.items()
                if step in self.pass_keys and isinstance(snapshot, dict) and snapshot.get("key") == self.pass_keys[step]
            }
            if number:
                number = max((int(step) for step in frames if int(step) <= number), default=0)
                if not number:
                    return None, None
                frame = self._frame(frames[str(number)]["frame"])
            else:
                frame = None
            partial = saved.get("partial")
            if partial is not None:
                next_pass = next((n for n in self.passes if n > number), None)
                if (type(partial["pass"]) is not int or partial["pass"] != next_pass
                        or partial.get("key") != self.pass_keys.get(str(next_pass))):
                    partial = None
                else:
                    frame = self._frame(partial["frame"])
            self.frames = frames
            self.partial = partial
            self.candidate_schema = saved.get("candidate_schema", 0)
            return number, frame
        except (OSError, ValueError, KeyError, TypeError):
            return None, None

    def reset(self, number):
        if number != 0 and number not in self.passes:
            raise ValueError(f"Pass {number} is skipped")
        completed, _ = self.load()
        if completed is None:
            raise ValueError("No matching checkpoint")
        if number:
            try:
                self._frame(self.frames[str(number)]["frame"])
            except (ValueError, KeyError, TypeError):
                raise ValueError(f"No saved checkpoint after pass {number}") from None
        self.partial = None
        self._write(number)

    def save(self, number, frame):
        self.frames = {str(n): self.frames[str(n)] for n in self.saved_passes if n < number}
        self.frames[str(number)] = {"key": self.pass_keys[str(number)], "frame": frame.to_dict(orient="split")}
        self.partial = None
        try:
            self._write(number)
            self._reports(number, frame)
        except OSError as error:
            print(f"Warning: could not save checkpoint: {error}")

    def save_partial(self, number, frame):
        self.frames = {str(n): self.frames[str(n)] for n in self.saved_passes if n < number}
        self.partial = {"pass": number, "key": self.pass_keys[str(number)], "frame": frame.to_dict(orient="split")}
        try:
            self._write(max((int(n) for n in self.frames), default=0))
            self._reports(number, frame)
        except OSError as error:
            print(f"Warning: could not save checkpoint: {error}")

    def _reports(self, number, frame):
        frame = report_frame(frame)
        directory = self.path.parent / f"pass-{number}"
        directory.mkdir(exist_ok=True)
        for extension in ("csv", "xlsx"):
            with NamedTemporaryFile(dir=directory, suffix=f".{extension}", delete=False) as stream:
                temporary = Path(stream.name)
            try:
                if extension == "csv":
                    frame.to_csv(temporary)
                else:
                    frame.to_excel(temporary)
                os.replace(temporary, directory / f"output.{extension}")
            finally:
                temporary.unlink(missing_ok=True)

    def refresh_candidates(self, number, updates, columns, schema, first_pass):
        candidates = updates.set_index("sha")[list(columns)]

        def refresh(saved):
            frame = self._frame(saved["frame"]).drop(columns="score", errors="ignore")
            for column in columns:
                frame[column] = frame["sha"].map(candidates[column])
            return frame

        for key, saved in list(self.frames.items()):
            if int(key) >= first_pass:
                self.frames[key] = {**saved, "frame": refresh(saved).to_dict(orient="split")}
        if self.partial is not None:
            self.partial["frame"] = refresh({"frame": self.partial["frame"]}).to_dict(orient="split")
        self.candidate_schema = schema
        self._write(number)
        for key, saved in self.frames.items():
            if int(key) >= first_pass:
                self._reports(int(key), self._frame(saved["frame"]))
        if self.partial is not None:
            self._reports(self.partial["pass"], self._frame(self.partial["frame"]))
        return self._frame(self.partial["frame"] if self.partial else self.frames[str(number)]["frame"])

    def _write(self, number):
        temporary = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump({"pass": number, "frames": self.frames,
                           "candidate_schema": self.candidate_schema, "partial": self.partial}, stream)
            os.replace(temporary, self.path)
        finally:
            if temporary:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
