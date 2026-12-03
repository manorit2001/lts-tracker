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

"""Summarize outstanding commits by their verified patch-series posting."""

import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from . import archives, patch_series
from .archives import normalize_report_links


PATCH_PREFIX_PATTERN = re.compile(r"\[.*?\]\s*")
UPSTREAM_NOT_IN_PATTERN = re.compile(r"^Upstream not in ", re.IGNORECASE)

COLUMN_ORDER = [
    "Series#",
    "Title",
    "Series Sender",
    "Owner",
    "Outstanding Commits",
    "Commits",
    "Series Link",
    "Lore Link",
    "Status",
    "Tracking Info",
    "Developer Comments",
]


def clean_title(subject: Any) -> str | None:
    if pd.isna(subject) or not subject:
        return None
    cleaned = PATCH_PREFIX_PATTERN.sub("", str(subject)).strip()
    if not cleaned:
        return None
    tags = patch_series.patch_tags(subject)
    version = re.search(r"(?:^|[\s\[]|PATCH)v([0-9]{1,6})\b", tags, re.IGNORECASE)
    labels = [f"v{version[1]}"] if version else []
    if re.search(r"\bRESEND\b", tags, re.IGNORECASE):
        labels.append("RESEND")
    return f"{cleaned} [{', '.join(labels)}]" if labels else cleaned


def get_first_non_null(series: pd.Series) -> str | None:
    non_null = series.dropna()
    return str(non_null.iloc[0]) if len(non_null) > 0 else None


def safe_get_column(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.Series(df[col])
    return pd.Series(dtype=object)


def process_group(group_key: Any, group_df: pd.DataFrame, series_num: int) -> dict:
    title = series_link = series_sender = None
    posting_id = group_key
    sender_sources = ("internal_lore", "lore")
    if group_key is not None:
        for source in ("internal_lore", "lore"):
            ids = safe_get_column(group_df, f"{source}_series_id").reindex(group_df.index)
            matched = group_df[ids.astype("string").str.strip().eq(group_key).fillna(False)]
            title = title or clean_title(get_first_non_null(safe_get_column(matched, f"{source}_series_subject")))
            series_link = series_link or get_first_non_null(safe_get_column(matched, f"{source}_series_link"))
            series_sender = series_sender or get_first_non_null(safe_get_column(matched, f"{source}_sender"))
    else:
        for source in sender_sources:
            link = get_first_non_null(safe_get_column(group_df, f"{source}_link"))
            if link:
                series_link = link
                title = clean_title(get_first_non_null(safe_get_column(group_df, f"{source}_subject")))
                sender_sources = (source,)
                posting_id = archives.get_msgid_from_url(link)
                break

    if not title:
        headline = get_first_non_null(safe_get_column(group_df, "headline"))
        title = clean_title(headline) or headline

    posting_date = re.match(r"^(\d{4})(\d{2})(\d{2})", str(posting_id))
    if title and posting_date:
        title = f"{title} ({'-'.join(posting_date.groups())})"

    owner = get_first_non_null(safe_get_column(group_df, "owner"))
    author = get_first_non_null(safe_get_column(group_df, "author"))
    for source in sender_sources:
        series_sender = series_sender or get_first_non_null(safe_get_column(group_df, f"{source}_sender"))
    series_sender = series_sender or owner or author

    commits = group_df["sha"].dropna().tolist()
    commits_str = ", ".join(str(sha) for sha in commits)

    lore_link = (
        get_first_non_null(safe_get_column(group_df, "lore_link"))
        or ""
    )
    series_link = series_link or get_first_non_null(safe_get_column(group_df, "internal_lore_link")) or lore_link

    return {
        "Series#": series_num,
        "Title": title or "",
        "Series Sender": series_sender or "",
        "Owner": owner or "",
        "Outstanding Commits": len(group_df),
        "Commits": commits_str,
        "Series Link": series_link or "",
        "Lore Link": lore_link,
        "Status": "",
        "Tracking Info": "",
        "Developer Comments": "",
    }


def is_not_upstreamed(status: Any) -> bool:
    if pd.isna(status):
        return False
    status_str = str(status)
    if status_str.lower() == "not upstreamed":
        return True
    if UPSTREAM_NOT_IN_PATTERN.match(status_str):
        return True
    return False


def _resolve_series(df):
    resolved = unresolved = failed = unconfigured = 0
    for source, base, scope in (
        ("lore", archives.LORE_BASE, archives.LORE_SCOPE),
        ("internal_lore", archives.INTERNAL_LORE_BASE, archives.INTERNAL_LORE_SCOPE),
    ):
        for index, row in df.iterrows():
            identifier = row.get(f"{source}_series_id")
            if isinstance(identifier, str) and identifier.strip():
                continue
            link, subject = row.get(f"{source}_link"), row.get(f"{source}_subject")
            if not isinstance(link, str) or not link.strip():
                continue
            has_subject = isinstance(subject, str) and bool(subject.strip())
            number = patch_series.patch_number(subject)
            if has_subject and (not number or not number[1]):
                continue
            if not base:
                unconfigured += 1
                continue
            try:
                message_id = archives.get_msgid_from_url(link)
                if not has_subject:
                    subject, sender = archives._posting_metadata(message_id, base, scope)
                    df.at[index, f"{source}_subject"] = subject
                    if not isinstance(row.get(f"{source}_sender"), str) or not row[f"{source}_sender"].strip():
                        df.at[index, f"{source}_sender"] = sender
                    number = patch_series.patch_number(subject)
                    if not number or not number[1]:
                        continue
                result = archives._series_for_match(
                    message_id, subject, base, scope, strict=True,
                )
            except Exception as error:
                if getattr(getattr(error, "response", None), "status_code", None) == 404:
                    unresolved += 1
                else:
                    failed += 1
                    print(f"Series lookup failed: {row.get('sha')} {row.get('headline')} ({source}): {error}", file=sys.stderr)
                continue
            if not result[0]:
                unresolved += 1
                continue
            for field, value in zip(patch_series.SERIES_FIELDS, result):
                column = f"{source}_{field}"
                if column in df:
                    df[column] = df[column].astype(object)
                df.at[index, column] = value
            resolved += 1
    print(f"Series resolution: {resolved} resolved, {unresolved} without a verified series, "
          f"{failed} failed, {unconfigured} skipped (archive unconfigured)")
    return normalize_report_links(df)


def convert_to_series(input_file: Path, output_file: Path) -> None:
    print(f"Reading {input_file}...")
    df = normalize_report_links(pd.read_excel(input_file))
    total_commits = len(df)
    print(f"Found {total_commits} commits")

    not_upstreamed_mask = df["status"].apply(is_not_upstreamed).astype(bool)
    df = pd.DataFrame(df[not_upstreamed_mask])
    print(
        f"Keeping {len(df)} outstanding commits (excluded {total_commits - len(df)} with other statuses)"
    )
    df = _resolve_series(df)

    ids = df.reindex(columns=["lore_series_id", "internal_lore_series_id"]).astype("string")
    public_id, private_id = (ids[col].str.strip().replace("", pd.NA) for col in ids.columns)
    conflict = (public_id != private_id).fillna(False)
    private_link = safe_get_column(df, "internal_lore_link").reindex(df.index).astype("string").str.strip().replace("", pd.NA)
    series_id = private_id.fillna(public_id.where(private_link.isna()))
    if conflict.any():
        print(f"Using internal postings for {int(conflict.sum())} commits with different public series IDs")
    standalone = df[series_id.isna()]

    series_data: list[dict] = []
    for series_num, (group_key, group_df) in enumerate(df.groupby(series_id), start=1):
        series_data.append(process_group(group_key, group_df, series_num))
    num_grouped = len(series_data)
    print(f"Found {num_grouped} verified series")

    num_standalone = len(standalone)
    if num_standalone > 0:
        print(f"Found {num_standalone} standalone patches (no verified series)")
        series_num = num_grouped + 1

        for _, row in standalone.iterrows():
            single_row_df = pd.DataFrame([row])
            series_data.append(process_group(None, single_row_df, series_num))
            series_num += 1

    output_df = pd.DataFrame(series_data, columns=COLUMN_ORDER)

    print(f"Writing {len(output_df)} series to {output_file}...")
    output_df.to_excel(output_file, index=False)

    print("Done!")
    print(f"  - Verified series: {num_grouped}")
    print(f"  - Standalone patches: {num_standalone}")
    print(f"  - Total series: {len(output_df)}")


def main(args, parser) -> int:

    if not args.input.exists():
        print(f"Error: Input file '{args.input}' not found")
        return 1

    if args.output.is_symlink():
        parser.error("output must not be a symlink")
    if args.output.exists():
        if args.output.samefile(args.input):
            parser.error("output must not refer to the input file")
        if not args.force:
            parser.error(f"{args.output} exists; choose another --output or pass --force")

    convert_to_series(args.input, args.output)
    return 0
