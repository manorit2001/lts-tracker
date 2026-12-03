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

"""
Merge two Excel files, updating only specific fields from the new file.
Preserves extra columns from the old file and adds new rows from the new file.
"""

from pathlib import Path
import pandas as pd
import sys

from .patch_series import LORE_CITATION_COLUMNS, SERIES_FIELDS
from .matching import CANDIDATE_FIELDS
from .archives import normalize_report_links, report_frame

ADVISORY_FIELDS = CANDIDATE_FIELDS

# Fields to override from new file
OVERRIDE_FIELDS = [
    "status",
    "score",
    *ADVISORY_FIELDS,
    "lore_link",
    "lore_subject",
    "lore_sender",
    "lore_match_score",
    "internal_lore_link",
    "internal_lore_subject",
    "internal_lore_sender",
    *LORE_CITATION_COLUMNS,
    "type",
    "component",
]

SERIES_BY_MATCH = {
    f"{prefix}_link": tuple(f"{prefix}_{field}" for field in SERIES_FIELDS)
    for prefix in ("lore", "internal_lore")
}
OVERRIDE_FIELDS.extend(field for fields in SERIES_BY_MATCH.values() for field in fields)
MATCH_FIELDS = {
    "lore_link": ("lore_subject", "lore_sender", "lore_match_score", *SERIES_BY_MATCH["lore_link"]),
    "internal_lore_link": ("internal_lore_subject", "internal_lore_sender", *SERIES_BY_MATCH["internal_lore_link"]),
}


def main(args, parser):

    old_file = Path(args.old_file).resolve()
    new_file = Path(args.new_file).resolve()
    output_path = Path(args.output)
    if output_path.is_symlink():
        parser.error("output must not be a symlink")
    output_file = output_path.resolve()
    if output_file in {old_file, new_file} or (
        output_file.exists()
        and any(path.exists() and output_file.samefile(path) for path in (old_file, new_file))
    ):
        parser.error("output must not refer to either input file")
    if output_file.exists() and not args.force:
        parser.error(f"{output_file} exists; choose another --output or pass --force")

    # 1. Load both files
    print(f"Loading Excel files...")
    print(f"  Old file: {old_file}")
    print(f"  New file: {new_file}")
    try:
        df_old = pd.read_excel(old_file)
        df_new = pd.read_excel(new_file)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    if "headline similarity" in df_new:
        df_old.drop(columns=["score", "advisory_headline_candidates"], errors="ignore", inplace=True)
        df_new.drop(columns=["score", "advisory_headline_candidates"], errors="ignore", inplace=True)
        for field in ADVISORY_FIELDS:
            if field != "advisory_headline_candidates" and field not in df_new:
                df_new[field] = pd.NA

    # Keep columns introduced by the new sheet, while only updating the explicit fields below.
    for col in df_new.columns:
        if col not in df_old.columns:
            df_old[col] = pd.NA

    # 2. Determine which override fields are available in both files
    available_override_fields = []
    for col in OVERRIDE_FIELDS:
        if col not in df_new.columns:
            print(f"INFO: Column '{col}' not in new file, skipping")
            continue
        if col not in df_old.columns:
            print(f"INFO: Column '{col}' not in old file, adding empty column")
            df_old[col] = pd.NA
        available_override_fields.append(col)
        if col not in df_old.columns:
            print(f"ERROR: Column '{col}' not found in {old_file}")
            sys.exit(1)

    # 3. Check for removed commits (in old but not in new) - flag warning
    old_shas = set(df_old["sha"])
    new_shas = set(df_new["sha"])

    removed = old_shas - new_shas
    if removed:
        print(
            f"\nWARNING: {len(removed)} commits in {old_file} not found in {new_file}:"
        )
        for sha in removed:
            headline = df_old[df_old["sha"] == sha]["headline"].values[0]
            print(f"  - {sha[:12]}: {headline[:60]}...")
        print()

    # 4. Identify new commits (in new but not in old)
    added = new_shas - old_shas
    if added:
        print(f"INFO: {len(added)} new commits will be added from {new_file}\n")

    # 5. Create merged dataframe starting from old (to preserve extra columns)
    df_merged = df_old.copy()

    # 6. Update existing rows - override only the specified fields
    new_data_lookup = df_new.set_index("sha")[available_override_fields].to_dict(
        "index"
    )

    updated_count = 0
    changes_by_field = {field: [] for field in OVERRIDE_FIELDS}

    def apply_update(idx, row, field, new_val, replace_blank=False):
        old_val = row[field]
        old_empty = pd.isna(old_val) or old_val == ""
        new_empty = pd.isna(new_val) or new_val == ""
        if new_empty and not replace_blank:
            return
        if old_empty == new_empty and (old_empty or old_val == new_val):
            return
        changes_by_field[field].append(
            {
                "sha": row["sha"][:12],
                "headline": row["headline"][:50] if "headline" in row else "",
                "old": str(old_val)[:40] if not old_empty else "(empty)",
                "new": str(new_val)[:40] if not new_empty else "(empty)",
            }
        )
        scores = {"score", "lore_match_score", "headline similarity", "upstream diff similarity", "upstream embedding cosine"}
        df_merged.at[idx, field] = (pd.NA if field in scores else "") if new_empty else new_val

    match_fields = set(MATCH_FIELDS)
    match_related_fields = {field for fields in MATCH_FIELDS.values() for field in fields}
    for idx, row in df_merged.iterrows():
        sha = row["sha"]
        if sha not in new_data_lookup:
            continue
        incoming = new_data_lookup[sha]
        handled = set()
        for link_field, related_fields in MATCH_FIELDS.items():
            new_link = incoming.get(link_field, "")
            if pd.isna(new_link) or new_link == "":
                continue
            old_link = row.get(link_field, pd.NA)
            link_changed = pd.isna(old_link) or old_link == "" or old_link != new_link
            fields = (link_field, *related_fields)
            handled.update(fields)
            series_fields = SERIES_BY_MATCH[link_field]
            has_series_data = series_fields[0] in incoming
            for field in fields:
                if field in df_merged.columns:
                    replace_blank = link_changed or (has_series_data and field in series_fields)
                    apply_update(idx, row, field, incoming.get(field, ""), replace_blank)
        for field in available_override_fields:
            if field not in handled and field not in match_related_fields and field not in match_fields:
                apply_update(idx, row, field, incoming[field], replace_blank=field in (*LORE_CITATION_COLUMNS, *ADVISORY_FIELDS))
        updated_count += 1

    print(f"\nUpdated {updated_count} existing rows")

    total_changes = sum(len(v) for v in changes_by_field.values())
    if total_changes > 0:
        print(f"\n{'=' * 60}")
        print(f"FIELD CHANGES SUMMARY ({total_changes} total changes)")
        print(f"{'=' * 60}")
        for field, changes in changes_by_field.items():
            if changes:
                print(f"\n[{field}] - {len(changes)} changes:")
                for c in changes[:10]:
                    print(f"  {c['sha']} | {c['old']} -> {c['new']}")
                if len(changes) > 10:
                    print(f"  ... and {len(changes) - 10} more")
        print(f"{'=' * 60}\n")

    # 7. Add new rows from output.xlsx
    if added:
        # Get all columns from merged (includes extra columns from old)
        all_columns = df_merged.columns.tolist()

        # Filter new rows that need to be added
        new_rows = df_new[df_new["sha"].isin(added)].copy()

        # Add missing columns (extra columns from old) with NaN
        for col in all_columns:
            if col not in new_rows.columns:
                new_rows[col] = pd.NA

        # Reorder columns to match merged dataframe
        new_rows = new_rows[all_columns]

        # Append new rows
        df_merged = pd.concat([df_merged, new_rows], ignore_index=True)
        print(f"Added {len(new_rows)} new rows")

    # 8. Sort by 'Unnamed: 0' column to preserve original order
    if "Unnamed: 0" in df_merged.columns:
        df_merged = df_merged.sort_values("Unnamed: 0").reset_index(drop=True)
        print("Sorted by original row order (Unnamed: 0)")
    else:
        print("WARNING: 'Unnamed: 0' column not found, order may not be preserved")

    # 9. Save the merged workbook.
    exported = report_frame(df_merged) if "headline similarity" in df_new else normalize_report_links(df_merged)
    exported.to_excel(output_file, index=False)
    print(f"\nMerged data saved to {output_file}")
    print(f"Total rows: {len(df_merged)}")
