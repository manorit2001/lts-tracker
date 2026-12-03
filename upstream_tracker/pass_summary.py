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

"""Count pass contributions without changing tracker data or checkpoints."""

from typing import cast

import pandas as pd


PREFIXES = ("UPSTREAM", "FROMLIST", "PENDING", "Others")


def snapshot(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None:
        df = pd.DataFrame()

    def text(column: str) -> pd.Series:
        values = df[column] if column in df else pd.Series("", index=df.index, dtype="string")
        return values.astype("string").fillna("").str.strip()

    status = text("status")
    outside_tag = status.str.startswith("Upstream not in")
    sha_matches = status.str.fullmatch(r"[a-fA-F0-9]{40}")
    upstream = status.isin(("-", "Upstreamed", "Headline match")) | sha_matches | outside_tag
    outstanding = ~upstream | outside_tag
    public = text("lore_link").ne("")
    internal = text("internal_lore_link").ne("")
    posted = public | internal | text("lore_cited_link").ne("")
    prefix = text("headline").str.extract(r"^(UPSTREAM|FROMLIST|PENDING):", expand=False).fillna("Others")
    current_prefix = prefix.mask(posted & ~upstream, "FROMLIST").mask(outside_tag, "UPSTREAM")
    classified = ~text("type").str.casefold().isin(("", "unknown")) & ~text("component").str.casefold().isin(("", "unknown"))
    counts = pd.DataFrame({
        "Prefix": prefix,
        "Total": 1,
        "Upstream matched": upstream,
        "Outside tag": outside_tag,
        "Outstanding": outstanding,
        "Headline matches": status.eq("Headline match"),
        "Public links": public,
        "Internal links": internal,
        "Verified SHA matches": sha_matches,
        "Backport SHAs": text("backport sha").ne(""),
        "Relevant candidates": outstanding & ~text("advisory_bm25_candidates").isin(("", "[]")),
        "AI classified": outstanding & classified,
        "Authors": text("author").ne(""),
        "Owners": text("owner").ne(""),
        "Cited patches": text("lore_cited_link").ne(""),
        "Revision results": ~text("lore_revision_status").isin(("", "unresolved")),
        "Unresolved citations": text("lore_revision_status").eq("unresolved"),
        "Posted only": ~upstream & posted,
        "Not found": ~upstream & ~posted,
        "No public": outstanding & ~public,
        "No internal": outstanding & ~internal,
        "AI unclassified": outstanding & ~classified,
        **{f"Remaining {group}": outstanding & current_prefix.eq(group) for group in PREFIXES},
    }, index=df.index)
    grouped = cast(pd.DataFrame, counts.groupby("Prefix").sum())
    return grouped.reindex(PREFIXES, fill_value=0).astype(int)


def print_summary(before, df, name):
    after = snapshot(df)
    totals = after.sum()
    delta = (after - before).sum()
    archives = ("Public b4 Dig", "Internal b4 Dig", "Lore Search", "Internal Lore Search")

    if name == "Git Cherry":
        print(f"Commits checked: {totals['Total']}")
        print(f"Already upstream: {totals['Upstream matched']}")
    elif name == "Downstream Metadata":
        for prefix in PREFIXES:
            label = f"{prefix} found" if prefix in ("UPSTREAM", "FROMLIST") else prefix
            print(f"{label}: {after.at[prefix, 'Total']}")
        print(f"Upstream commit references confirmed: {totals['Verified SHA matches']}")
        print(f"Additional commits found upstream: {delta['Upstream matched']}")
        print(f"References not in this upstream branch: {totals['Backport SHAs']}")
        for source in ("Public", "Internal"):
            column = f"{source} links"
            changes = after[column] - before[column]
            groups = ", ".join(f"{prefix}: {changes.at[prefix]}" for prefix in PREFIXES if changes.at[prefix])
            detail = f" ({groups})" if groups else ""
            print(f"{source} posting links found: {delta[column]}{detail}")
    elif name == "Headline Matching":
        print(f"Headline matches found: {delta['Headline matches']}")
    elif name == "Tag Verification":
        print(f"Upstream commits missing from the selected tag: {totals['Outside tag']}")
    elif name == "Advisory Candidates":
        print(f"Patches with relevant candidates: {totals['Relevant candidates']}")
        print("These are suggestions, not confirmed upstream matches.")
    elif name == "AI Classification":
        print(f"Classified: {totals['AI classified']}")
        print(f"Could not classify: {totals['AI unclassified']}")
    elif name == "Author Extraction":
        print(f"Authors identified: {totals['Authors']}")
        print(f"Owners identified: {totals['Owners']}")
    elif name in archives:
        source = "Internal" if name.startswith("Internal") else "Public"
        print(f"New {source.lower()} mailing-list matches: {delta[f'{source} links']}")
        print(f"Still missing a {source.lower()} link: {totals[f'No {source.lower()}']}")
    elif name == "Lore Citation Verification":
        print(f"Cited patches confirmed: {totals['Cited patches']}")
        print(f"Posting versions checked: {totals['Revision results']}")
        print(f"Could not check posting versions: {totals['Unresolved citations']}")

    if name in (*archives, "Lore Citation Verification") and after.at["PENDING", "Total"]:
        print(f"Original PENDING commits: {after.at['PENDING', 'Total']}")
        for column, label in (("Upstream matched", "Found upstream"), ("Posted only", "Posting found, not confirmed upstream")):
            change = after.at["PENDING", column] - before.at["PENDING", column]
            detail = f" ({change} more this pass)" if change > 0 else f" ({-change} fewer than before)" if change < 0 else ""
            print(f"  {label}: {after.at['PENDING', column]}{detail}")
        print(f"  Neither found yet: {after.at['PENDING', 'Not found']}")

    print(f"Remaining: {totals['Outstanding']}")
    for prefix in PREFIXES:
        count = cast(int, totals[f"Remaining {prefix}"])
        if count:
            print(f"  {prefix}: {count}")
