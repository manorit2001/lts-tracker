# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A tool for tracking which commits from a downstream Git branch have been upstreamed to another branch. It supports Linux kernel and U-Boot workflows and can be used with other branch pairs.

The tool performs these passes:
1. **Git Cherry**: Identify commits not in upstream.
2. **Downstream Metadata**: Verify explicit upstream SHAs and extract developer posting links from UPSTREAM/FROMLIST commits.
3. **Headline Matching**: Fuzzy-match unresolved commit headlines.
4. **Tag Verification**: Check the tag if given.
5. **Advisory Candidates**: Shortlist upstream candidates with bm25s and rerank locally when the model is available.
6. **AI Classification**: Optional LLM categorization.
7. **Author Extraction**: Extract author and sign-off information.
8. **Public b4 Dig**: Look up unlinked commits using patch IDs, then subject and author.
9. **Internal b4 Dig**: Do the same against a configured internal archive.
10. **Lore Search**: Search the public archive once setup has installed lore-mcp.
11. **Internal Lore Search**: Also requires an explicit INTERNAL_LORE_BASE.
12. **Lore Citation Verification**: Checks Lore citations in commits and tracks later revisions.

## Running the Tool

### Basic Usage
```bash
python3 upstream-tracker.py track <upstream-branch> <forked-branch> [tag]
python3 -m upstream_tracker track <upstream-branch> <forked-branch> [tag]

# Example:
python3 upstream-tracker.py track upstream-branch downstream-branch

# Example with tag verification:
python3 upstream-tracker.py track upstream-branch downstream-branch v2024.04
```

**Note**: The `track` subcommand must be run from within a git repository that contains both branches being compared.

### Optional AI and archive features

All passes run from scratch by default; use --resume to continue after a saved pass or --status to inspect it. Set SKIP_PASSES in the tracker's local config.py to omit passes other than Git Cherry. AI classification requires a local taxonomy and ANTHROPIC_BASE_URL, LLM_API_KEY, and LLM_MODEL; archive searches are independent of LLM setup. See README.md for configuration and what each service receives.

### Output
- `output.csv`: Main results file
- `output.xlsx`: Excel version of results

### Cache and resume files
All state lives in `.upstream-tracker-cache/` in the tracker checkout:
- `checkpoint.json`: resume state, written after each saved pass and each AI batch
- `pass-N/output.csv` and `output.xlsx`: per-pass snapshots for inspection
- `llm-responses.jsonl`: raw LLM responses (owner-only permissions)
- `models/`: local embedding model; `lore-mcp/`: Lore CLI installed by setup

## Dependencies

Python 3.10+ and Git are required. Run `python3 upstream-tracker.py setup` for the full setup, or install only the core dependencies with:
```bash
pip3 install -r requirements.txt
```

## Tests

Tests use pytest:
```bash
python3 -m pytest tests
```

## Code Architecture

`upstream_tracker/` is the importable application package. `__init__.py` dispatches subcommands and `cli.py` runs the tracking passes; `git_analysis.py`, `matching.py`, `classification.py`, and `archives.py` own their corresponding pass logic. `checkpoint.py` persists progress for resuming runs, and `utils/` contains LLM and configuration helpers. The root `upstream-tracker.py` remains a thin launcher, with `merge-reports` and `series-report` as subcommands.

### Key Data Structures

The tool uses a pandas DataFrame with these evolving columns:
- `status`: Initially `+` (not upstreamed) or `-` (upstreamed), gets updated through passes
- `sha`: Commit SHA from the forked branch
- `headline`: Commit subject line
- `headline similarity`: Headline similarity (0–100) for an accepted or supported closest match
- `upstream diff similarity`: Weighted edit similarity (0–100), not equivalence confidence
- `upstream embedding cosine`: Optional embedding similarity (−1–1)
- `upstream closest headline` / `upstream closest sha`: Accepted exact headline or unambiguous diff-supported advisory winner; blank otherwise
- `advisory_headline_candidates`: Checkpoint-only Pass 3 retrieval pool; omitted from readable reports
- `backport sha`: SHA found in commit message but not yet in upstream
- `author`: Commit author name
- `owner`: Sign-off name (falls back to author if no sign-off found)
- `type`: Label from the local classification taxonomy, or Unknown
- `component`: Label from the local classification taxonomy, or Unknown

### Multiprocessing Architecture

Headline matching and author extraction use top-level workers initialized with their read-only inputs or repository handle. Lore searches retain their existing fixed-size pools. AI classification runs batches in a thread pool of 8 workers, with request starts spaced at least 3.1 seconds apart.

### Important Functions

- `git_analysis.git_cherry_to_pandas()` and `check_upstream_in_tag()`: Git status and upstream SHA analysis.
- `matching.strip_tracker_prefix()` and `find_headline_matches()`: Headline normalization and RapidFuzz matching.
- `classification.classify_batch()`: LLM commit categorization.
- `archives.search_lore_for_patches()` and `search_internal_lore_for_patches()`: Configured archive searches.
- `git_analysis.update_list_of_author()`: Extracts author and sign-off information.

### AI Classification Details

- Uses `litellm` library for LLM API calls
- Prompt includes commit headline + `git show --stat` output
- Structured output format enforced via regex parsing
- Up to 3 attempts per batch of 20 commits; a batch that still fails is not saved
- Requests are spaced at least 3.1 seconds apart; 120-second timeout per request
- Only processes commits with `status == "+"`

### Headline Prefixes

`HEADLINE_PREFIXES` in `config.py` lists commit-message labels removed during headline matching. Its defaults are `UPSTREAM:`, `FROMLIST:`, and `PENDING:`.

## Common Development Patterns

### Testing Changes

To test modifications without affecting real repositories:
1. Create a test git repository with known commits
2. Run the tool on test branches
3. Verify output CSV contains expected status values

### Debugging Fuzzy Matching

Check `output.csv` (or the `pass-N` snapshots in `.upstream-tracker-cache/`) for:
- Match scores (look for near-misses in 90-99 range)
- Filtered headlines (verify configured prefix stripping works)
- Upstream closest matches (validate correct upstream commit found)

### Adding New Classification Categories

Set these label-to-description dictionaries in the ignored config.py:
- `CLASSIFICATION_TYPES`: File type classifications
- `CLASSIFICATION_COMPONENTS`: Component area classifications

The prompt and response parser use the configured labels.

## Known Behaviors

- Duplicate commits in input are automatically dropped (uses `drop_duplicates()`)
- SHA-based status updates (Pass 2) verify commit exists in upstream tree using `git merge-base`
- If no sign-off found, author name is used as owner
- Final status values: `"Upstreamed"`, `"Not Upstreamed"`, `"Headline match"`, `"Upstream not in <tag>"`, or a 40-char upstream SHA
- Empty `type` and `component` columns when AI classification disabled or skipped
