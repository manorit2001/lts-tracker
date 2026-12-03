# Upstream tracker

Track which commits from a forked Git branch have been upstreamed.

## Requirements

Python 3.10 and Git. For the full setup, run `python3 upstream-tracker.py setup`; it installs the dependencies plus optional local embedding model (~162 MB) and prints the run command. See [Patch-embedding reranking](#patch-embedding-reranking). For a core-only install without the model, use:

    pip install -r requirements.txt

## Usage

Run inside a repository containing both branches:

    python3 upstream-tracker.py track <upstream-branch> <forked-branch> [tag]

The tracker runs the selected passes from scratch on each invocation. It writes output.csv and output.xlsx. Tag verification requires a tag, local embedding reranking requires the model and its optional dependencies, and service-backed steps run only when configured.

Add `--resume` to continue from the checkpoint, or `--status` to show the resume point and available saved passes. Checkpoints are reused only when the refs, selected passes, and relevant settings match. If all selected passes are complete, resume regenerates the reports without running them again, except that checkpoints with older advisory scoring refresh pass 5 once. That refresh preserves later passes and partial AI classification progress; configured embedding inference may run again, but AI classification and archive searches are not repeated. A plain invocation always starts from pass 1.

AI classification also saves `.upstream-tracker-cache/checkpoint.json` after each batch of up to 20 commits. If interrupted, `--resume` keeps saved batches and retries unsaved work; in-flight requests may finish before the process exits. Empty, malformed, incomplete, or invalid-label responses are retried up to three times, then tracking stops without saving the failed batch. A valid model answer of `Unknown` still counts as completed. Resetting the checkpoint discards partial classification progress.

Each saved pass also writes readable snapshots to `.upstream-tracker-cache/pass-N/output.csv` and `output.xlsx`; pass 6 refreshes them after each completed AI batch, with blanks for pending commits. These files are for inspection; `checkpoint.json` controls resume. Snapshots are replaced when that pass saves again, so files for later passes may still describe an older run after a reset or restart. Final reports in the working directory are still written only when tracking finishes.

Use `--reset-checkpoint NUM` to move the resume point to **after** saved pass NUM without running anything. For example, to rerun pass 5 onward when pass 4 was saved:

    python3 upstream-tracker.py track <upstream-branch> <forked-branch> --reset-checkpoint 4
    python3 upstream-tracker.py track <upstream-branch> <forked-branch> --resume

Use `--reset-checkpoint 0` to resume from pass 1. Use `--delete-all-checkpoints` to remove every checkpoint in the cache and exit. You can move between saved passes until a rerun saves new results, which replaces any later snapshots from the previous run. Older checkpoints contain only the last completed pass; a fresh run records one snapshot per completed pass.

## Pass results

Each pass prints its own result: metadata and links found, headline matches, relevant candidates, classification successes/failures, authors/owners, or archive matches. Remaining commits are grouped as `UPSTREAM`, `FROMLIST`, `PENDING`, and `Others`; other and unprefixed subjects start in `Others`. Finding a posting moves an unmatched commit into the console's `FROMLIST` count, and an upstream match outside the selected tag belongs to `UPSTREAM`. Original subjects and saved status fields remain unchanged. Archive passes also show how many original `PENDING` commits are now upstream, have a posting but are not confirmed upstream, or have neither, including how many moved during this pass. Public/internal duplicates count as one posted commit. Posting links and advisory candidates do not prove upstream acceptance. `Unknown` or missing AI labels count as unclassified; upstream commits outside the selected tag still need follow-up. Resumed archive/headline passes count only new matches since the loaded snapshot. Skipped/completed passes do not replay results, and these counts do not change reports or checkpoints.

## Advisory upstream candidates

Pass 3 still accepts 100% normalized headline matches after explicit downstream references have been processed. For other commits it saves up to five headline candidates in the checkpoint without publishing a closest winner or exposing raw headline retrievals in readable reports. Pass 5 combines those candidates with up to five locally retrieved BM25 candidates, deduplicates by full SHA, and compares their actual patches. Only candidates with shared edit anchors, sufficient directional edit overlap and shared net changes survive; oversized or unsupported diffs are not matched from a partial view. The `advisory_bm25_candidates` JSON contains this supported pool, with `headline_similarity`, `patch_similarity` and, for BM25 retrievals, the raw `bm25_score`. Retrieval and diff comparison send nothing to a service.

`upstream closest headline` and `upstream closest sha` are populated only for an accepted exact headline or an unambiguous diff-supported advisory candidate. Advisory winners require at least 40% weighted edit similarity and a five-point lead over the next supported candidate; otherwise the closest fields stay blank. Unselected pools remain available in the checkpoint for investigation but are omitted from readable reports, so similar boilerplate for different hardware is not presented as a recommendation. The report separates `headline similarity` (0–100), `upstream diff similarity` (0–100) and `upstream embedding cosine` (−1–1), replacing the generic `score`. These are similarity measures, **not confidence probabilities or evidence of equivalence**. Advisory matching never changes status.

Patch and series URLs are normalized to their configured report destinations on discovery and export, including checkpoint snapshots, report merging and series conversion. Public Lore mirror links become `https://lore.kernel.org/...`; `INTERNAL_LORE_LINK_BASE` is the complete internal destination prefix, without an appended search scope. Legacy internal `/all/` and `/lore/` report paths are repaired too. This also repairs links read from older checkpoints without another archive search, but does not establish that the public destination is accessible.

Ranking the upstream history requires additional time and memory. Query scoring uses up to four threads on a shared index. Set `SKIP_PASSES = (5,)` to skip advisory matching without skipping tag verification.

## Patch-embedding reranking

Embeddings score every supported candidate in the combined headline/BM25 pool in pass 5, after SHA extraction and tag verification. Ranking prioritizes edit similarity, with cosine secondary; high cosine cannot override a weaker diff or resolve an ambiguous closest winner. Local inference processes each available patch text (up to the existing 16 KiB cap) sequentially in UTF-8-safe chunks of at most 2 KiB, using batch size one, then byte-length-weights the chunk vectors. This preserves the bounded formatted text, not the rest of the Git show output; truncation fields still report the cap. Results are JSON in `advisory_embedding_candidates`, with the retrieval/edit scores, cosine, query/candidate tracker-truncation flags, and `backend_truncation: "unknown"`. Unsupported embedding inputs retain their diff evidence with a null cosine and explanatory status. Neither similarity nor ranking proves equivalence or changes status. Set `EMBEDDING_BACKEND = None` to retain diff-supported matching but skip embedding inference.

Run `python3 upstream-tracker.py setup` once to install the required and optional embedding dependencies and provision the default local ONNX model. Setup uses the active virtual environment, or creates/reuses `.venv/` when run from system Python. It downloads only the pinned 8-bit ONNX graph (~162 MB) and tokenizer JSON files to `.upstream-tracker-cache/models/jina-embeddings-v2-base-code/<revision>/`; it does not download the larger full-precision or PyTorch weights. This command explicitly consents to those public package/model downloads, not remote inference. The 162 MB weight size is not a RAM estimate. A controlled two-CPU Linux probe including BM25 and local inference peaked at about 930 MiB of Python RSS for ten queries over 101,254 upstream commits; larger workloads may use more memory. The setup command does not read or modify `config.py`.

Local inference uses that default model path when `EMBEDDING_MODEL_PATH` is unset. Set `EMBEDDING_MODEL_PATH` only to override it with another provisioned FastEmbed-compatible directory. Setup prints a run command for the environment it installed into. A manually provisioned directory must contain FastEmbed's `onnx/model.onnx` plus its tokenizer/config JSON files. Without setup or a provisioned model, reranking is skipped and BM25 results are still reported. The tracker never downloads a model during ordinary runs.

Remote inference requires both `EMBEDDING_BACKEND = "remote"` and `SEND_PATCH_CONTENT_TO_EMBEDDING = True` in config.py. Set `EMBEDDING_API_URL` to the full OpenAI-compatible embeddings endpoint, `EMBEDDING_MODEL` to its model name, and optionally `EMBEDDING_API_KEY` in the environment. HTTPS is required except for loopback HTTP. This sends bounded downstream and shortlisted upstream patch content, including code and paths, to that endpoint; chat LLM consent does not authorize it. No provider fallback occurs. Each patch is capped at 16 KiB of raw diff and formatted text; tracker-side truncation is recorded. A backend may impose a smaller token limit or truncate independently, which the tracker cannot detect; false tracker flags do not mean the whole patch was assessed. Empty, binary-only, mode-only or otherwise non-text patches are unscored. Merge commits use their first-parent unified diff. Local and remote backends make no requests when there are no candidates.

## Optional local configuration

Pass 2 (Downstream Metadata) runs immediately after Git Cherry. It checks explicit upstream SHA references before headline matching, retaining unavailable or non-ancestor references as `backport sha`. For `UPSTREAM:` and `FROMLIST:` commits, it also extracts developer-supplied `Link:` posting URLs: Lore, `patch.msgid.link`, Message-ID-based Patchwork links and configured archive hosts. Bare posting URLs are used only without `Link:` trailers. This local pass includes prefixed commits already matched by Git Cherry. Non-posting links are ignored, and existing evidence is preserved. A posting is not proof of upstream acceptance; its link suppresses only the corresponding archive's searches.


Copy the neutral template without replacing an existing local file:

    cp -n config.py.template config.py

Edit config.py in the tracker checkout, not in the repository being analyzed. The file is ignored by Git. Use `--help` to see pass numbers and set `SKIP_PASSES` to skip any except pass 1 (Git Cherry). For example, to skip AI classification, both b4 digs, and both Lore searches:

    SKIP_PASSES = (6, 8, 9, 10, 11)

Set `HEADLINE_PREFIXES` to add labels ignored during headline matching; the defaults are `UPSTREAM:`, `FROMLIST:`, and `PENDING:`.

Public and internal `b4 dig` (passes 8 and 9) run before the subject searches and fill the same link fields. Both Lore searches (passes 10 and 11) only fill missing links and preserve all posting metadata from earlier matches. Internal Lore can prefer postings tagged for the forked branch when `INTERNAL_LORE_BRANCH_TAG_PATTERN` is configured as a regex template using `{major}` and `{minor}`; the default is empty, so no branch-tag preference applies. Replies and forwards are excluded locally before internal candidate ranking. Public dig can send patch IDs, subjects, author email addresses, and message IDs from `Link:` trailers to the selected archive. To disable it and keep subject searching, add 8 to `SKIP_PASSES`. Internal dig requires `INTERNAL_LORE_BASE`. `INTERNAL_LORE_PATCH_PREFIX` (default empty) sets the patch prefix used for internal Lore patch searches.

Public Lore search (pass 10) runs when setup has installed lore-mcp (requires Node.js and npm). Before installing it, setup asks for `y/N` approval to fetch the pinned GitHub revision. Approval allows Git downloads for that npm command only, including with npm 12; global npm settings are unchanged. Declining or unavailable interactive input skips the installation; an already-installed CLI is reused without prompting. Internal Lore search (pass 11) also needs `INTERNAL_LORE_BASE`, which has no default. Environment variables for archive URLs, scopes, and model paths take precedence over local configuration.

Lore citation verification (pass 12) checks Lore citations in commit messages and tracks later revisions of the cited series. It runs after the archive searches.

Searches send commit headline terms and can also include the author's first name. These requests go to the selected archive even when no LLM is configured. An LLM is not required for archive matching.

Search-query HTTP 404 responses count as no matches without per-query warnings. Internal Lore prints an end-of-pass summary of newly matched, not-found, and failed commits; the total linked count also includes earlier passes. Other search failures are reported with the commit SHA and headline. Archive preflight failures, including HTTP 404, are still reported and prevent the search from starting.

## Optional LLM features and data sent

LLM use is optional. Set these values in the ignored `config.py`:

    ANTHROPIC_BASE_URL = "https://api.example.invalid"
    LLM_API_KEY = "replace-with-a-provider-key"
    LLM_MODEL = "provider/model"

These are placeholders; use the endpoint, key, and LiteLLM model name for a provider you trust. Protect `config.py`: it contains a credential and is ignored by Git. LLM settings are not read from environment variables.

Classification also requires the two label maps in `config.py`. When classification is enabled and still needs to run, a minimal LLM preflight checks the endpoint before tracking starts. Classification sends up to eight concurrent batches of up to 20 commits with the configured label descriptions and git show --stat output (commit metadata, changed paths and statistics) to the configured LLM. This process spaces request starts, including retries, at least 3.1 seconds apart; other processes using the same service are not accounted for.

Classification appends raw LLM responses to `.upstream-tracker-cache/llm-responses.jsonl` in the tracker checkout. The log may include reasoning and sensitive commit details the model repeats; it is created with owner-only permissions.

LLM settings do not control archive searches, and disabling the LLM does not mean all network traffic is disabled: configured archive searches still disclose their search terms to the selected archive. Metadata may also be sensitive; review it before using any remote endpoint. Archive CLI subprocesses receive runtime, proxy, and CA settings, not the LLM API key, but credentials embedded in HOME or proxy configuration may still be available to those tools.

## Series conversion

`upstream-tracker.py series-report` converts commit-level workbooks to series-level workbooks. Series grouping uses verified internal posting IDs, with public IDs as fallback when no internal posting is known. An internal standalone posting stays standalone even if its public counterpart belongs to a series. The Series Link points to the internal series or standalone posting where available; the Lore Link provides public evidence when available and stays blank otherwise. Titles retain revision and RESEND labels and include the date encoded in a verified series ID when available. Different revisions are not merged just because their subjects or message-ID stems look similar.

Conversion automatically recovers missing IDs from known patch links using the configured archives. When posting metadata is missing, it fetches the exact linked message to recover its subject and sender. For numbered postings, it fetches the thread and checks its headers to verify the cover or first-patch ancestry; it does not repeat patch searches or AI classification, and never changes the input workbook. Known series IDs are reused, and unconfigured archives are skipped. Expected not-found results and real lookup failures are reported separately. Use a new output path to preserve an existing workbook, for example `series-report -i output.xlsx -o series-reviewed.xlsx`.

## Merging reports

`upstream-tracker.py merge-reports OLD NEW [-o merged.xlsx] [--force]` refreshes an earlier commit report from a new run. It keeps the extra columns in OLD, updates the fields carried by NEW, and adds NEW's new rows. It writes to `merged.xlsx` by default and refuses to overwrite an existing output unless `--force` is given.

## License

GPL-2.0-only. See [LICENSE](LICENSE).
Copyright (C) 2026 Texas Instruments Incorporated - https://www.ti.com/
