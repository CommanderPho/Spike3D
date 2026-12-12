---
name: analyze-gen-scripts-batch-logs
description: Transfers Great Lakes gen_scripts batch logs via Spike3D scripts/copy_gen_scripts_logs.py (PhoGlobusHelpers upstream), waits for Globus completion, then opens the most recent logs per session and reports success vs errors. Use when the user asks to pull/copy gen_scripts logs, check GL batch run status, or analyze Slurm .out/.err/.log files after a ProcessBatchOutputs chain.
disable-model-invocation: true
---

# Analyze gen_scripts batch logs

## Goal

1. Run the Spike3D passthrough that copies recent GL `gen_scripts` logs to the local dest.
2. Wait until the transfer finishes.
3. For each session folder that received logs, open the most recent logs (3 per suffix, matching the copy filter).
4. Report whether each run succeeded, failed, or is incomplete.

## Step 1 — Transfer (required)

From the Spike3D repo root, run with **`--wait`** and **`--n-most-recent 3`**:

```bash
uv run python scripts/copy_gen_scripts_logs.py --wait --n-most-recent 3
```

On Windows Apogee with the project venv already active, this is equivalent:

```powershell
& .\.venv\Scripts\python.exe .\scripts\copy_gen_scripts_logs.py --wait --n-most-recent 3
```

### What the script already does

`scripts/copy_gen_scripts_logs.py` only loads and calls the PhoGlobusHelpers upstream `main`. That CLI:

- Source default: `scratch` → dest default: `apogee` (`K:/scratch/gen_scripts/`)
- Lists recursive `*.log` / `*.err` / `*.out` under remote `gen_scripts`
- Keeps the **N most recent of each suffix per session `parent_path`** (`get_only_most_recent_log_files`)
- With `--n-most-recent 3`: up to 3 `.err` + 3 `.log` + 3 `.out` per session folder
- `--wait`: block until Globus completes (and apply local mtimes when dest is local)

Do **not** reimplement the Globus listing/filter. Pass flags through this script only.

Optional overrides (only if the user asks):

- `--source turbo|scratch`
- `--dest apogee|lab|rmbp`
- `--max-num-day-ago N` (default `0` = today)
- `--login` if auth tokens are missing
- `--dry-run` to list paths without transferring

If transfer fails with auth, re-run once with `--login --wait --n-most-recent 3`.

## Step 2 — Locate local logs

After a successful wait, local dest (Apogee default):

- `K:/scratch/gen_scripts/run_<session_id>/`

Session folders look like `run_kdiba_gor01_one_2006-6-08_14-26-15`.

Prefer files whose mtime is from this transfer (today / just updated). Per session folder, select:

1. Up to **3 most recent `.out`**
2. Up to **3 most recent `.err`**
3. Up to **3 most recent `.log`**

(same grouping the upstream filter uses). If a suffix has fewer than 3, use what exists.

When summarizing “the latest run” for a session, weight the newest `.out` first; use matching `.err` for the same job id / phase token when present.

Log names typically include phase tokens: `_Clean-`, `_Continued-`, `_Final-`, `_Figure-`, plus job id.

## Step 3 — Analyze each selected log

Read each selected file (tail heavily if huge; still scan for error markers).

### Treat as **FAILED** if any of:

- Python `Traceback (most recent call last):`
- Uncaught `Error` / `Exception` / `AssertionError` / `FileNotFoundError` / `MemoryError` / `Killed` / OOM killer text
- Slurm / batch: `TIMEOUT`, `CANCELLED`, `FAILED`, non-zero exit clearly logged
- Pickle corruption / incomplete save without a later successful save of the same target
- Explicit `ERROR:` lines that abort the session (not mere `WARN:`)

### Treat as **SUCCESS** if:

- No fatal markers above, **and**
- Normal completion signals such as: `saved pickle file`, completion-function `done`, phase chain finished, script exit without traceback
- For `.err`: empty or only expected noise (library warnings) with a clean matching `.out`

### Treat as **INCOMPLETE / UNKNOWN** if:

- Log ends mid-computation with no completion or failure footer
- Only partial phase output (e.g. Continued started, no Final yet) when the user expected a full chain
- Transfer brought older logs only (mtime not from this batch day) — say so

## Step 4 — Report format

Give a short verdict table, then details only for non-success:

```markdown
## Batch log verdict

| Session | Latest phase/file | Status | Evidence |
|---------|-------------------|--------|----------|
| kdiba_gor01_one_2006-6-08_14-26-15 | ..._Final-123.out | SUCCESS | saved pickle / no traceback |
| kdiba_vvp01_two_2006-4-10_12-58-3 | ..._Continued-456.out | FAILED | Traceback: ... |

### Failures / incomplete
- session / file: one-line root cause + suggested next step (retry_from_*, re-run --phases, check pickle)
```

Cite log paths with clickable workspace links when under a workspace root; for `K:\...` use `file:///` links.

## Rules

- Always use `--wait` unless the user says the transfer already finished.
- Default `--n-most-recent 3` unless the user overrides.
- Do not invent session status without opening the log contents.
- Do not run unrelated tests or batch generators as part of this skill.
- Prefer the Spike3D passthrough script over calling PhoGlobusHelpers paths by hand.
