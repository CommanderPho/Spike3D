---
name: Versioned batch pickles
overview: Add `--make-versioned-results` (post-hoc snapshot of canonical session pickles) and `--use-versioned-results` (load/save against that named snapshot) to ProcessBatchOutputs_qclus1246789_Only.ipy, wired through Jinja path construction and GL scratch staging so versioned work never races with clean overwrites of the canonical stems.
todos:
  - id: helper-class
    content: Add BatchResultVersionHelpers (path naming + make_versioned_copies) in pythonScriptTemplating.py
    status: completed
  - id: jinja-suffix
    content: Append _{version} to local/global load+write stems in python_template.py.j2 when versioned_results_name set
    status: completed
  - id: scratch-stage
    content: Stage versioned pickle relpaths in GreatlakesTurboToScratchHelpers when use-versioned
    status: completed
  - id: ipy-cli
    content: Wire --make-versioned-results / --use-versioned-results in ProcessBatchOutputs_qclus1246789_Only.ipy (early exit copy vs phase injection + job_suffix)
    status: completed
  - id: docs-examples
    content: Document the make/use workflow in the CALL EXAMPLES block
    status: completed
isProject: false
---

# Versioned batch result pickles额定# Versioned batch result pickles: CLI snapshot + resume paths for qclus1246789 batch runs, isolating named pickle copies from canonical stems so clean overwrites and versioned resumes can coexist.