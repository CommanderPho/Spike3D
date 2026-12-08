---
name: HeuristicsResult subseq helpers
overview: Centralize heuristic-subsequence flattening and PBE-epoch promotion on `HeuristicsResult`, keep exporting only raw `ripple_heuristic_subsequences_df` after regular PBE heuristics, and have the PBE figure call the new classmethods instead of nested helpers.
todos:
  - id: move-promotion-classmethod
    content: Add HeuristicsResult.build_PBE_epochs_from_subsequences_df classmethod (move logic from nested _subfn_; add time_bin_size arg; single-line signature)
    status: completed
  - id: harden-batch-subseq-csv
    content: In compute_and_export_... after heuristic recompute, always rebuild/store ripple_subsequences_df and export (ripple_heuristic_subsequences_df)_tbin CSV
    status: completed
  - id: rewire-figure
    content: Replace figure nested helper + flatten call with HeuristicsResult classmethods; keep local heuristic recompute + figure-only PBE_epochs CSV
    status: completed
  - id: attrs-docs
    content: Update uses=/docstrings to point at HeuristicsResult helpers; note notebook can reuse later
    status: completed
isProject: false
---

# Centralize subsequence helpers on HeuristicsResult (no promotion export yet)