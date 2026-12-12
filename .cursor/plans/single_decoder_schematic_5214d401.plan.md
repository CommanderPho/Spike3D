---
name: Single decoder schematic
overview: Redraw the heuristic-v2 schematic so panels A–D follow one decoder, long_RL from the epoch 86 bundle, and only show the join, bridge, gap, and range decisions that decoder actually makes.
todos:
  - id: lock-long-rl
    content: Retarget panels B and D in plot_heuristic_v2_subsequence_schematic to long_RL runs, intrusion bin 17, and trv bins 11–13; point E at joint 0.
    status: completed
  - id: rewrite-svg
    content: Call the function once to rewrite the heuristic-v2 schematic SVG.
    status: completed
isProject: false
---

# Single-decoder schematic

Panels A–D of [`plot_heuristic_v2_subsequence_schematic`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py) currently mix decoders. A and C are `long_RL`; B’s four columns are `short_LR` and `long_LR`; D’s “fewer than 3 bins” column is `short_LR`. Lock A–D to `long_RL` (navy `#1b115a`), the decoder already drawn across the full epoch in A.

Epoch 86 `long_RL` has no flicker, no jump, and no stationary dwell, and no run shorter than 3 bins. Same rule as panel C (this example has no reversal, so the figure shows the gap it does have): do not import those cases from another decoder.

Position-like bins on this decoder (the blue points in A, score ≥ 0.55):

- bins 3–9, kept, range 52 cm
- bins 11–13, rejected (`trv`), range about 9 cm
- bins 15, 16, 18, 19 kept, bin 17 bridged intrusion, range 78 cm

## Panel changes

- **A.** Unchanged: full `long_RL` posterior, pass bin 7, fail bin 0.
- **B.** Replace the four mixed-decoder columns with one full-width axis on A’s time axis. Plot every `long_RL` bin with score ≥ 0.55. Solid segments on the two kept runs and on bins 11–13. Dotted connector from bin 16 to 18 and an open marker on bin 17. Header: “Those positions are joined, and a one-bin intrusion is bridged.”
- **C.** Already this decoder’s two kept sweeps and the gap between bin 9 and bin 15. Leave the rule; it is the same trace as B.
- **D.** Three `long_RL` columns, all subsets of B: bins 11–13 rejected (range within 10.7 cm), bins 3–9 kept (52 cm), bins 15–19 kept (78 cm). Remove the `short_LR` “fewer than 3 bins” column. The 3-bin threshold stays in the footer.
- **E.** Stays multi-decoder, because that rule is overlap across decoders. Select the joint that contains the followed sweep (`long_RL` start bin 3, joint 0, with `short_RL` bins 12–20), instead of `idxmax` on decoder count, so a tie cannot land on the short-only joint.

Assertions that name `short_LR` start bin 4, `long_LR` flicker bin 19, the jump split, and the stationary bins are replaced with assertions on the `long_RL` runs, bin 17’s `intr` reason, and the `trv` bins. After the edit, call the function once to rewrite the SVG under `Figures/UneditedSources/Figure - Heuristic V2 Subsequence/`.