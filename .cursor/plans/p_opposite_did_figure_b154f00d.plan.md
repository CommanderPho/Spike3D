---
name: P_opposite DiD figure
overview: "Add a two-bar follow-up to the session-mean P_opposite Laps-vs-PBE figure: plot the PBE−Laps gap in pre-delta and post-delta, then test the difference of those differences with the same session-level sign-flip."
todos:
  - id: extend-compute
    content: Extend compute_laps_vs_pbe_session_mean_p_short to return P_opposite pre/post gaps and the paired DiD sign-flip on complete sessions
    status: completed
  - id: notebook-figure
    content: Add a notebook cell after the current four-bar P_opposite figure that plots the two gap bars and the DiD bracket
    status: completed
isProject: false
---

# P_opposite difference-of-differences figure

## What the current figure already does

The open notebook cell in [PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\PhoDibaPaper2024Book\PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb) plots four session-mean `P_opposite` bars (Laps/PBEs × pre/post) from `PrePostDeltaDistributionComparison.compute_laps_vs_pbe_session_mean_p_short` in [PhoDiba2023Paper.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py). Pre-delta uses `P_Short`; post-delta uses `P_Long = 1 - P_Short`. The `**` / `***` brackets are already two-sided session sign-flips of PBE minus Laps within each period.

## New figure

Two bars, same visual language as the current cell (black animal markers, grey session lines, `add_significance_bars`):

- Pre-delta bar: session `P_opposite_PBE − P_opposite_Laps`
- Post-delta bar: same contrast after converting post means to `P_Long`
- One bracket between the two bars: paired two-sided session sign-flip of `(post gap) − (pre gap)`

Only sessions with Laps and PBEs in **both** periods enter the bars and the test, so the bracket matches the paired DiD.

Y-axis: session-mean `P_opposite` PBE − Laps. X labels: `pre-Δ`, `post-Δ`. Draw a zero line. Keep the current marker map (`gor01` circle, `vvp01` triangle, `pin01` square).

## Stats detail

`compute_laps_vs_pbe_session_mean_p_short` currently stores post `delta_pbe_minus_laps_post` on `P_Short`. On displayed `P_opposite`, the post gap is the negative of that value:

- `pre_gap = mean_pbe_pre − mean_laps_pre`
- `post_gap = (1 − mean_pbe_post) − (1 − mean_laps_post) = mean_laps_post − mean_pbe_post`
- `did = post_gap − pre_gap`

Reuse the existing exact / Monte Carlo session sign-flip already nested in that method (`n_permutations=30000` in the notebook). Do not reuse the raw `P_Short` post p-value as the DiD test.

## Code changes

1. Extend `compute_laps_vs_pbe_session_mean_p_short` to also return complete-session `P_opposite` gaps and the DiD sign-flip (`pre_gap`, `post_gap`, `did`, `p_value`, `n_sessions`). Keep the existing per-period `P_Short` tests unchanged.
2. Insert a new notebook cell immediately after the current four-bar `P_opposite` cell that consumes that payload and draws the two-bar figure. The notebook is already in context, so it can be edited.

`add_significance_bars` currently forces `ylim` floor at 0. After drawing, restore a y-limit that still shows the zero line and any negative session gaps.

Do not run tests or re-execute the notebook unless asked.