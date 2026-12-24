#!/usr/bin/env python3
"""PostBatchCopyResults — headless Great Lakes SSH script converted from ``PostBatchCopyResults.ipynb``.

Moves per-session batch outputs into shared ``collected_outputs`` / AcrossSession folders
without requiring a Jupyter kernel.

Run groups match the notebook cell tags (``run-main`` also includes the untagged copy/table pipeline):

  --run-main                 copy session H5 into collected_outputs, write copydict, build combined tables
  --run-copy-sess-files      copy session-folder files matching --session-file-glob into collected_outputs/{batch_day}_{host}/
  --run-copy-sess-inst-fr    merge session inst-FR exports into across-session pickles; build combined CSV/PKL tables under collected_outputs/{batch_day}_{host}/
  --run-copy-scratch-to-turbo  copy new session outputs from GL scratch session folders to Turbo
  --run-clean-old-files      delete/archive old backup files in session data folders; opt-in Output-folder cleanup via --clean-output-folder
  --all                      run all groups (main, inst-FR, scratch->turbo, cleanup)

Usage (on remote, e.g. Great Lakes)::

    # Preview (default dry-run)
    python PostBatchCopyResults.py --run-main
    python PostBatchCopyResults.py --run-clean-old-files

    # Apply
    python PostBatchCopyResults.py --run-main --execute
    python PostBatchCopyResults.py --run-copy-sess-files --session-file-glob 'loadedSessPickle*.pkl'  --execute
    python PostBatchCopyResults.py --run-copy-sess-inst-fr --execute
    python PostBatchCopyResults.py --run-copy-scratch-to-turbo --execute
    python PostBatchCopyResults.py --all --execute

    # Optional extras on --run-main
    python PostBatchCopyResults.py --run-main --execute --copy-figures --post-compute

    # Explicit data root / dates
    python PostBatchCopyResults.py --run-main --execute --data-root /nfs/turbo/umms-kdiba/Data --batch-day-date 2026-10-29 --host-tag GL --result-date 2026-10-20


    python PostBatchCopyResults.py --run-main --data-root /nfs/turbo/umms-kdiba/Data --batch-day-date 2026-10-30 --result-date 2026-10-30    
    
    python PostBatchCopyResults.py --run-clean-old-files --data-root /nfs/turbo/umms-kdiba/Data
    python PostBatchCopyResults.py --run-clean-old-files --data-root /nfs/turbo/umms-kdiba/Data --scripts-output-path /nfs/turbo/umms-kdiba/Data/Output/gen_scripts --collected-outputs-path /nfs/turbo/umms-kdiba/Data/Output/collected_outputs --clean-cutoff-date 2026-12-23 --clean-output-folder collected_outputs --clean-output-conditional-glob collected_outputs:h5:**/*.h5 --clean-output-conditional-glob collected_outputs:pkl:**/*.pkl

    --execute 

    python PostBatchCopyResults.py --run-main --data-root /scratch/kdiba_root/kdiba99/halechr/Data --batch-day-date 2026-11-04 --host-tag GL --result-date 2026-11-04 #  --execute


IPython to Avoid High Import Costs:
``bash
    cd '/scratch/kdiba_root/kdiba99/halechr/repos/Spike3D_ExploreEnv/Spike3D'
    deactivate
    source /scratch/kdiba_root/kdiba99/halechr/repos/Spike3D_ExploreEnv/Spike3D/.venv/bin/activate
    export SPIKE3D_REPO_ROOT='/scratch/kdiba_root/kdiba99/halechr/repos/Spike3D_ExploreEnv'
    git pull
    ./scripts/unix/repos_pull_changes.sh
    uv run ipython
```

```ipython
    %load_ext autoreload
    %autoreload 3
    import PostBatchCopyResults as pbcr

    _out = pbcr.main(['--run-copy-sess-inst-fr', '--data-root', '/scratch/kdiba_root/kdiba99/halechr/Data', '--result-date', '2026-11-10', '--execute'])

    _out = pbcr.main(['--run-copy-sess-inst-fr', '--data-root', '/scratch/kdiba_root/kdiba99/halechr/Data', '--result-date', '2026-11-10'])


    ## your commands here:
    _out = pbcr.main(['--run-copy-scratch-to-turbo'])

    _out = pbcr.main(['--run-copy-scratch-to-turbo', '--scratch-to-turbo-collected-outputs-only', '--result-date', '2026-11-11'])

    ## clean-old-files on Scratch (GL) — dry-run by default; add '--execute' to apply
    ## Drop older session output/ recomputed_inst_fr_comps (keep files modified on/after --clean-cutoff-date):
    _out = pbcr.main([
        '--run-clean-old-files',
        # '--data-root', '/scratch/kdiba_root/kdiba99/halechr/Data', ## SCRATCH
        '--data-root', '/nfs/turbo/umms-kdiba/Data', ## TURBO
        '--clean-session-rel-search-dir', 'output/',
        '--clean-cutoff-date', '2026-11-11',  # keep today's exports; delete older mtimes
        '--clean-conditional-glob', 'inst_fr_pkl:*recomputed_inst_fr_comps*.pkl',
        '--clean-conditional-glob', 'inst_fr_h5:*recomputed_inst_fr_comps*.h5',
    ])
    # ... same args + '--execute' to apply

    ## Output-folder cleanup (opt-in). Session-folder cleanup still runs first. cleanup-only runs may target explicit Turbo Output paths:
    _out = pbcr.main([
        '--run-clean-old-files',
        '--data-root', '/nfs/turbo/umms-kdiba/Data',
        '--scripts-output-path', '/nfs/turbo/umms-kdiba/Data/Output/gen_scripts',
        '--collected-outputs-path', '/nfs/turbo/umms-kdiba/Data/Output/collected_outputs',
        '--clean-cutoff-date', '2026-12-23',
        '--clean-output-folder', 'collected_outputs',
        '--clean-output-folder', 'gen_scripts',
        '--clean-output-folder', 'collected_figures',
        '--clean-output-conditional-glob', 'collected_outputs:h5:**/*.h5',
        '--clean-output-conditional-glob', 'collected_outputs:csv:**/*.csv',
        '--clean-output-conditional-glob', 'collected_outputs:pkl:**/*.pkl',
        '--clean-output-conditional-glob', 'gen_scripts:py:**/*.py',
        '--clean-output-conditional-glob', 'gen_scripts:sh:**/*.sh',
        '--clean-output-conditional-glob', 'collected_figures:png:**/*.png',
        '--clean-output-conditional-glob', 'collected_figures:pdf:**/*.pdf',
        # '--archive-cleaned-output-files',  # move matches into each folder's OLD/ instead of deleting
    ])

    ## Collected Output-folder cleanup.
    _out = pbcr.main([
        '--run-clean-old-files',
        '--data-root', '/nfs/turbo/umms-kdiba/Data',
        '--scripts-output-path', '/nfs/turbo/umms-kdiba/Data/Output/gen_scripts',
        '--collected-outputs-path', '/nfs/turbo/umms-kdiba/Data/Output/collected_outputs',
        '--clean-cutoff-date', '2026-12-23',
        '--clean-output-folder', 'collected_outputs',
        # '--clean-output-folder', 'gen_scripts',
        '--clean-output-folder', 'collected_figures',
        '--clean-output-conditional-glob', 'collected_outputs:h5:**/*.h5',
        '--clean-output-conditional-glob', 'collected_outputs:csv:**/*.csv',
        '--clean-output-conditional-glob', 'collected_outputs:pkl:**/*.pkl',
        # '--clean-output-conditional-glob', 'gen_scripts:py:**/*.py',
        # '--clean-output-conditional-glob', 'gen_scripts:sh:**/*.sh',
        '--clean-output-conditional-glob', 'collected_figures:png:**/*.png',
        '--clean-output-conditional-glob', 'collected_figures:pdf:**/*.pdf',
    ])

    _out = pbcr.main(['--run-copy-sess-inst-fr', '--data-root', '/scratch/kdiba_root/kdiba99/halechr/Data', '--result-date', '2026-11-10'])

    
    _out = pbcr.main([
        '--run-main',
        '--data-root', '/scratch/kdiba_root/kdiba99/halechr/Data',
        '--collected-outputs-path', '/scratch/kdiba_root/kdiba99/halechr/Data/Output/collected_outputs',
        '--scripts-output-path', '/scratch/kdiba_root/kdiba99/halechr/Data/Output/gen_scripts',
        '--result-date', '2026-11-04', '--batch-day-date', '2026-11-04',
    ])

```


"""
from __future__ import annotations

import argparse
import ast
import os
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

os.environ.setdefault('MPLBACKEND', 'Agg')
if hasattr(os, 'getuid'):
    os.environ.setdefault('MPLCONFIGDIR', f'/tmp/mpl-cache-{os.getuid()}')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pandas as pd
from attrs import Factory, define, field

from neuropy.core.user_annotations import UserAnnotationsManager
from neuropy.utils.result_context import IdentifyingContext
from pyphocorehelpers.assertion_helpers import Assert
from pyphocorehelpers.Filesystem.path_helpers import build_cross_root_copydict, copy_movedict, find_first_extant_path, format_copydict_paths, save_copydict_to_text_file, save_filelist_to_text_file
from pyphoplacecellanalysis.General.Batch.pythonScriptTemplating import GreatlakesTurboToScratchHelpers
from pyphoplacecellanalysis.General.Batch.runBatch import BackupMethods, ConcreteSessionFolder, get_file_path_if_file_exists
from pyphoplacecellanalysis.General.Pipeline.NeuropyPipeline import build_decoding_time_bin_size_filename_suffix, parse_decoding_time_bin_size_str
from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionHelpers, AcrossSessionsResults, AcrossSessionTables, AcrossSessionsVisualizations, OldFileArchiver, check_output_h5_files, copy_batch_output_figures_to_common_figures_dir, copy_session_inst_fr_data_to_across_session_pkl

"""
Usage:

    python PostBatchCopyResults.py --run-copy-scratch-to-turbo --result-date 2026-10-29
    python PostBatchCopyResults.py --run-copy-scratch-to-turbo --scratch-to-turbo-collected-outputs-only --result-date 2026-10-30
    python PostBatchCopyResults.py --run-clean-old-files

    pbcr.main(['--run-copy-scratch-to-turbo', '--scratch-to-turbo-collected-outputs-only', '--result-date', '2026-10-30'])



    ## Scratch is the default write root when FORCE_SCRATCH_WRITES=True (auto: <data-root>/Output/{gen_scripts,collected_outputs}):
    python PostBatchCopyResults.py --run-main --data-root /scratch/kdiba_root/kdiba99/halechr/Data --batch-day-date 2026-11-10 --result-date 2026-11-10
    python PostBatchCopyResults.py --run-copy-sess-inst-fr --data-root /scratch/kdiba_root/kdiba99/halechr/Data --batch-day-date 2026-11-26 --host-tag GL --result-date 2026-11-26 --tbin 0.025 --execute
    python PostBatchCopyResults.py --run-clean-old-files --data-root /scratch/kdiba_root/kdiba99/halechr/Data --clean-cutoff-date 2026-11-01
    # cleanup-only runs may pass explicit Turbo Output paths; copy/export runs still must not write Turbo while FORCE_SCRATCH_WRITES=True:
    # optional explicit overrides for copy/export (must not be Turbo while FORCE_SCRATCH_WRITES=True):
    # python PostBatchCopyResults.py --run-main --data-root /scratch/kdiba_root/kdiba99/halechr/Data --collected-outputs-path /scratch/kdiba_root/kdiba99/halechr/Data/Output/collected_outputs --batch-day-date 2026-11-10 --result-date 2026-11-10



## DESIRED:

    python PostBatchCopyResults.py --run-copy-sess-files --data-root /scratch/kdiba_root/kdiba99/halechr/Data --collected-outputs-path /scratch/kdiba_root/kdiba99/halechr/Data/Output/collected_outputs --batch-day-date 2026-11-10 --result-date 2026-11-10 --session-file-glob 'loadedSessPickle*.pkl' --modified-after 2026-11-06
    # session root (not output/): omit --session-file-rel-search-dir or pass '' / '.'

"""

def _today_iso_date() -> str:
    """Return today's local date as ``YYYY-MM-DD`` (used as default for ``--batch-day-date`` / ``--result-date``)."""
    return datetime.now().strftime('%Y-%m-%d')


DEFAULT_HOST_TAG: str = 'GL'
DEFAULT_CLEAN_CUTOFF_DATE: str = '2025-02-20'

DEFAULT_CLEAN_ALWAYS_DELETE_PATTERNS: Dict[str, str] = {
    '.pkltmp': '*.pkltmp',
    '.pkl.bak': '*.pkl.bak',
}

DEFAULT_CLEAN_CONDITIONAL_DELETE_PATTERNS: Dict[str, str] = {
    # '.pkl': '*.pkl',
    'pipeline.pkl': '*loadedSessPickle*.pkl',
    'global.pkl': '*global_computation_results*.pkl',
    ## Numpy files:
    'position.npy': '*.position.npy',
    'mua.npy': '*.mua.npy',
    'pbe.npy': '*.pbe.npy',
    'non_pbe.npy': '*.non_pbe.npy',
    'interpolated_spike_positions.npy': '*.interpolated_spike_positions.npy',
}

CLEAN_OUTPUT_FOLDER_NAMES: Tuple[str, ...] = ('collected_outputs', 'gen_scripts', 'collected_figures')

DEFAULT_SCRATCH_TO_TURBO_FILE_GLOBS: List[str] = [
    'loadedSessPickle*.pkl',
    'output/global_computation_results*.pkl',
    'output/pipeline*.h5',
    'output/pipeline_results*.h5',
    'output/*standalone_epoch_score_shuffle_data_only*.pkl',
]

DEFAULT_SCRATCH_TO_TURBO_COLLECTED_OUTPUT_FILE_GLOBS: List[str] = [
    '*.csv',
    '*.h5',
    '*.pkl',
    # '*ripple_EpochScoreShuffle_df*.csv',
    # '*ripple_EpochScoreShuffle_ByShuffle_df*.csv',
]

# Prefer Scratch Output trees first (GL Turbo is often R/O; match ProcessBatchOutputs_qclus1246789_Only.ipy FORCE_SCRATCH_WRITES).
FORCE_SCRATCH_WRITES: bool = True  # set False when Turbo is writable again / intentionally using Turbo outputs

KNOWN_SCRIPTS_OUTPUT_PATHS: List[str] = [
    '/scratch/kdiba_root/kdiba99/halechr/Data/Output/gen_scripts',
    'K:/scratch/gen_scripts',
    '/home/halechr/FastData/gen_scripts/',
    'output/gen_scripts/',
    '/Users/pho/repo/Pho Secondary Workspace/Spike3DEnv/cloud/turbo/Data/Output/gen_scripts',
    '/home/halechr/cloud/turbo/Data/Output/gen_scripts/',
    '/Users/pho/University of Michigan Dropbox/MED-DibaLabDropbox/Data/Pho/Outputs/output/collected_outputs',
]

KNOWN_COLLECTED_OUTPUT_PATHS: List[str] = [
    '/scratch/kdiba_root/kdiba99/halechr/Data/Output/collected_outputs',
    r'K:/scratch/collected_outputs',
    '/home/halechr/FastData/collected_outputs/',
    '/Users/pho/data/collected_outputs',
    'output/collected_outputs/',
    '/Volumes/SwapSSD/Data/collected_outputs',
    '/Users/pho/Dropbox (University of Michigan)/MED-DibaLabDropbox/Data/Pho/Outputs/output/collected_outputs',
    r'C:/Users/pho/repos/Spike3DWorkEnv/Spike3D/output/collected_outputs',
    '/nfs/turbo/umms-kdiba/Data/Output/collected_outputs',
    '/home/halechr/cloud/turbo/Data/Output/collected_outputs',
]

KNOWN_GLOBAL_DATA_ROOT_PARENT_PATHS: List[str] = [
    '/scratch/kdiba_root/kdiba99/halechr/Data',
    r'/home/halechr/FastData',
    '/Users/pho/data',
    r'/media/halechr/BETAMAX/Data',
    r'/media/halechr/MAX/Data',
    r'W:/Data',
    r'/Volumes/MoverNew/data',
    '/home/halechr/cloud/turbo/Data',
    r'/nfs/turbo/umms-kdiba/Data',
]

NEURON_REPLAY_STATS_CSV_DTYPES: Dict[str, str] = {
    'long_pf_peak_x': 'float64',
    'short_pf_peak_x': 'float64',
    'long_LR_pf2D_peak_x': 'float64',
    'long_LR_pf2D_peak_y': 'float64',
    'long_RL_pf2D_peak_x': 'float64',
    'long_RL_pf2D_peak_y': 'float64',
    'short_LR_pf2D_peak_x': 'float64',
    'short_LR_pf2D_peak_y': 'float64',
    'short_RL_pf2D_peak_x': 'float64',
    'short_RL_pf2D_peak_y': 'float64',
    'long_LR_pf1D_peak': 'float64',
    'long_RL_pf1D_peak': 'float64',
    'short_LR_pf1D_peak': 'float64',
    'short_RL_pf1D_peak': 'float64',
    'peak_diff_RL_pf1D_peak': 'float64',
    'peak_diff_LR_pf1D_peak': 'float64',
}

DEFAULT_LOADED_TRACK_LIMITS: Dict[str, np.ndarray] = {
    'long_xlim': np.array([59.0774, 228.69]),
    'short_xlim': np.array([94.0156, 193.757]),
    'long_ylim': np.array([138.164, 146.12]),
    'short_ylim': np.array([138.021, 146.263]),
}


@define(slots=False)
class PostBatchCopyContext:
    """Resolved paths, sessions, and job-suffix config shared by every run group."""
    batch_day_date: str
    host_tag: str
    batch_date_to_use: str
    result_date_to_use: str
    cutoff_date: datetime
    collected_outputs_path: Path
    collected_figures_path: Path
    scripts_output_path: Path
    global_data_root_parent_path: Path
    included_session_contexts: List[IdentifyingContext]
    all_known_session_contexts: List[IdentifyingContext]
    good_session_concrete_folders: List[ConcreteSessionFolder]
    all_known_session_concrete_folders: List[ConcreteSessionFolder]
    session_basedirs_dict: Dict[IdentifyingContext, Path]
    job_suffix: str = ''
    override_custom_pickle_suffix: str = ''
    included_qclu_values: List[int] = Factory(list)
    minimum_inclusion_fr_Hz: float = 2.0
    laps_decoding_time_bin_size: float = 0.025
    ripple_decoding_time_bin_size: float = 0.025
    is_dryrun: bool = True
    debug_print: bool = False


    @classmethod
    def init_from_paths(cls, batch_day_date: str, host_tag: str, result_date_to_use: str, cutoff_date: datetime,
                        data_root: Optional[Path] = None, scripts_output_path: Optional[Path] = None, collected_outputs_path: Optional[Path] = None,
                        is_dryrun: bool = True, debug_print: bool = False, cleanup_only: bool = False) -> "PostBatchCopyContext":
        """Resolve machine-specific paths and session lists (notebook cell 2). Prefer Scratch Output trees when ``FORCE_SCRATCH_WRITES``.

        cleanup_only: skip Turbo write-path asserts and Output mkdir so ``--run-clean-old-files`` can target explicit Turbo Output folders.
        """
        batch_date_to_use: str = f'{batch_day_date}_{host_tag}'
        turbo_data_root, scratch_data_root, use_scratch_writes = GreatlakesTurboToScratchHelpers.detect_scratch_write_mode(force_scratch_writes=FORCE_SCRATCH_WRITES)
        print(f'FORCE_SCRATCH_WRITES: {FORCE_SCRATCH_WRITES}')
        print(f'turbo_data_root: {turbo_data_root}')
        print(f'scratch_data_root: {scratch_data_root}')
        print(f'use_scratch_writes: {use_scratch_writes}')

        all_session_contexts: List[IdentifyingContext] = UserAnnotationsManager.get_hardcoded_good_sessions()
        excluded_session_keys: List[str] = []
        excluded_session_contexts = [IdentifyingContext.try_init_from_session_key(session_str=v) for v in excluded_session_keys]
        print(f'excluded_session_contexts: {excluded_session_contexts}')
        included_session_contexts: List[IdentifyingContext] = [v for v in all_session_contexts if v not in excluded_session_contexts]
        print(f'included_session_contexts: {included_session_contexts}')

        all_known_session_contexts: List[IdentifyingContext] = UserAnnotationsManager.get_all_known_sessions()
        # Prefer unresolved Scratch write root so Output/ stays under /scratch/... even when Data resolves onto /gpfs/accounts/...:
        if data_root is not None:
            global_data_root_parent_path = Path(data_root)
            if not global_data_root_parent_path.exists():
                raise FileNotFoundError(f'--data-root does not exist: {global_data_root_parent_path}')
        elif use_scratch_writes:
            global_data_root_parent_path = GreatlakesTurboToScratchHelpers.SCRATCH_DATA_ROOT
        else:
            known_global_data_root_parent_paths = [Path(v) for v in KNOWN_GLOBAL_DATA_ROOT_PARENT_PATHS]
            global_data_root_parent_path = find_first_extant_path(known_global_data_root_parent_paths)
        assert global_data_root_parent_path.exists(), f"global_data_root_parent_path: {global_data_root_parent_path} does not exist! Is the right computer's config commented out above?"
        print(f'global_data_root_parent_path: {global_data_root_parent_path}')

        # Scripts / collected_outputs: Scratch Output/{gen_scripts,collected_outputs} when FORCE_SCRATCH_WRITES (unless CLI overrides):
        # cleanup_only may target explicit Turbo Output folders; copy/export runs still keep the Turbo write-guard.
        if (scripts_output_path is None) and (collected_outputs_path is None) and use_scratch_writes:
            scratch_output_root: Path = GreatlakesTurboToScratchHelpers.SCRATCH_DATA_ROOT if cleanup_only else global_data_root_parent_path
            scripts_output_path, collected_outputs_path, _scratch_write_root = GreatlakesTurboToScratchHelpers.build_scratch_output_paths(global_data_root=scratch_output_root)
            if not cleanup_only:
                GreatlakesTurboToScratchHelpers.assert_output_paths_not_on_turbo(scripts_output_path, collected_outputs_path)
        else:
            if scripts_output_path is not None:
                scripts_output_path = Path(scripts_output_path)
                if not scripts_output_path.exists():
                    raise FileNotFoundError(f'scripts_output_path does not exist: {scripts_output_path}')
            else:
                known_scripts_output_paths = [Path(v) for v in KNOWN_SCRIPTS_OUTPUT_PATHS]
                scripts_output_path = find_first_extant_path(known_scripts_output_paths)
                assert scripts_output_path.exists(), f"scripts_output_path: {scripts_output_path} does not exist! Is the right computer's config commented out above?"

            if collected_outputs_path is not None:
                collected_outputs_path = Path(collected_outputs_path)
                if not collected_outputs_path.exists():
                    raise FileNotFoundError(f'collected_outputs_path does not exist: {collected_outputs_path}')
            else:
                known_collected_output_paths = [Path(v) for v in KNOWN_COLLECTED_OUTPUT_PATHS]
                known_collected_output_paths.append(scripts_output_path.joinpath('../collected_outputs'))
                collected_outputs_path = find_first_extant_path(known_collected_output_paths)
                Assert.path_exists(collected_outputs_path)
            if FORCE_SCRATCH_WRITES and (not cleanup_only):
                GreatlakesTurboToScratchHelpers.assert_output_paths_not_on_turbo(scripts_output_path, collected_outputs_path)
        ## END if (scripts_output_path is None) and (collected_outputs_path is None) and use_scratch_writes...

        print(f'scripts_output_path: {scripts_output_path}')
        if not cleanup_only:
            collected_outputs_path.mkdir(exist_ok=True)
        print(f'collected_outputs_path: {collected_outputs_path}')

        collected_figures_path = collected_outputs_path.parent.joinpath('collected_figures')
        if not cleanup_only:
            collected_figures_path.mkdir(exist_ok=True)
            Assert.path_exists(collected_figures_path)
        elif not collected_figures_path.exists():
            print(f'collected_figures_path missing (cleanup_only; not creating): {collected_figures_path}')
        print(f'collected_figures_path: {collected_figures_path}')

        all_known_session_concrete_folders = ConcreteSessionFolder.build_concrete_session_folders(global_data_root_parent_path, all_known_session_contexts)
        good_session_concrete_folders = ConcreteSessionFolder.build_concrete_session_folders(global_data_root_parent_path, included_session_contexts)
        session_basedirs_dict: Dict[IdentifyingContext, Path] = {a_session_folder.context: a_session_folder.path for a_session_folder in good_session_concrete_folders}

        return cls(
            batch_day_date=batch_day_date,
            host_tag=host_tag,
            batch_date_to_use=batch_date_to_use,
            result_date_to_use=result_date_to_use,
            cutoff_date=cutoff_date,
            collected_outputs_path=collected_outputs_path,
            collected_figures_path=collected_figures_path,
            scripts_output_path=scripts_output_path,
            global_data_root_parent_path=global_data_root_parent_path,
            included_session_contexts=included_session_contexts,
            all_known_session_contexts=all_known_session_contexts,
            good_session_concrete_folders=good_session_concrete_folders,
            all_known_session_concrete_folders=all_known_session_concrete_folders,
            session_basedirs_dict=session_basedirs_dict,
            is_dryrun=is_dryrun,
            debug_print=debug_print,
        )


    # ==================================================================================================================== #
    # Bootstrap / config                                                                                                   #
    # ==================================================================================================================== #


    def configure_run_main(self, decoding_time_bin_size: Optional[float] = None) -> "PostBatchCopyContext":
        """Active qclu / frate / tbin job suffix (notebook cell 3, tag ``run-main``)."""
        active_phase_dict = {}
        # ==================================================================================================================== #
        # Custom Suffix and overrides                                                                                          #
        # ==================================================================================================================== #
        # #'_withNormalComputedReplays-frateThresh_5.0-qclu_[1, 2]' ___________________________________________________________ #
        # active_phase_dict['override_custom_pickle_suffix'] = '_withNormalComputedReplays-qclu_[1, 2]-frateThresh_5.0'
        # included_qclu_values = [1,2]
        # minimum_inclusion_fr_Hz = 5.0
        # job_suffix = f"_withNormalComputedReplays-qclu_12-frateThresh_5.0" ## ends up being something like # job_suffix = f"_withNormalComputedReplays-qclu_12-frateThresh_5.0_tbin_25ms"

        # # # "_withNormalComputedReplays-frateThresh_5.0-qclu_[1, 2, 4, 6, 7, 9]" _______________________________________________ #
        # active_phase_dict['override_custom_pickle_suffix'] = "_withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0" ##
        # included_qclu_values = [1, 2, 4, 6, 7, 9]
        # minimum_inclusion_fr_Hz = 5.0
        # job_suffix = f"_withNormalComputedReplays-qclu_124679-frateThresh_5.0"

        # # "_withNormalComputedReplays-frateThresh_5.0-qclu_[1, 2]" _______________________________________________ #
        # active_phase_dict['override_custom_pickle_suffix'] = "_withNormalComputedReplays-qclu_[1, 2]-frateThresh_5.0"
        # included_qclu_values = [1, 2]
        # minimum_inclusion_fr_Hz = 5.0
        # job_suffix = f"_withNormalComputedReplays-qclu_12-frateThresh_5.0"

        # # # # "_withNormalComputedReplays-frateThresh_5.0-qclu_[1, 2, 4, 6, 7, 8, 9]" _______________________________________________ #
        # # active_phase_dict['override_custom_pickle_suffix'] = "_withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 8, 9]-frateThresh_5.0"
        # included_qclu_values = [1, 2, 4, 6, 7, 8, 9]
        # minimum_inclusion_fr_Hz = 5.0
        # job_suffix = f"_withNormalComputedReplays-qclu_1246789-frateThresh_5.0"

        # # "_withNormalComputedReplays-frateThresh_2.0-qclu_[1, 2, 4, 6, 7, 8, 9]" _______________________________________________ #
        active_phase_dict['override_custom_pickle_suffix'] = "_withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 8, 9]-frateThresh_2.0"
        included_qclu_values = [1, 2, 4, 6, 7, 8, 9]
        minimum_inclusion_fr_Hz = 2.0
        job_suffix = f"_withNormalComputedReplays-qclu_1246789-frateThresh_2.0"

        # # # # "_withNormalComputedReplays-frateThresh_2.0-qclu_[1, 2, 4, 6, 7, 8, 9]" _______________________________________________ #
        # # active_phase_dict['override_custom_pickle_suffix'] = "_withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 8, 9]-frateThresh_0.2"
        # included_qclu_values = [1, 2, 4, 6, 7, 8, 9]
        # minimum_inclusion_fr_Hz = 0.2
        # job_suffix = f"_withNormalComputedReplays-qclu_1246789-frateThresh_0.2"

        # ==================================================================================================================== #
        # Common:                                                                                                              #
        # ==================================================================================================================== #

        _resolved_tbin: float = float(decoding_time_bin_size) if (decoding_time_bin_size is not None) else 0.025
        # laps_decoding_time_bin_size = None
        laps_decoding_time_bin_size = _resolved_tbin
        # laps_decoding_time_bin_size = 0.050
        # laps_decoding_time_bin_size = 0.075
        # laps_decoding_time_bin_size = 0.5

        ripple_decoding_time_bin_size = _resolved_tbin
        # ripple_decoding_time_bin_size = 0.050
        # ripple_decoding_time_bin_size = 0.058
        # ripple_decoding_time_bin_size = 0.075

        _tbin_ms: int = int(round(float(laps_decoding_time_bin_size) * 1000.0))
        # job_suffix = f"{active_phase_dict['override_custom_pickle_suffix']}_tbin_25ms"
        # job_suffix = f"{job_suffix}_tbin_20ms"
        job_suffix = f"{job_suffix}_tbin_{_tbin_ms}ms"
        # job_suffix = f"{job_suffix}_tbin_50ms"
        # job_suffix = f"{job_suffix}_tbin_60ms"
        # job_suffix = f"{job_suffix}_tbin_75ms"

        # END ________________________________________________________________________________________________________________ #
        print(f'job_suffix: {job_suffix}')

        self.override_custom_pickle_suffix = active_phase_dict['override_custom_pickle_suffix']
        self.included_qclu_values = included_qclu_values
        self.minimum_inclusion_fr_Hz = minimum_inclusion_fr_Hz
        self.job_suffix = job_suffix
        self.laps_decoding_time_bin_size = laps_decoding_time_bin_size
        self.ripple_decoding_time_bin_size = ripple_decoding_time_bin_size
        return self


    # ==================================================================================================================== #
    # Shared helpers                                                                                                       #
    # ==================================================================================================================== #


    @staticmethod
    def _normalize_job_suffix_str(s: str) -> str:
        return s.replace(' ', '').replace(',', '').replace('[', '').replace(']', '')


    @classmethod
    def _print_copy_dict_summary(cls, copy_dict, label: str, show_roots_once: bool = False) -> None:
        n_items: int = len(copy_dict) if copy_dict is not None else 0
        print(f'{label}: {n_items} file(s)')
        if copy_dict is None:
            return
        format_copydict_paths(copy_dict, show_roots_once=show_roots_once, print_output=True)


    @staticmethod
    def _filter_copydict_by_source_mtime_cutoff(file_copydict: Dict[Path, Path], min_source_mtime_cutoff: Optional[datetime]) -> Dict[Path, Path]:
        """Keep only entries whose source file mtime is on or after ``min_source_mtime_cutoff``."""
        if min_source_mtime_cutoff is None:
            return dict(file_copydict)
        filtered_copydict: Dict[Path, Path] = {}
        for src_file, dest_file in file_copydict.items():
            src_path = Path(src_file).resolve()
            if not src_path.is_file():
                continue
            src_mtime: datetime = datetime.fromtimestamp(src_path.stat().st_mtime)
            if src_mtime >= min_source_mtime_cutoff:
                filtered_copydict[src_path] = Path(dest_file).resolve()
        ## END for src_file, dest_file in file_copydict.items()...

        return filtered_copydict


    def _decoding_time_bin_filename_suffix(self) -> str:
        return build_decoding_time_bin_size_filename_suffix(laps_decoding_time_bin_size=self.laps_decoding_time_bin_size, ripple_decoding_time_bin_size=self.ripple_decoding_time_bin_size)


    def _resolve_parameterized_pipeline_h5_for_session_folder(self, a_session_folder: ConcreteSessionFolder) -> Optional[Path]:
        """Resolve the active parameterized ``pipeline_with...h5`` under a session ``output/`` folder."""
        tbin_suffix: str = self._decoding_time_bin_filename_suffix()
        candidate_names: List[str] = [
            f'pipeline{self.override_custom_pickle_suffix}{tbin_suffix}.h5',
            f'pipeline{self.override_custom_pickle_suffix}.h5',
        ]
        for a_name in candidate_names:
            found = get_file_path_if_file_exists(a_session_folder.output_folder.joinpath(a_name).resolve())
            if found is not None and found.is_file() and found.stat().st_size > 10_000:
                return found.resolve()
        ## END for a_name in candidate_names...

        filename_normalized_job_suffix: str = self._normalize_job_suffix_str(self.override_custom_pickle_suffix)
        glob_matches: List[Path] = sorted(a_session_folder.output_folder.glob('pipeline_with*.h5'), key=lambda p: p.stat().st_mtime if p.is_file() else 0.0, reverse=True)
        for a_path in glob_matches:
            if not a_path.is_file() or a_path.stat().st_size <= 10_000:
                continue
            if filename_normalized_job_suffix in self._normalize_job_suffix_str(a_path.stem):
                return a_path.resolve()
        ## END for a_path in glob_matches...

        return None


    # ==================================================================================================================== #
    # H5 discovery / pairing / tables                                                                                      #
    # ==================================================================================================================== #


    def pair_collected_h5_paths_to_sessions(self, h5_paths: List[Path], included_session_contexts: Optional[List[IdentifyingContext]] = None, batch_date_to_use: Optional[str] = None) -> Tuple[List[IdentifyingContext], List[Path]]:
        """Pair each session to its parameterized pipeline H5 (collected_outputs rename, ``(pipeline_results).h5``, or session ``output/`` path)."""
        def _subfn_h5_path_matches_session(h5_path: Path, a_ctxt: IdentifyingContext, batch_date_to_use: str) -> bool:
            """Match collected ``{session}_pipeline...``, root ``{batch}_{session}_...``, ``{batch}-{session_descr}__...-(pipeline_results).h5``, or session ``output/`` layout."""
            filename: str = h5_path.name
            session_name: str = a_ctxt.session_name
            session_descr: str = a_ctxt.get_description(separator='_')
            if filename.startswith(f'{session_name}_') or filename.startswith(f'{session_descr}_'):
                return True
            if batch_date_to_use and (filename.startswith(f'{batch_date_to_use}_{session_name}_') or filename.startswith(f'{batch_date_to_use}-{session_descr}_')):
                return True
            if (f'-{session_descr}__' in filename) or (f'_{session_name}__' in filename):
                return True
            path_posix: str = h5_path.resolve().as_posix()
            if f'/{session_name}/' in path_posix:
                return True
            return False

        if included_session_contexts is None:
            included_session_contexts = self.included_session_contexts
        if batch_date_to_use is None:
            batch_date_to_use = self.batch_date_to_use
        context_to_folder: Dict[IdentifyingContext, ConcreteSessionFolder] = {a_folder.context: a_folder for a_folder in self.good_session_concrete_folders}
        paired_contexts: List[IdentifyingContext] = []
        paired_paths: List[Path] = []
        unmatched_paths: List[Path] = list(h5_paths)
        for a_ctxt in included_session_contexts:
            session_name: str = a_ctxt.session_name
            match: Optional[Path] = None
            for a_path in unmatched_paths:
                if _subfn_h5_path_matches_session(a_path, a_ctxt=a_ctxt, batch_date_to_use=batch_date_to_use):
                    match = a_path.resolve()
                    break
            ## END for a_path in unmatched_paths...

            if match is None:
                a_session_folder = context_to_folder.get(a_ctxt)
                if a_session_folder is not None:
                    match = self._resolve_parameterized_pipeline_h5_for_session_folder(a_session_folder)
            if match is not None:
                paired_contexts.append(a_ctxt)
                paired_paths.append(match)
                if match in unmatched_paths:
                    unmatched_paths.remove(match)
            else:
                print(f'WARN: no H5 file matched session_name={session_name}')
        ## END for a_ctxt in included_session_contexts...

        if len(unmatched_paths) > 0:
            print(f'WARN: {len(unmatched_paths)} unmatched H5 path(s): {[p.as_posix() for p in unmatched_paths[:5]]}{" ..." if len(unmatched_paths) > 5 else ""}')
        return paired_contexts, paired_paths


    def collect_and_filter_collected_h5_paths(self) -> List[Path]:
        """Glob collected_outputs (dated batch folder first, then prefixed root), else session ``output/`` (cells 33–34, 36)."""
        def _subfn_resolve_parameterized_pipeline_h5_paths_from_session_folders() -> List[Path]:
            resolved_paths: List[Path] = []
            for a_session_folder in self.good_session_concrete_folders:
                a_path = self._resolve_parameterized_pipeline_h5_for_session_folder(a_session_folder)
                if a_path is not None:
                    resolved_paths.append(a_path)
                else:
                    print(f'WARN: no parameterized pipeline H5 under {a_session_folder.output_folder} for {a_session_folder.context}')
            ## END for a_session_folder in self.good_session_concrete_folders...

            return resolved_paths

        matching_files: List[Path] = []
        dated_collected_dir: Path = self.collected_outputs_path.joinpath(self.batch_date_to_use)
        dated_glob_patterns = ['*_pipeline_with*.h5', '*_pipeline_results*.h5', '*(pipeline_results)*.h5']
        if dated_collected_dir.is_dir():
            for a_glob in dated_glob_patterns:
                dated_matches = [a_path.resolve() for a_path in dated_collected_dir.glob(a_glob) if a_path.is_file()]
                if len(dated_matches) > 0:
                    print(f'glob {dated_collected_dir.as_posix()}/{a_glob!r} matched {len(dated_matches)} file(s)')
                    matching_files.extend(dated_matches)
            ## END for a_glob in dated_glob_patterns...

        if len(matching_files) == 0:
            root_glob_patterns = [
                f'{self.batch_date_to_use}-*-(pipeline_results)*.h5',
                f'{self.result_date_to_use}_{self.host_tag}-*-(pipeline_results)*.h5',
                f'{self.batch_date_to_use}_*_pipeline_with*.h5',
                f'{self.result_date_to_use}_{self.host_tag}_*_pipeline_with*.h5',
            ]
            for a_glob in root_glob_patterns:
                root_matches = [a_path.resolve() for a_path in self.collected_outputs_path.glob(a_glob) if a_path.is_file()]
                if len(root_matches) > 0:
                    print(f'glob {self.collected_outputs_path.as_posix()}/{a_glob!r} matched {len(root_matches)} file(s)')
                    matching_files.extend(root_matches)
            ## END for a_glob in root_glob_patterns...

        matching_files = list(dict.fromkeys(matching_files))
        if len(matching_files) == 0:
            print('WARN: no collected_outputs pipeline_with*.h5 files found; resolving from session output folders')
            matching_files = _subfn_resolve_parameterized_pipeline_h5_paths_from_session_folders()
            if len(matching_files) == 0:
                return []

        output_h5_files_df: pd.DataFrame = check_output_h5_files(matching_files)
        if (output_h5_files_df is None) or output_h5_files_df.empty:
            print('WARN: check_output_h5_files returned no rows')
            return [Path(p) for p in matching_files]

        output_h5_files_df['filename'] = output_h5_files_df['path'].map(lambda x: Path(x).name)
        output_h5_files_df = output_h5_files_df.sort_values(['creation_time', 'modification_time', 'file_size'], ascending=[False, False, False], inplace=False)
        if 'creation_time' in output_h5_files_df.columns:
            active_output_h5_files_df = output_h5_files_df[output_h5_files_df['creation_time'] >= self.cutoff_date]
        else:
            active_output_h5_files_df = output_h5_files_df
        active_included_h5_paths = active_output_h5_files_df['path'].map(lambda v: Path(v).resolve()).to_list()
        print(f'after cutoff_date={self.cutoff_date}: {len(active_included_h5_paths)} H5 path(s)')

        filename_normalized_job_suffix: str = self._normalize_job_suffix_str(self.override_custom_pickle_suffix)
        initial_included_h5_paths: int = len(active_included_h5_paths)
        active_included_h5_paths = [a_path for a_path in active_included_h5_paths if (filename_normalized_job_suffix in self._normalize_job_suffix_str(a_path.stem))]
        print(f'including: {len(active_included_h5_paths)}/{initial_included_h5_paths} h5 paths for override_custom_pickle_suffix: {self.override_custom_pickle_suffix}')
        return active_included_h5_paths


    def build_and_save_combined_tables(self, paired_contexts: List[IdentifyingContext], paired_h5_paths: List[Path]) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[dict]]:
        """``AcrossSessionTables.build_and_save_all_combined_tables`` plus CSV dtype re-read and remapping (cells 42, 45–46)."""
        from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import _add_cell_remapping_category
        assert (len(paired_contexts) == len(paired_h5_paths)), f'len(paired_contexts): {len(paired_contexts)} != len(paired_h5_paths): {len(paired_h5_paths)}'
        if len(paired_contexts) == 0:
            print('WARN: no paired session/H5 inputs; skipping combined tables')
            return None, None, None, None

        target_dir: Path = self.collected_outputs_path
        assert target_dir.exists(), f'target_dir: "{target_dir}" does not exist!'
        if self.is_dryrun:
            print(f'DRY-RUN: would build_and_save_all_combined_tables for {len(paired_contexts)} session(s) under {target_dir} / {self.batch_date_to_use}')
            for a_ctxt, a_path in zip(paired_contexts, paired_h5_paths):
                print(f'  {a_ctxt}  ->  {a_path}')
            ## END for a_ctxt, a_path in zip(paired_contexts, paired_h5_paths)...
            return None, None, None, None

        (neuron_identities_table, long_short_fr_indicies_analysis_table, neuron_replay_stats_table), output_path_dicts = AcrossSessionTables.build_and_save_all_combined_tables(paired_contexts, paired_h5_paths, override_output_parent_path=target_dir, output_path_suffix=f'{self.batch_date_to_use}')
        curr_collected_outputs_folder = Path(output_path_dicts['neuron_replay_stats_table']['.csv']).resolve().parent
        print(f'combined tables folder: {curr_collected_outputs_folder}')

        _curr_read_path = output_path_dicts['neuron_replay_stats_table']['.csv']
        neuron_replay_stats_table = pd.read_csv(_curr_read_path, na_values=['', 'nan', 'np.nan', '<NA>'], dtype=NEURON_REPLAY_STATS_CSV_DTYPES, index_col='neuron_uid')
        neuron_replay_stats_df = deepcopy(neuron_replay_stats_table)
        neuron_replay_stats_df, (_non_disappearing_endcap_cells_df, _disappearing_endcap_cells_df, _minorly_changed_endcap_cells_df, significant_distant_remapping_endcap_cells_df) = _add_cell_remapping_category(neuron_replay_stats_df=neuron_replay_stats_df, loaded_track_limits=DEFAULT_LOADED_TRACK_LIMITS)
        print(f'significant_distant_remapping_endcap_cells_df: {len(significant_distant_remapping_endcap_cells_df)} row(s)')
        return neuron_identities_table, long_short_fr_indicies_analysis_table, neuron_replay_stats_df, output_path_dicts


    # ==================================================================================================================== #
    # Run groups                                                                                                           #
    # ==================================================================================================================== #


    def run_main(self, copy_figures: bool = False, post_compute: bool = False, plotting: bool = False, figures_export_date: Optional[str] = None) -> Dict[str, object]:
        """Copy session H5 into collected_outputs, write copydict, and build combined tables.

        Covers notebook cells 7–8, 17, 23, 33–34, 36, 39, 42, 45–46, plus optional figures (15) and post-compute (55–56).
        """
        def _subfn_across_session_h5_output_basename_fn_dated(session_context: Optional[IdentifyingContext], session_descr: Optional[str], basename: str, *args, separator_char: str = "_") -> str:
            """Builds output HDF5 file name for the dated collected_outputs subfolder (no BATCH_DATE_TO_USE prefix)."""
            if session_context is not None:
                session_descr = session_context.session_name  # '2006-6-07_16-40-19'
            _filename_list = [session_descr, basename]  # active_outputs_path is ./BATCH_DATE_TO_USE/ ... no BATCH_DATE_TO_USE prefix needed
            if len(args) > 0:
                _filename_list.extend([str(a_part) for a_part in args if a_part is not None])
            return separator_char.join(_filename_list)

        def _subfn_across_session_h5_output_basename_fn_prefixed(session_context: Optional[IdentifyingContext], session_descr: Optional[str], basename: str, *args, separator_char: str = "_") -> str:
            """Builds output HDF5 file name with BATCH_DATE_TO_USE prefix (collected_outputs root)."""
            if session_context is not None:
                session_descr = session_context.session_name  # '2006-6-07_16-40-19'
            _filename_list = [self.batch_date_to_use, session_descr, basename]
            if len(args) > 0:
                _filename_list.extend([str(a_part) for a_part in args if a_part is not None])
            return separator_char.join(_filename_list)

        def _subfn_copy_session_h5_to_dated_collected() -> Tuple[dict, dict]:
            """Copy session ``*.h5`` into ``collected_outputs/{BATCH_DATE_TO_USE}/`` (cells 7–8)."""
            print(f'BATCH_DATE_TO_USE: "{self.batch_date_to_use}"')
            active_outputs_path = self.collected_outputs_path.joinpath(f'{self.batch_date_to_use}')
            active_outputs_path.mkdir(exist_ok=True)
            print(f'active_outputs_path: "{active_outputs_path.as_posix()}"')
            copy_dict, moved_files_dict_files = AcrossSessionHelpers._copy_exported_files_from_session_folder_to_collected_outputs(
                global_data_root_parent_path=self.global_data_root_parent_path,
                BATCH_DATE_TO_USE=self.batch_date_to_use,
                cuttoff_date=self.cutoff_date,
                target_dir=active_outputs_path,
                custom_file_globs_dict={'h5': '*.h5'},
                is_dry_run=self.is_dryrun,
                rename_backup_basename_fn=_subfn_across_session_h5_output_basename_fn_dated,
                debug_print=self.debug_print,
            )
            self._print_copy_dict_summary(copy_dict, 'dated collected_outputs H5 copy_dict')
            return copy_dict, moved_files_dict_files

        def _subfn_copy_parameterized_h5_and_write_manifest() -> Tuple[dict, Optional[dict], Path]:
            """Build parameterized ``pipeline_withNormalComputedReplays-...h5`` copydict and write CSV (cells 17, 23)."""
            included_h5_paths: List[Path] = []
            for v in self.good_session_concrete_folders:
                matching_files = list(v.output_folder.glob('pipeline_*.h5'))
                included_h5_paths.extend([p.resolve() for p in matching_files])
            ## END for v in self.good_session_concrete_folders...
            print(f'found {len(included_h5_paths)} session pipeline_*.h5 file(s)')
            if len(included_h5_paths) > 0:
                check_output_h5_files(included_h5_paths)

            tbin_suffix: str = self._decoding_time_bin_filename_suffix()
            print(f'parameterized pipeline H5 lookup: pipeline{self.override_custom_pickle_suffix}{tbin_suffix}.h5 (fallback: pipeline{self.override_custom_pickle_suffix}.h5)')
            custom_file_types_dict = {
                'custom_h5': (lambda a_session_folder, _self=self: _self._resolve_parameterized_pipeline_h5_for_session_folder(a_session_folder)),
            }
            copy_h5_dict = ConcreteSessionFolder.build_backup_copydict(
                self.good_session_concrete_folders,
                target_dir=self.collected_outputs_path,
                backup_mode=BackupMethods.CommonTargetDirectory,
                rename_backup_basename_fn=_subfn_across_session_h5_output_basename_fn_prefixed,
                only_include_file_types=['h5'],
                custom_file_types_dict=custom_file_types_dict,
            )
            self._print_copy_dict_summary(copy_h5_dict, 'parameterized pipeline H5 copy_h5_dict')

            h5_filelist_output_filename: str = f'{self.batch_date_to_use}_all_sessions_h5_filelist.txt'
            h5_filelist_output_file_path = Path(self.collected_outputs_path).joinpath(h5_filelist_output_filename).resolve()
            print(f'h5_filelist_output_file_path: {h5_filelist_output_file_path}')
            if not self.is_dryrun:
                save_filelist_to_text_file(included_h5_paths, filelist_path=h5_filelist_output_file_path, debug_print=True)
            else:
                print(f'DRY-RUN: would write h5 filelist to {h5_filelist_output_file_path}')

            moved_files_dict_h5_files = None
            moved_files_copydict_file_path = self.collected_outputs_path.joinpath(f'session_h5_files_copydict_{self.batch_date_to_use}.csv').resolve()
            print(f'moved_files_copydict_file_path: "{moved_files_copydict_file_path}"')
            if not self.is_dryrun:
                moved_files_dict_h5_files = copy_movedict(copy_h5_dict)
                _out_string, filedict_out_path = save_copydict_to_text_file(moved_files_dict_h5_files, moved_files_copydict_file_path, debug_print=True)
                print(f'filedict_out_path: "{filedict_out_path.as_posix()}"')
            else:
                print(f'DRY-RUN: would copy_movedict({len(copy_h5_dict)} items) and write {moved_files_copydict_file_path}')
            return copy_h5_dict, moved_files_dict_h5_files, moved_files_copydict_file_path

        def _subfn_copy_batch_figures() -> Optional[List[Path]]:
            """Copy gen_scripts batch figures into collected_figures (cell 15)."""
            export_date: str = figures_export_date if figures_export_date is not None else self.batch_day_date
            generate_figures_script_paths: List[Path] = []
            for a_ctxt in self.included_session_contexts:
                descr: str = a_ctxt.get_description(separator='_')
                candidate = self.scripts_output_path.joinpath(f'run_{descr}', f'figures_{descr}.py')
                if candidate.exists():
                    generate_figures_script_paths.append(candidate)
                else:
                    print(f'WARN: missing figures script: {candidate}')
            ## END for a_ctxt in self.included_session_contexts...
            if len(generate_figures_script_paths) == 0:
                generate_figures_script_paths = sorted(self.scripts_output_path.glob('run_*/figures_*.py'))
                print(f'fallback glob found {len(generate_figures_script_paths)} figures_*.py script(s)')
            if len(generate_figures_script_paths) == 0:
                print('WARN: no generate_figures_script_paths; skipping figure copy')
                return None
            _copied_outputs = copy_batch_output_figures_to_common_figures_dir(
                generate_figures_script_paths=generate_figures_script_paths,
                common_destination=self.collected_figures_path,
                previous_gen_scripts_path=self.scripts_output_path,
                curr_gen_scripts_path=None,
                batch_export_folder_date=export_date,
                is_dryrun=self.is_dryrun,
            )
            print(f'copied figures: {len(_copied_outputs) if _copied_outputs is not None else 0}')
            return _copied_outputs

        def _subfn_run_post_compute_and_plotting(long_short_fr_indicies_analysis_table: Optional[pd.DataFrame]) -> Optional[dict]:
            """Optional post-compute (cells 55–56) and Agg plotting (cell 51)."""
            graphics_output_dict = None
            if post_compute:
                if self.is_dryrun:
                    print(f'DRY-RUN: would post_compute_all_sessions_processing(output_path_suffix={self.batch_date_to_use})')
                else:
                    graphics_output_dict = AcrossSessionsResults.post_compute_all_sessions_processing(global_data_root_parent_path=self.collected_outputs_path, output_path_suffix=self.batch_date_to_use, plotting_enabled=plotting)
            if plotting and (long_short_fr_indicies_analysis_table is not None) and (not self.is_dryrun):
                num_sessions: int = int(long_short_fr_indicies_analysis_table.index.nunique()) if hasattr(long_short_fr_indicies_analysis_table.index, 'nunique') else len(self.included_session_contexts)
                graphics_output_dict = AcrossSessionsVisualizations.across_sessions_firing_rate_index_figure(long_short_fr_indicies_analysis_results=long_short_fr_indicies_analysis_table, num_sessions=num_sessions, save_figure=True)
            return graphics_output_dict

        print(f'BATCH_DATE_TO_USE: "{self.batch_date_to_use}"')
        print(f'collected_outputs_path: "{self.collected_outputs_path.as_posix()}"')
        dated_copy_dict, dated_moved = _subfn_copy_session_h5_to_dated_collected()
        copy_h5_dict, moved_files_dict_h5_files, copydict_path = _subfn_copy_parameterized_h5_and_write_manifest()
        active_included_h5_paths = self.collect_and_filter_collected_h5_paths()
        paired_contexts, paired_h5_paths = self.pair_collected_h5_paths_to_sessions(active_included_h5_paths)
        print(f'paired {len(paired_contexts)} session(s) to {len(paired_h5_paths)} H5 file(s)')
        neuron_identities_table, long_short_fr_indicies_analysis_table, neuron_replay_stats_df, output_path_dicts = self.build_and_save_combined_tables(paired_contexts, paired_h5_paths)
        copied_figures = _subfn_copy_batch_figures() if copy_figures else None
        graphics_output_dict = _subfn_run_post_compute_and_plotting(long_short_fr_indicies_analysis_table)
        return {
            'dated_copy_dict': dated_copy_dict,
            'dated_moved': dated_moved,
            'copy_h5_dict': copy_h5_dict,
            'moved_files_dict_h5_files': moved_files_dict_h5_files,
            'copydict_path': copydict_path,
            'paired_contexts': paired_contexts,
            'paired_h5_paths': paired_h5_paths,
            'neuron_identities_table': neuron_identities_table,
            'long_short_fr_indicies_analysis_table': long_short_fr_indicies_analysis_table,
            'neuron_replay_stats_df': neuron_replay_stats_df,
            'output_path_dicts': output_path_dicts,
            'copied_figures': copied_figures,
            'graphics_output_dict': graphics_output_dict,
        }


    def run_copy_sess_files(self, file_glob_patterns: Optional[List[str]] = None, session_rel_search_dir: str = '', modified_after: Optional[datetime] = None) -> Tuple[dict, Optional[dict]]:
        """Copy matching session-folder files into ``collected_outputs/{batch_date_to_use}/``.

        Wraps ``AcrossSessionHelpers._copy_exported_files_from_session_folder_to_collected_outputs``.
        Defaults to ``loadedSessPickle*.pkl`` under the session root (``session_rel_search_dir=''``).
        Use ``session_rel_search_dir='output/'`` to search each session's ``output/`` folder instead.
        ``modified_after`` keeps only sources whose filesystem mtime is on/after that datetime
        (also used as the helper ``cuttoff_date`` when set; otherwise ``self.cutoff_date``).
        """
        def _subfn_across_session_output_basename_fn_dated(session_context: Optional[IdentifyingContext], session_descr: Optional[str], basename: str, *args, separator_char: str = "_") -> str:
            """Builds dest basename for the dated collected_outputs subfolder (no BATCH_DATE_TO_USE prefix)."""
            if session_context is not None:
                session_descr = session_context.session_name
            _filename_list = [session_descr, basename]
            if len(args) > 0:
                _filename_list.extend([str(a_part) for a_part in args if a_part is not None])
            return separator_char.join(_filename_list)

        active_glob_patterns: List[str] = list(file_glob_patterns) if file_glob_patterns else ['loadedSessPickle*.pkl']
        custom_file_globs_dict: Dict[str, str] = {f'glob_{i}': a_glob for i, a_glob in enumerate(active_glob_patterns)}
        active_outputs_path: Path = self.collected_outputs_path.joinpath(self.batch_date_to_use)
        active_outputs_path.mkdir(exist_ok=True)
        effective_cutoff_date: datetime = modified_after if (modified_after is not None) else self.cutoff_date
        print(f'BATCH_DATE_TO_USE: "{self.batch_date_to_use}"')
        print(f'active_outputs_path: "{active_outputs_path.as_posix()}"')
        print(f'session_rel_search_dir: {session_rel_search_dir!r}')
        print(f'session file_glob_patterns: {active_glob_patterns}')
        print(f'modified_after: {modified_after}')
        print(f'effective_cutoff_date: {effective_cutoff_date}')
        print(f'is_dryrun: {self.is_dryrun}')
        # Always plan first (dry), then optionally mtime-filter, then copy — so --modified-after never copies stale sources.
        copy_dict, _unused_moved = AcrossSessionHelpers._copy_exported_files_from_session_folder_to_collected_outputs(
            global_data_root_parent_path=self.global_data_root_parent_path,
            BATCH_DATE_TO_USE=self.batch_date_to_use,
            cuttoff_date=effective_cutoff_date,
            target_dir=active_outputs_path,
            custom_file_globs_dict=custom_file_globs_dict,
            session_rel_search_dir=session_rel_search_dir,
            is_dry_run=True,
            rename_backup_basename_fn=_subfn_across_session_output_basename_fn_dated,
            debug_print=self.debug_print,
        )
        n_before_mtime_filter: int = len(copy_dict) if copy_dict is not None else 0
        if modified_after is not None:
            copy_dict = self._filter_copydict_by_source_mtime_cutoff(copy_dict, modified_after)
            print(f'session files copy_dict: {len(copy_dict)}/{n_before_mtime_filter} file(s) after modified_after mtime filter')
        self._print_copy_dict_summary(copy_dict, 'session files copy_dict')
        moved_files_dict_files = None
        if self.is_dryrun:
            print(f'DRY-RUN: would copy_movedict({len(copy_dict)} items) session files -> collected_outputs')
        elif len(copy_dict) > 0:
            moved_files_dict_files = copy_movedict(copy_dict)
            print(f'copied: {len(moved_files_dict_files)} file(s)')
        return copy_dict, moved_files_dict_files


    def run_copy_sess_inst_fr_data_to_across_session_pkl(self, instantaneous_time_bin_size_seconds_list: Optional[List[float]] = None, full_custom_suffix: Optional[str] = None) -> Optional[Dict[str, object]]:
        """Merge session inst-FR exports into across-session pickles under ``collected_outputs/{batch_date_to_use}/`` (notebook cell 27).

        Staging: ``{batch_folder}/recomputed_inst_fr_comps/`` (no nested ``{result_date}/``).
        Merged pkls: ``{batch_folder}/across_session_result_long_short_recomputed_inst_firing_rate_{result_date}_{tbin}.pkl``.
        Also writes combined across-session tables (``neuron_replay_stats_table.csv``, etc.) into the same batch folder
        via ``AcrossSessionTables.build_and_save_all_combined_tables`` when matching pipeline H5 files are present.
        ``full_custom_suffix`` must match session ``output/*.pkl`` names; when None, derived from
        ``self.override_custom_pickle_suffix`` and ``self.laps_decoding_time_bin_size`` (e.g. ``...-tbin_25ms``).
        """
        if instantaneous_time_bin_size_seconds_list is None:
            instantaneous_time_bin_size_seconds_list = [1000.0]  # skip 0.001 (heavy); only epoch-scale 1000.0s bins
        result_date_to_use: str = self.result_date_to_use
        active_outputs_path: Path = self.collected_outputs_path.joinpath(self.batch_date_to_use)
        active_outputs_path.mkdir(exist_ok=True)
        if full_custom_suffix is None:
            tbin_ms: int = int(round(float(self.laps_decoding_time_bin_size) * 1000.0))
            full_custom_suffix = f"{self.override_custom_pickle_suffix}-tbin_{tbin_ms}ms"
        print(f'RESULT_DATE_TO_USE: {result_date_to_use}')
        print(f'active_outputs_path: "{active_outputs_path.as_posix()}"')
        print(f'full_custom_suffix: {full_custom_suffix!r}')
        print(f'instantaneous_time_bin_size_seconds_list: {instantaneous_time_bin_size_seconds_list}')
        print(f'is_dryrun: {self.is_dryrun}')
        print(f'staging path: "{active_outputs_path.joinpath("recomputed_inst_fr_comps").as_posix()}"')
        across_sessions_recomputed_instantaneous_fr_dict, moved_files_dict_files, (filelist_path, filedict_out_path) = copy_session_inst_fr_data_to_across_session_pkl(RESULT_DATE_TO_USE=result_date_to_use, collected_outputs_path=active_outputs_path, instantaneous_time_bin_size_seconds_list=instantaneous_time_bin_size_seconds_list, global_data_root_parent_path=self.global_data_root_parent_path, full_custom_suffix=full_custom_suffix, nested_result_date_staging=False, debug_print=self.debug_print, dry_run=self.is_dryrun)
        print(f'filelist_path: {filelist_path}')
        print(f'filedict_out_path: {filedict_out_path}')
        n_keys: int = len(across_sessions_recomputed_instantaneous_fr_dict) if across_sessions_recomputed_instantaneous_fr_dict is not None else 0
        print(f'across_sessions_recomputed_instantaneous_fr_dict keys: {n_keys}')

        print('[run-copy-sess-inst-fr] building combined across-session tables (neuron_replay_stats_table.csv, ...)')
        active_included_h5_paths = self.collect_and_filter_collected_h5_paths()
        paired_contexts, paired_h5_paths = self.pair_collected_h5_paths_to_sessions(active_included_h5_paths)
        print(f'paired {len(paired_contexts)} session(s) to {len(paired_h5_paths)} H5 file(s) for combined tables')
        neuron_identities_table, long_short_fr_indicies_analysis_table, neuron_replay_stats_df, output_path_dicts = self.build_and_save_combined_tables(paired_contexts, paired_h5_paths)

        return {
            'across_sessions_recomputed_instantaneous_fr_dict': across_sessions_recomputed_instantaneous_fr_dict,
            'moved_files_dict_files': moved_files_dict_files,
            'inst_fr_filelist_path': filelist_path,
            'inst_fr_filedict_out_path': filedict_out_path,
            'paired_contexts': paired_contexts,
            'paired_h5_paths': paired_h5_paths,
            'neuron_identities_table': neuron_identities_table,
            'long_short_fr_indicies_analysis_table': long_short_fr_indicies_analysis_table,
            'neuron_replay_stats_df': neuron_replay_stats_df,
            'output_path_dicts': output_path_dicts,
        }


    def run_copy_scratch_session_results_to_turbo(self, file_glob_patterns: Optional[List[str]] = None, collected_output_glob_patterns: Optional[List[str]] = None, collected_outputs_only: bool = False, include_preprocessing_npy: bool = False, skip_if_dest_newer_or_equal: bool = True, min_source_mtime_cutoff: Optional[datetime] = None, save_copydict_path: Optional[Path] = None) -> Tuple[Dict[Path, Path], Optional[Dict[Path, Path]]]:
        """Copy newly generated session files from Great Lakes scratch session folders to the parallel Turbo tree.

        Discovers files under each included session on ``GreatlakesTurboToScratchHelpers.SCRATCH_DATA_ROOT`` using
        ``file_glob_patterns`` (defaults to pipeline pickle/h5 plus epoch-score-shuffle standalone .pkl globs), unless
        ``collected_outputs_only=True`` (then session-folder sync is skipped).
        Also syncs files under scratch ``Output/collected_outputs`` using ``collected_output_glob_patterns`` (defaults to
        ``DEFAULT_SCRATCH_TO_TURBO_COLLECTED_OUTPUT_FILE_GLOBS``); when ``collected_outputs_only=True``, only that step runs.
        Maps destinations under ``GreatlakesTurboToScratchHelpers.TURBO_DATA_ROOT``, skipping Turbo files that are
        already newer than scratch unless ``skip_if_dest_newer_or_equal=False``. Optionally drops sources older than
        ``min_source_mtime_cutoff`` (defaults to ``self.cutoff_date``).
        """
        active_glob_patterns: List[str] = list(file_glob_patterns) if (file_glob_patterns is not None) else list(DEFAULT_SCRATCH_TO_TURBO_FILE_GLOBS)
        active_collected_output_glob_patterns: List[str] = list(collected_output_glob_patterns) if (collected_output_glob_patterns is not None) else list(DEFAULT_SCRATCH_TO_TURBO_COLLECTED_OUTPUT_FILE_GLOBS)
        scratch_data_root: Path = GreatlakesTurboToScratchHelpers.SCRATCH_DATA_ROOT
        turbo_data_root: Path = GreatlakesTurboToScratchHelpers.TURBO_DATA_ROOT
        effective_min_mtime: Optional[datetime] = min_source_mtime_cutoff if (min_source_mtime_cutoff is not None) else self.cutoff_date
        print(f'scratch_data_root: {scratch_data_root}')
        print(f'turbo_data_root: {turbo_data_root}')
        print(f'collected_outputs_only: {collected_outputs_only}')
        if not collected_outputs_only:
            print(f'session file_glob_patterns: {active_glob_patterns}')
        print(f'collected_output_glob_patterns: {active_collected_output_glob_patterns}')
        print(f'min_source_mtime_cutoff: {effective_min_mtime}')
        if not scratch_data_root.exists():
            print(f'WARN: scratch_data_root does not exist: {scratch_data_root}')
            return {}, None
        if not turbo_data_root.exists():
            print(f'WARN: turbo_data_root does not exist: {turbo_data_root}')
            return {}, None

        planned_copydict: Dict[Path, Path] = {}
        if not collected_outputs_only:
            scratch_session_folders: List[ConcreteSessionFolder] = ConcreteSessionFolder.build_concrete_session_folders(scratch_data_root, self.included_session_contexts)
            session_scratch_roots: Dict[IdentifyingContext, Path] = {a_folder.context: scratch_data_root for a_folder in scratch_session_folders}
            print(f'n_scratch_session_folders: {len(scratch_session_folders)}')
            planned_copydict = ConcreteSessionFolder.build_cross_root_results_sync_copydict(
                scratch_session_folders,
                session_scratch_roots,
                turbo_data_root,
                include_preprocessing_npy=include_preprocessing_npy,
                extra_globs=active_glob_patterns,
                skip_if_dest_newer_or_equal=skip_if_dest_newer_or_equal,
                debug_print=self.debug_print,
            )

        scratch_collected_outputs_path: Path = scratch_data_root.joinpath('Output', 'collected_outputs')
        turbo_collected_outputs_path: Path = turbo_data_root.joinpath('Output', 'collected_outputs')
        if scratch_collected_outputs_path.is_dir() and turbo_collected_outputs_path.is_dir():
            collected_output_source_files: List[Path] = []
            for a_glob_pattern in active_collected_output_glob_patterns:
                collected_output_source_files.extend([a_path.resolve() for a_path in scratch_collected_outputs_path.glob(a_glob_pattern) if a_path.is_file()])
            ## END for a_glob_pattern in active_collected_output_glob_patterns...

            collected_output_source_files = list(dict.fromkeys(collected_output_source_files))
            if len(collected_output_source_files) > 0:
                collected_outputs_copydict: Dict[Path, Path] = build_cross_root_copydict(
                    collected_output_source_files,
                    source_data_root=scratch_collected_outputs_path.resolve(),
                    dest_data_root=turbo_collected_outputs_path.resolve(),
                    skip_if_dest_newer_or_equal=skip_if_dest_newer_or_equal,
                )
                print(f'scratch collected_outputs copydict: {len(collected_outputs_copydict)} file(s) from {scratch_collected_outputs_path}')
                planned_copydict.update(collected_outputs_copydict)
            elif collected_outputs_only:
                print(f'WARN: collected_outputs_only but no files matched under {scratch_collected_outputs_path}')
        else:
            print(f'WARN: skipping collected_outputs sync (scratch={scratch_collected_outputs_path.exists()}, turbo={turbo_collected_outputs_path.exists()})')

        n_before_cutoff: int = len(planned_copydict)
        planned_copydict = self._filter_copydict_by_source_mtime_cutoff(planned_copydict, effective_min_mtime)
        print(f'scratch->turbo copydict: {len(planned_copydict)}/{n_before_cutoff} file(s) after min_source_mtime_cutoff filter')
        self._print_copy_dict_summary(planned_copydict, 'scratch->turbo planned_copydict', show_roots_once=True)

        if save_copydict_path is not None:
            if self.is_dryrun:
                print(f'DRY-RUN: would write scratch->turbo copydict to {save_copydict_path}')
            else:
                save_copydict_to_text_file(planned_copydict, filelist_path=Path(save_copydict_path).resolve(), debug_print=self.debug_print)

        if self.is_dryrun or len(planned_copydict) == 0:
            if self.is_dryrun:
                print(f'DRY-RUN: would copy_movedict({len(planned_copydict)} items) scratch -> turbo')
            return planned_copydict, None

        moved_files_dict: Dict[Path, Path] = copy_movedict(planned_copydict, print_progress=True)
        return planned_copydict, moved_files_dict


    def run_clean_old_files(self, archive_collected_outputs: bool = False, clean_cutoff_date: Optional[datetime] = None,
                            custom_file_globs_dict: Optional[Dict[str, str]] = None, session_rel_search_dir: Optional[str] = None,
                            clean_output_folders: Optional[List[str]] = None, output_custom_file_globs_dict: Optional[Dict[str, Dict[str, str]]] = None, output_rel_search_dir: Optional[Union[str, Dict[str, str]]] = None, archive_cleaned_output_files: bool = False) -> Tuple[list, Optional[Path]]:
        """Delete old backup files in session folders (notebook cell 70); optionally clean shared Output folders.

        custom_file_globs_dict: when provided, **replaces** ``DEFAULT_CLEAN_CONDITIONAL_DELETE_PATTERNS`` for conditional
            (mtime) deletion. Always-delete patterns (``.pkltmp`` / ``.pkl.bak``) are unchanged.
        session_rel_search_dir: when set (e.g. ``'output/'``), only that relative folder under each session is scanned
            (same resolution as export-copy helper). When None, legacy dual scan of session root + ``output/``.
        clean_output_folders: opt-in Output folders to clean (``collected_outputs``, ``gen_scripts``, ``collected_figures``).
        output_custom_file_globs_dict: required per selected Output folder; maps folder name -> ``{desc: glob}``.
        output_rel_search_dir: relative search dir under each selected Output folder, or a per-folder dict.
        archive_cleaned_output_files: move Output-folder matches into that folder's ``OLD/`` instead of deleting.
        archive_collected_outputs: alias that selects ``collected_outputs`` and enables Output-folder archive mode.
        """
        always_delete_patterns = dict(DEFAULT_CLEAN_ALWAYS_DELETE_PATTERNS)
        # always_delete_patterns = {} # disable non-conditional deletes while the pipeline is running in batch

        if custom_file_globs_dict is not None:
            conditional_delete_patterns = dict(custom_file_globs_dict)
            print(f'conditional_delete_patterns: custom_file_globs_dict ({len(conditional_delete_patterns)} key(s)): {list(conditional_delete_patterns.keys())}')
        else:
            conditional_delete_patterns = dict(DEFAULT_CLEAN_CONDITIONAL_DELETE_PATTERNS)
            print(f'conditional_delete_patterns: DEFAULT_CLEAN_CONDITIONAL_DELETE_PATTERNS ({len(conditional_delete_patterns)} key(s))')

        print(f'session_rel_search_dir: {session_rel_search_dir!r} (None => legacy dual scan of session root + output/)')

        ## Numpy files (not wired by default; merge into always/conditional dicts if needed):
        numpy_files_patterns = {
            'position.npy': '*.position.npy',
            'mua.npy': '*.mua.npy',
            'pbe.npy': '*.pbe.npy',
            'non_pbe.npy': '*.non_pbe.npy',
            'interpolated_spike_positions.npy': '*.interpolated_spike_positions.npy',
            'ripple.npy': '*.ripple.npy',
        }

        mat_files_patterns = {
            'epochs_info.mat': '*.epochs_info.mat',
            'laps_info.mat': '*.laps_info.mat',
            'position_info.mat': '*.position_info.mat',
            'spikes.mat': '*.spikes.mat',
        }

        # always_delete_patterns = always_delete_patterns | numpy_files_patterns

        # Define the cutoff date
        # conditional_delete_files_cutoff_date = datetime(2023, 9, 1)  # Example cutoff date
        # conditional_delete_files_cutoff_date = datetime(2025, 8, 1)
        conditional_delete_files_cutoff_date = clean_cutoff_date if clean_cutoff_date is not None else datetime(2025, 2, 20)
        # conditional_delete_files_cutoff_date = datetime(2026, 10, 10)
        # conditional_delete_files_cutoff_date = None

        print(f'conditional_delete_files_cutoff_date: {conditional_delete_files_cutoff_date}')
        print(f'is_dryrun: {self.is_dryrun}')
        print(f'n_known_session_folders: {len(self.all_known_session_concrete_folders)}')
        deleted_file_list = OldFileArchiver.remove_backup_files_from_session_data_folders(
            good_session_concrete_folders=self.all_known_session_concrete_folders,
            always_delete_patterns=always_delete_patterns,
            conditional_delete_patterns=conditional_delete_patterns,
            conditional_delete_files_cutoff_date=conditional_delete_files_cutoff_date,
            is_dryrun=self.is_dryrun,
            debug_print=self.debug_print,
            session_rel_search_dir=session_rel_search_dir,
        )
        n_deleted: int = len(deleted_file_list) if deleted_file_list is not None else 0
        print(f'deleted_file_list: {n_deleted} file(s) {"would be removed" if self.is_dryrun else "removed"}')

        archive_folder: Optional[Path] = None
        selected_output_folders: List[str] = list(clean_output_folders) if clean_output_folders else []
        if archive_collected_outputs and ('collected_outputs' not in selected_output_folders):
            selected_output_folders.append('collected_outputs')
        archive_output_files: bool = bool(archive_cleaned_output_files or archive_collected_outputs)

        if selected_output_folders:
            unknown_folders: List[str] = [v for v in selected_output_folders if v not in CLEAN_OUTPUT_FOLDER_NAMES]
            if unknown_folders:
                raise ValueError(f'unknown clean_output_folders: {unknown_folders}; expected one of {list(CLEAN_OUTPUT_FOLDER_NAMES)}')
            if not output_custom_file_globs_dict:
                raise ValueError('output_custom_file_globs_dict is required when cleaning Output folders; pass explicit per-folder globs')

            output_folder_paths: Dict[str, Path] = {
                'collected_outputs': self.collected_outputs_path,
                'gen_scripts': self.scripts_output_path,
                'collected_figures': self.collected_figures_path,
            }
            selected_output_folder_paths: Dict[str, Path] = {folder_name: output_folder_paths[folder_name] for folder_name in selected_output_folders}
            selected_output_globs_dict: Dict[str, Dict[str, str]] = {}
            for folder_name in selected_output_folders:
                folder_globs = output_custom_file_globs_dict.get(folder_name)
                if not folder_globs:
                    raise ValueError(f'output_custom_file_globs_dict is missing globs for selected folder {folder_name!r}')
                selected_output_globs_dict[folder_name] = dict(folder_globs)
            ## END for folder_name in selected_output_folders...

            print(f'clean_output_folders: {selected_output_folders}')
            print(f'archive_cleaned_output_files: {archive_output_files}')
            output_cleaned_file_list = OldFileArchiver.remove_or_archive_old_files_from_output_folders(
                output_folder_paths=selected_output_folder_paths,
                output_custom_file_globs_dict=selected_output_globs_dict,
                conditional_delete_files_cutoff_date=conditional_delete_files_cutoff_date,
                output_rel_search_dir=output_rel_search_dir,
                is_dryrun=self.is_dryrun,
                archive=archive_output_files,
                debug_print=self.debug_print,
            )
            deleted_file_list = list(deleted_file_list) + list(output_cleaned_file_list)
            if archive_output_files:
                archive_folder = selected_output_folder_paths[selected_output_folders[0]].joinpath('OLD')
                print(f'archive_folder: {archive_folder}')
        ## END if selected_output_folders...
        return deleted_file_list, archive_folder




def _parse_iso_date(value: str) -> datetime:
    return datetime.strptime(value, '%Y-%m-%d')


def _expand_session_file_glob_cli_values(values: Optional[List[str]]) -> List[str]:
    """Flatten ``--session-file-glob`` values; accept a single Python-list literal like ``['loadedSessPickle*.pkl']``."""
    if not values:
        return ['loadedSessPickle*.pkl']
    expanded: List[str] = []
    for value in values:
        text: str = str(value).strip()
        if text.startswith('[') and text.endswith(']'):
            parsed = ast.literal_eval(text)
            if not isinstance(parsed, (list, tuple)) or (len(parsed) > 0 and not all(isinstance(x, str) for x in parsed)):
                raise ValueError(f'--session-file-glob list literal must be a list of strings, got {text!r}')
            expanded.extend([str(x) for x in parsed])
        else:
            expanded.append(text)
    ## END for value in values...
    return expanded


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    def _subfn_parse_clean_conditional_glob(value: str) -> Tuple[str, str]:
        """Parse ``desc:pattern`` CLI tokens for ``--clean-conditional-glob`` (first ``:`` separates key from glob)."""
        if ':' not in value:
            raise argparse.ArgumentTypeError(f'expected desc:pattern, got {value!r}')
        desc, pattern = value.split(':', 1)
        desc = desc.strip()
        pattern = pattern.strip()
        if not desc or not pattern:
            raise argparse.ArgumentTypeError(f'expected non-empty desc:pattern, got {value!r}')
        return desc, pattern


    def _subfn_parse_clean_output_conditional_glob(value: str) -> Tuple[str, str, str]:
        """Parse ``folder:desc:pattern`` CLI tokens for ``--clean-output-conditional-glob``."""
        parts = value.split(':', 2)
        if len(parts) != 3:
            raise argparse.ArgumentTypeError(f'expected folder:desc:pattern, got {value!r}')
        folder_name, desc, pattern = [part.strip() for part in parts]
        if folder_name not in CLEAN_OUTPUT_FOLDER_NAMES:
            raise argparse.ArgumentTypeError(f'unknown Output folder {folder_name!r}; expected one of {list(CLEAN_OUTPUT_FOLDER_NAMES)}')
        if (not desc) or (not pattern):
            raise argparse.ArgumentTypeError(f'expected non-empty folder:desc:pattern, got {value!r}')
        return folder_name, desc, pattern

    parser = argparse.ArgumentParser(description='Post-batch copy of session outputs into collected_outputs / AcrossSession folders (headless GL SSH).')
    run_group = parser.add_argument_group('run groups')
    run_group.add_argument('--run-main', action='store_true', help='Copy session H5, write copydict, build combined tables.')
    run_group.add_argument('--run-copy-sess-files', action='store_true', help='Copy session-folder files matching --session-file-glob into collected_outputs/{batch_day}_{host}/.')
    run_group.add_argument('--run-copy-sess-inst-fr', action='store_true', help='Merge session inst-FR exports; write combined tables under collected_outputs/{batch_day}_{host}/.')
    run_group.add_argument('--run-copy-scratch-to-turbo', action='store_true', help='Copy new session outputs from GL scratch session folders to Turbo.')
    run_group.add_argument('--run-clean-old-files', action='store_true', help='Delete old backup files in session data folders; optionally clean shared Output folders.')
    run_group.add_argument('--all', action='store_true', help='Run all groups: main, inst-FR, scratch->turbo, cleanup.')

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', default=True, help='Print planned copies/deletes only (default).')
    mode.add_argument('--execute', action='store_true', help='Actually copy / write / delete files.')

    today_iso: str = _today_iso_date()
    parser.add_argument('--batch-day-date', type=str, default=today_iso, help=f'Batch day date used in BATCH_DATE_TO_USE (default: today, currently {today_iso}).')
    parser.add_argument('--host-tag', type=str, default=DEFAULT_HOST_TAG, help=f'Host tag appended to BATCH_DATE_TO_USE (default: {DEFAULT_HOST_TAG}).')
    parser.add_argument('--result-date', type=str, default=today_iso, help=f'Result date for inst-FR / glob / cutoff default (default: today, currently {today_iso}).')
    parser.add_argument('--tbin', type=str, default='0.025', help='Decoding time bin size in seconds (e.g. 0.025) or ms token (e.g. 25ms). Default: 0.025.')
    parser.add_argument('--cutoff-date', type=_parse_iso_date, default=None, help='H5 copy/glob cutoff date YYYY-MM-DD (default: --result-date).')
    parser.add_argument('--data-root', type=Path, default=None, help='Override data root (otherwise first extant known path).')
    parser.add_argument('--scripts-output-path', type=Path, default=None, help='Override gen_scripts path (otherwise first extant known path).')
    parser.add_argument('--collected-outputs-path', type=Path, default=None, help='Override collected_outputs path (otherwise first extant known path).')
    parser.add_argument('--copy-figures', action='store_true', help='With --run-main, copy gen_scripts figures into collected_figures.')
    parser.add_argument('--figures-export-date', type=str, default=None, help='batch_export_folder_date for figure copy (default: --batch-day-date).')
    parser.add_argument('--post-compute', action='store_true', help='With --run-main, run AcrossSessionsResults.post_compute_all_sessions_processing.')
    parser.add_argument('--plotting', action='store_true', help='With --run-main, save Agg firing-rate-index figure.')
    parser.add_argument('--archive-collected-outputs', action='store_true', help='With --run-clean-old-files, archive matching collected_outputs files into collected_outputs/OLD/ (requires --clean-output-conditional-glob for collected_outputs).')
    parser.add_argument('--clean-cutoff-date', type=_parse_iso_date, default=None, help=f'Conditional-delete cutoff for --run-clean-old-files (default: {DEFAULT_CLEAN_CUTOFF_DATE}).')
    parser.add_argument('--clean-session-rel-search-dir', type=str, default=None, help='With --run-clean-old-files, only scan this relative folder under each session (e.g. output/). Omit for legacy dual scan of session root + output/.')
    parser.add_argument('--clean-conditional-glob', action='append', default=None, dest='clean_conditional_globs', type=_subfn_parse_clean_conditional_glob, help='With --run-clean-old-files, replace default conditional patterns with desc:pattern (repeatable; e.g. h5:**/*.h5).')
    parser.add_argument('--clean-output-folder', action='append', default=None, dest='clean_output_folders', choices=list(CLEAN_OUTPUT_FOLDER_NAMES), help='With --run-clean-old-files, opt in to cleaning this shared Output folder (repeatable).')
    parser.add_argument('--clean-output-conditional-glob', action='append', default=None, dest='clean_output_conditional_globs', type=_subfn_parse_clean_output_conditional_glob, help='With --run-clean-old-files, Output-folder glob as folder:desc:pattern (repeatable; e.g. collected_outputs:h5:**/*.h5).')
    parser.add_argument('--clean-output-rel-search-dir', type=str, default=None, help='With --run-clean-old-files, relative search dir under each selected Output folder. Omit / empty = folder root.')
    parser.add_argument('--archive-cleaned-output-files', action='store_true', help='With --run-clean-old-files, archive selected Output-folder matches into each folder OLD/ instead of deleting.')
    parser.add_argument('--debug-print', action='store_true', help='Enable debug printing.')
    parser.add_argument('--session-file-glob', '--session-file-globs', action='append', default=None, dest='session_file_globs', help='With --run-copy-sess-files, glob under each session search dir (repeatable; default: loadedSessPickle*.pkl). Also accepts a Python list literal.')
    parser.add_argument('--session-file-rel-search-dir', type=str, default='', help="With --run-copy-sess-files, relative folder under each session to search (default: '' = session root; use 'output/' for session output/).")
    parser.add_argument('--modified-after', type=_parse_iso_date, default=None, help='With --run-copy-sess-files, only copy sources whose filesystem mtime is on/after YYYY-MM-DD (also used as helper cutoff when set).')
    parser.add_argument('--scratch-to-turbo-glob', action='append', default=None, dest='scratch_to_turbo_globs', help='Glob relative to each scratch session folder (repeatable; default: pipeline pickle/h5 globs). Ignored with --scratch-to-turbo-collected-outputs-only.')
    parser.add_argument('--scratch-to-turbo-collected-output-glob', action='append', default=None, dest='scratch_to_turbo_collected_output_globs', help='Glob under scratch Output/collected_outputs (repeatable; default: DEFAULT_SCRATCH_TO_TURBO_COLLECTED_OUTPUT_FILE_GLOBS).')
    parser.add_argument('--scratch-to-turbo-collected-outputs-only', action='store_true', help='With --run-copy-scratch-to-turbo, sync only collected_outputs globs (skip session-folder files).')
    parser.add_argument('--scratch-to-turbo-include-preprocessing-npy', action='store_true', help='With --run-copy-scratch-to-turbo, also sync session-stem *.npy preprocessing files.')
    parser.add_argument('--scratch-to-turbo-overwrite-newer-dest', action='store_true', help='With --run-copy-scratch-to-turbo, copy even when Turbo dest mtime is newer than scratch source.')
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    execute: bool = bool(args.execute)
    is_dryrun: bool = not execute

    run_main_flag: bool = bool(args.run_main or args.all)
    run_copy_sess_files_flag: bool = bool(args.run_copy_sess_files)
    run_inst_fr_flag: bool = bool(args.run_copy_sess_inst_fr or args.all)
    run_scratch_to_turbo_flag: bool = bool(args.run_copy_scratch_to_turbo or args.all)
    run_clean_flag: bool = bool(args.run_clean_old_files or args.all)
    if not (run_main_flag or run_copy_sess_files_flag or run_inst_fr_flag or run_scratch_to_turbo_flag or run_clean_flag):
        print('No run group specified. Use --run-main, --run-copy-sess-files, --run-copy-sess-inst-fr, --run-copy-scratch-to-turbo, --run-clean-old-files, or --all.')
        return 2

    cutoff_date: datetime = args.cutoff_date if args.cutoff_date is not None else _parse_iso_date(args.result_date)
    clean_cutoff_date: datetime = args.clean_cutoff_date if args.clean_cutoff_date is not None else _parse_iso_date(DEFAULT_CLEAN_CUTOFF_DATE)

    cli_tbin: Optional[float] = parse_decoding_time_bin_size_str(args.tbin)
    cleanup_only: bool = bool(run_clean_flag and (not run_main_flag) and (not run_copy_sess_files_flag) and (not run_inst_fr_flag) and (not run_scratch_to_turbo_flag))
    ctx = PostBatchCopyContext.init_from_paths(
        batch_day_date=args.batch_day_date,
        host_tag=args.host_tag,
        result_date_to_use=args.result_date,
        cutoff_date=cutoff_date,
        data_root=args.data_root,
        scripts_output_path=args.scripts_output_path,
        collected_outputs_path=args.collected_outputs_path,
        is_dryrun=is_dryrun,
        debug_print=args.debug_print,
        cleanup_only=cleanup_only,
    )
    ctx = ctx.configure_run_main(decoding_time_bin_size=cli_tbin)

    print('-' * 80)
    print(f'BATCH_DATE_TO_USE: {ctx.batch_date_to_use}')
    print(f'result_date_to_use: {ctx.result_date_to_use}')
    print(f'cutoff_date: {ctx.cutoff_date}')
    print(f'job_suffix: {ctx.job_suffix}')
    print(f'n_included_sessions: {len(ctx.included_session_contexts)}')
    print(f'mode: {"EXECUTE" if execute else "DRY-RUN (no changes)"}')
    print(f'run_main: {run_main_flag}  run_copy_sess_files: {run_copy_sess_files_flag}  run_copy_sess_inst_fr: {run_inst_fr_flag}  run_copy_scratch_to_turbo: {run_scratch_to_turbo_flag}  run_clean_old_files: {run_clean_flag}')
    print('-' * 80)

    if run_main_flag:
        print('[run-main]')
        ctx.run_main(copy_figures=args.copy_figures, post_compute=args.post_compute, plotting=args.plotting, figures_export_date=args.figures_export_date)
    if run_copy_sess_files_flag:
        print('[run-copy-sess-files]')
        ctx.run_copy_sess_files(file_glob_patterns=_expand_session_file_glob_cli_values(args.session_file_globs), session_rel_search_dir=args.session_file_rel_search_dir, modified_after=args.modified_after)
    if run_inst_fr_flag:
        print('[run-copy-sess-inst-fr]')
        ctx.run_copy_sess_inst_fr_data_to_across_session_pkl()
    if run_scratch_to_turbo_flag:
        print('[run-copy-scratch-to-turbo]')
        scratch_to_turbo_copydict_path: Path = ctx.collected_outputs_path.joinpath(f'scratch_to_turbo_copydict_{ctx.batch_date_to_use}.csv').resolve()
        ctx.run_copy_scratch_session_results_to_turbo(
            file_glob_patterns=args.scratch_to_turbo_globs,
            collected_output_glob_patterns=args.scratch_to_turbo_collected_output_globs,
            collected_outputs_only=bool(args.scratch_to_turbo_collected_outputs_only),
            include_preprocessing_npy=bool(args.scratch_to_turbo_include_preprocessing_npy),
            skip_if_dest_newer_or_equal=not bool(args.scratch_to_turbo_overwrite_newer_dest),
            save_copydict_path=scratch_to_turbo_copydict_path,
        )
    if run_clean_flag:
        print('[run-clean-old-files]')
        clean_custom_file_globs_dict: Optional[Dict[str, str]] = None
        if args.clean_conditional_globs:
            clean_custom_file_globs_dict = dict(args.clean_conditional_globs)
        clean_output_folders: Optional[List[str]] = list(args.clean_output_folders) if args.clean_output_folders else None
        output_custom_file_globs_dict: Optional[Dict[str, Dict[str, str]]] = None
        if args.clean_output_conditional_globs:
            output_custom_file_globs_dict = {}
            for folder_name, desc, pattern in args.clean_output_conditional_globs:
                output_custom_file_globs_dict.setdefault(folder_name, {})[desc] = pattern
            ## END for folder_name, desc, pattern in args.clean_output_conditional_globs...
            if clean_output_folders is None:
                clean_output_folders = list(output_custom_file_globs_dict.keys())
        ctx.run_clean_old_files(
            archive_collected_outputs=args.archive_collected_outputs,
            clean_cutoff_date=clean_cutoff_date,
            custom_file_globs_dict=clean_custom_file_globs_dict,
            session_rel_search_dir=args.clean_session_rel_search_dir,
            clean_output_folders=clean_output_folders,
            output_custom_file_globs_dict=output_custom_file_globs_dict,
            output_rel_search_dir=args.clean_output_rel_search_dir,
            archive_cleaned_output_files=bool(args.archive_cleaned_output_files),
        )

    if not execute:
        print('\nRe-run with --execute to apply copies/deletes.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
