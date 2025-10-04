# data_loader.py

import os
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.io import loadmat
from tqdm import tqdm
import logging
import sys

from nsd_access import NSDAccess
from utils.nsd_get_data import get_conditions, get_betas
from utils.utils import average_over_conditions 


import config
from roi_utils import get_union_roi_mask_and_voxel_indices

logger = logging.getLogger(__name__)

def load_nsd_experiment_design():
    """Loads the NSD experiment design file."""
    logger.info(f"Loading NSD experiment design from: {config.EXP_DESIGN_FILE}")
    try:
        exp_design = loadmat(config.EXP_DESIGN_FILE, squeeze_me=True)
        logger.info("NSD experiment design loaded successfully.")
        return exp_design
    except FileNotFoundError:
        logger.error(f"Error: NSD experiment design file not found at {config.EXP_DESIGN_FILE}")
        raise

def load_nsd_stim_info():
    """Loads the merged NSD stimulus information pickle file."""
    logger.info(f"Loading NSD stim info from: {config.NSD_STIMINFO_FILE}")
    try:
        stiminfo = pd.read_pickle(config.NSD_STIMINFO_FILE)
        logger.info("NSD stim info loaded successfully.")
        return stiminfo
    except FileNotFoundError:
        logger.error(f"Error: NSD stim info file not found at {config.NSD_STIMINFO_FILE}")
        raise

# <<< ADDED: zscore_by_run function from extract_cortical_voxels.py >>>
def zscore_by_run(mat):
    """
    Applies z-scoring to a matrix of betas, run by run.
    A session has 12 runs; runs have 62 or 63 trials.
    This logic is adapted from your extract_cortical_voxels.py script.
    """
    from scipy.stats import zscore

    # Determine number of runs from the total number of trials
    num_runs = int(np.ceil(mat.shape[0] / (750 / 12))) # 750 trials per session, 12 runs per session
    
    zscored_mat = np.zeros_like(mat)
    index_so_far = 0
    
    logger.info(f"Applying z-scoring across {num_runs} runs...")
    for i in tqdm(range(num_runs), desc="Z-scoring runs"):
        # Even-numbered runs have 62 trials, odd have 63
        num_trials_in_run = 62 if (i + 1) % 2 == 0 else 63
        
        # Check for final partial run
        if index_so_far + num_trials_in_run > mat.shape[0]:
            num_trials_in_run = mat.shape[0] - index_so_far
        
        if num_trials_in_run == 0:
            break
            
        run_slice = slice(index_so_far, index_so_far + num_trials_in_run)
        zscored_mat[run_slice, :] = zscore(mat[run_slice, :], axis=0) # Z-score each voxel's responses for the run
        
        index_so_far += num_trials_in_run

    return zscored_mat
# <<< END OF ADDITION >>>

# <<< REWRITTEN: This function now performs the full, correct preprocessing >>>
def get_subject_fmri_data(subject_id: int, nsda: NSDAccess, roi_name: str = None, conditions_only: bool = False):
    """
    Fetches fMRI beta series data using official helpers with detailed logging.
    
    Args:
        subject_id: Subject number (1-8)
        nsda: NSDAccess instance
        roi_name: Specific ROI name to load data for. If None, loads union of all ROIs (legacy behavior)
        conditions_only: If True, only return conditions without loading beta data
    """
    sub = f'subj{subject_id:02d}'
    logger.info(f"--- Starting Data Prep for {sub} ---")

    # Step 1: Get condition list using official helper
    logger.info(f"[1/5] Getting trial conditions for {sub}...")
    all_conditions = get_conditions(config.NSD_DATA_ROOT, sub, config.N_SESSIONS)
    all_conditions = np.asarray(all_conditions).ravel()
    logger.info(f"  - Found {len(all_conditions)} total trials.")
    logger.debug(f"  - Example trial conditions: {all_conditions[:5]}")

    # Step 2: Identify unique images with 3 repetitions
    logger.info("[2/5] Identifying unique images with 3 repetitions...")
    unique_ids, counts = np.unique(all_conditions, return_counts=True)
    sample_images = unique_ids[counts == 3]
    logger.info(f"  - Found {len(sample_images)} unique images for analysis.")
    logger.debug(f"  - Example unique image IDs: {sample_images[:5]}")

    if conditions_only:
        logger.info("  - conditions_only=True, returning unique image IDs now.")
        return sample_images, None, None

    # Step 3: Get ROI mask (either specific ROI or union of all ROIs)
    if roi_name:
        logger.info(f"[3/5] Generating mask for specific ROI: {roi_name}...")
        # Import ROI utilities here to avoid circular imports
        from roi_utils import get_roi_mask_and_voxel_indices
        roi_mask_3d, roi_indices_in_mask = get_roi_mask_and_voxel_indices(subject_id, roi_name)
        if np.sum(roi_mask_3d) == 0:
            logger.warning(f"No voxels found for ROI: {roi_name}")
            return np.array([]), {}, {}
        logger.info(f"  - ROI mask created with {np.sum(roi_mask_3d)} voxels.")
        # For consistency with existing code, use same variable names
        union_mask_3d = roi_mask_3d
        roi_indices_in_union = {roi_name: roi_indices_in_mask}
    else:
        logger.info("[3/5] Generating union ROI mask (legacy mode)...")
        union_mask_3d, roi_indices_in_union, _ = get_union_roi_mask_and_voxel_indices(subject_id)
        if np.sum(union_mask_3d) == 0:
            return np.array([]), {}, {}
        logger.info(f"  - Union mask created with {np.sum(union_mask_3d)} voxels.")

    # Step 4: Fetch all single-trial betas
    logger.info(f"[4/5] Fetching single-trial betas for all {len(all_conditions)} trials...")
    betas_all_trials = get_betas(config.NSD_DATA_ROOT, sub, config.N_SESSIONS, mask=union_mask_3d)
    logger.info(f"  - Betas loaded with shape: {betas_all_trials.shape}")
    
    # Step 5: Average betas over conditions
    logger.info("[5/5] Averaging betas across trials for each unique image...")
    betas_avg_dict = average_over_conditions(betas_all_trials, all_conditions, sample_images)
    logger.info(f"  - Averaging complete. Result is a dictionary with {len(betas_avg_dict)} entries.")
    
    return sample_images, betas_avg_dict, roi_indices_in_union