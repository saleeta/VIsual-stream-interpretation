# rsa_analysis.py
import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
import logging

from roi_utils import z_score
import config
from data_loader import get_subject_fmri_data

# Configure logging for this module
logger = logging.getLogger(__name__)

def calculate_roi_rdms_for_subject(subject_id: int, nsda, stim_info: pd.DataFrame, target_roi_name: str = None):
    """
    Calculates and saves ROI RDMs. It receives betas that have been
    pre-processed (z-scored per session) by the data_loader.
    """
    sub_str = f'subj{subject_id:02d}'
    logger.info(f"--- Starting RDM calculation for {sub_str} ---")

    # Define the subject-specific output directory
    subject_rdm_output_dir = os.path.join(config.RDM_OUTPUT_PATH, sub_str)
    os.makedirs(subject_rdm_output_dir, exist_ok=True)
    logger.info(f"Subject RDM output directory created: {subject_rdm_output_dir}")

    # --- NEW LOGIC: Check if all ROIs for this subject already have saved RDMs ---
    all_rdms_exist = True
    missing_rdm_files = []
    for roi_name in config.ROI_GROUP_NAMES:
        roi_rdm_filename = os.path.join(subject_rdm_output_dir, f"{roi_name}_RDM.npy")
        if not os.path.exists(roi_rdm_filename):
            all_rdms_exist = False
            missing_rdm_files.append(roi_rdm_filename)
    
    if all_rdms_exist:
        logger.info(f"All RDMs for {sub_str} already exist. Skipping fMRI data loading and RDM calculation.")
        return # Exit early if all RDMs are present
    else:
        logger.warning(f"Not all RDMs for {sub_str} exist. Proceeding with RDM calculation for missing files.")
        logger.warning(f"Missing RDM files for {sub_str}:")
        for f in missing_rdm_files:
            logger.warning(f"  - {f}")

    # --- END NEW LOGIC ---

    # Fetch fMRI data for the subject (only if not all RDMs exist)
    logger.info(f"Fetching pre-processed fMRI data for {sub_str}...")
    sampled_conditions, betas_avg_dict_union_masked, roi_voxel_indices_in_union = \
        get_subject_fmri_data(subject_id, nsda, roi_name=target_roi_name, conditions_only=False)
    logger.info(f"Completed fetching pre-processed fMRI data for {sub_str}.")

    if not sampled_conditions.size > 0:
        logger.error(f"No sampled conditions found for {sub_str}. Skipping RDM calculation.")
        return

    # Iterate through each ROI and calculate RDM
    # If target_roi_name is specified, only process that ROI; otherwise process all ROIs
    rois_to_process = [target_roi_name] if target_roi_name else config.ROI_GROUP_NAMES
    
    for roi_name in rois_to_process:
        roi_rdm_filename = os.path.join(subject_rdm_output_dir, f"{roi_name}_RDM.npy")
        
        # Check again if the current RDM exists (in case it was created by another process
        # or if the initial check was for 'all' and now we're processing individual missing ones)
        if os.path.exists(roi_rdm_filename):
            logger.info(f"RDM for ROI: {roi_name} in {sub_str} already exists. Skipping calculation.")
            continue

        logger.info(f"Calculating RDM for ROI: {roi_name} in {sub_str}")

        roi_indices_in_union_data = roi_voxel_indices_in_union.get(roi_name)
        
        if roi_indices_in_union_data is None or len(roi_indices_in_union_data) == 0:
            logger.warning(f"ROI '{roi_name}' has no valid voxels in the union mask. Skipping RDM calculation.")
            continue

        roi_betas_list = []
        for nsd_id in sampled_conditions:
            if nsd_id not in betas_avg_dict_union_masked:
                logger.warning(f"NSD ID {nsd_id} from sampled_conditions not found in betas_avg_dict_union_masked. Skipping for ROI {roi_name}.")
                continue

            union_masked_beta_map_1d = betas_avg_dict_union_masked[nsd_id]
            
            if not isinstance(union_masked_beta_map_1d, np.ndarray):
                logger.error(f"betas_avg_dict_union_masked[{nsd_id}] is not a NumPy array. Type: {type(union_masked_beta_map_1d)}. Skipping.")
                continue
            
            if roi_indices_in_union_data.size > 0 and (np.max(roi_indices_in_union_data) >= union_masked_beta_map_1d.size or np.min(roi_indices_in_union_data) < 0):
                logger.error(f"IndexError check for ROI '{roi_name}', nsd_id {nsd_id}: Max index requested ({np.max(roi_indices_in_union_data) if roi_indices_in_union_data.size > 0 else 'N/A'}) is out of bounds for array size ({union_masked_beta_map_1d.size}). Skipping.")
                continue

            try:
                roi_betas_list.append(union_masked_beta_map_1d[roi_indices_in_union_data])
            except IndexError as e:
                logger.error(f"Unexpected IndexError for ROI '{roi_name}', nsd_id {nsd_id}: {e}. Array size: {union_masked_beta_map_1d.size}, Max index requested: {np.max(roi_indices_in_union_data) if roi_indices_in_union_data.size > 0 else 'N/A'}. Skipping.")
                continue

        if not roi_betas_list:
            logger.warning(f"No valid beta data extracted for ROI {roi_name} after union mask and filtering. Skipping RDM.")
            continue

        roi_data_matrix = np.stack(roi_betas_list, axis=0)
        logger.info(f"ROI data matrix shape for {roi_name}: {roi_data_matrix.shape}")

        try:
            if roi_data_matrix.shape[1] <= 1:
                logger.warning(f"ROI '{roi_name}' has too few voxels ({roi_data_matrix.shape[1]}) for correlation (requires > 1). Skipping RDM.")
                continue
            if roi_data_matrix.shape[0] <= 1:
                logger.warning(f"ROI '{roi_name}' has too few conditions ({roi_data_matrix.shape[0]}) for RDM calculation (requires > 1). Skipping RDM.")
                continue

            rdm_condensed = pdist(roi_data_matrix, metric='correlation')
            rdm_square = squareform(rdm_condensed)
            logger.info(f"RDM calculated on CPU for {roi_name}. Shape: {rdm_square.shape}")
        except ValueError as e:
            logger.error(f"Error calculating RDM for {roi_name}: {e}. This might happen if all voxels in ROI have constant values.")
            continue
        except Exception as e:
            logger.error(f"An unexpected error occurred during RDM calculation for {roi_name}: {e}")
            continue

        np.save(roi_rdm_filename, rdm_square)
        logger.info(f"RDM for {roi_name} saved to: {roi_rdm_filename}")

    logger.info(f"--- RDM calculation complete for {sub_str} ---")

def get_all_subjects_rdms(num_subjects: int, nsda, stim_info: pd.DataFrame):
    """
    Calculates RDMs for all specified subjects.

    Args:
        num_subjects (int): The total number of subjects to process.
        nsda (NSDAccess): An initialized NSDAccess object.
        stim_info (pd.DataFrame): DataFrame containing stimulus information.
    """
    logger.info(f"Starting RDM calculation for all {num_subjects} subjects.")
    for s_idx in range(1, num_subjects + 1): # Subject IDs are 1-indexed
        calculate_roi_rdms_for_subject(s_idx, nsda, stim_info)
    logger.info("All subject RDM calculations finished.")

if __name__ == '__main__':
    # Example usage for testing this module directly
    # This block is for testing rsa_analysis.py standalone, not when run via main.py

    # The config import needs to be here for standalone execution
    # import sys
    # sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))) # Adjust path to config
    # import config

    # Assuming config is correctly imported and LOG_LEVEL is set
    logging.basicConfig(level=config.LOG_LEVEL, format='%(asctime)s - %(levelname)s - %(message)s')
    logger.info("Running rsa_analysis.py in standalone test mode.")

    # You would need to set up dummy nsda and stim_info objects or load real ones
    # for this block to run. This is typically done in main.py.
    # from nsd_access import NSDAccess
    # from data_loader import load_nsd_stim_info
    # nsda_access = NSDAccess(config.NSD_DATA_ROOT)
    # stim_info_df = load_nsd_stim_info()

    # Example: Test for a single subject
    # subject_id_test = 1
    # try:
    #     calculate_roi_rdms_for_subject(subject_id_test, nsda_access, stim_info_df)
    # except Exception as e:
    #     logger.error(f"An error occurred during single subject RDM calculation in standalone mode: {e}")