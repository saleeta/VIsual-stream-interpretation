# roi_utils.py

import numpy as np
import logging
import os
import nibabel as nib # Import nibabel here, as load_mask_from_nii will be moved here

import config
# Removed: from data_loader import load_mask_from_nii # This caused the circular import

# Configure logging for this module
logger = logging.getLogger(__name__)

def load_mask_from_nii(nii_path):
    """
    Helper function to load NIfTI mask data.
    Moved here from data_loader.py to resolve circular import.
    """
    logger.debug(f"Loading NIfTI mask from: {nii_path}")
    try:
        mask_data = nib.load(nii_path).get_fdata().squeeze()
        logger.debug(f"NIfTI mask loaded. Shape: {mask_data.shape}")
        return mask_data
    except FileNotFoundError:
        logger.error(f"Error: NIfTI mask file not found at {nii_path}")
        raise
    except Exception as e:
        logger.error(f"Error loading NIfTI mask: {e}")
        raise

def iterate_roi(roi_groups: list, voxel_roi_map: np.ndarray, roi_id_to_name_map: dict, group_names: list = None):
    """
    Generates masks and names for predefined ROI groups.

    Args:
        roi_groups (list): A list of lists, where each inner list contains ROI IDs
                           that form a single group (e.g., a dorsal stream group).
        voxel_roi_map (np.ndarray): The full voxel-wise ROI map (e.g., HCP_MMP1.nii.gz data).
        roi_id_to_name_map (dict): A mapping from ROI ID (integer) to its string name.
        group_names (list, optional): A list of predefined names for each ROI group.
                                      If None, names are generated from ROI IDs. Defaults to None.

    Yields:
        tuple: A tuple containing:
            - np.ndarray: A boolean mask for the current ROI group (same shape as voxel_roi_map).
            - str: The name of the current ROI group.
    """
    logger.info("Iterating through ROI groups to create masks.")
    for k, g_ids in enumerate(roi_groups):
        # Determine the group name
        if group_names is None:
            g_name_parts = [roi_id_to_name_map.get(roi_id, f"Unknown_ROI_{roi_id}") for roi_id in g_ids]
            g_name = "-".join(g_name_parts)
        else:
            g_name = group_names[k]

        # Create the boolean mask for the current group
        mask = np.zeros(shape=voxel_roi_map.shape, dtype=bool)
        for roi_id in g_ids:
            # Corrected: Check if roi_id (integer) is a KEY in ROI_MAP
            # Also, ensure roi_id is within the valid range of HCP labels (0-180)
            if roi_id in roi_id_to_name_map and 0 <= roi_id <= 180: # Added bounds check
                mask = np.logical_or(mask, voxel_roi_map == roi_id)
            else:
                logger.warning(f"ROI ID {roi_id} not found in ROI_MAP keys or is out of valid HCP range (0-180) during mask creation. Skipping for group {g_name}.")

        if np.sum(mask) == 0:
            logger.warning(f"Generated an empty mask for ROI group: {g_name}. This might indicate an issue with ROI IDs or mask data.")
        else:
            logger.info(f"Generated mask for ROI group: {g_name} (contains {np.sum(mask)} voxels).")

        yield mask, g_name

def z_score(data: np.ndarray, axis: int = 1) -> np.ndarray:
    """
    Performs z-scoring on the input data along a specified axis.
    (Recreated from your snippet's src.numpy_utility import)

    Args:
        data (np.ndarray): The input data array.
        axis (int, optional): The axis along which to compute the mean and standard deviation. Defaults to 1.

    Returns:
        np.ndarray: The z-scored data array.
    """
    logger.debug(f"Z-scoring data along axis {axis}. Input shape: {data.shape}")
    mean = data.mean(axis=axis, keepdims=True)
    std = data.std(axis=axis, keepdims=True)
    # Add a small epsilon to prevent division by zero for constant-valued voxels
    z_scored_data = (data - mean) / (std + 1e-8)
    logger.debug(f"Z-scoring complete. Output shape: {z_scored_data.shape}")
    return z_scored_data

def get_subject_roi_masks(subject_id: int):
    """
    Loads the full HCP_MMP1 mask for a subject and generates boolean masks
    for the predefined ROI groups.

    Args:
        subject_id (int): The subject number (e.g., 1 for subj01).

    Returns:
        list: A list of (mask, name) tuples for each ROI group.
    """
    logger.info(f"Loading full HCP_MMP1 mask for subj{subject_id:02d}.")
    voxel_HCP_full = load_mask_from_nii(os.path.join(config.MASK_ROOT, f"subj{subject_id:02d}", "func1pt8mm", "roi", "HCP_MMP1.nii.gz"))
    # Ensure voxel_HCP_full is integer type for mask comparison
    voxel_HCP_full = voxel_HCP_full.astype(int)

    logger.info(f"Creating specific ROI group masks for subj{subject_id:02d}.")
    masks = list(iterate_roi(config.ROI_GROUPS, voxel_HCP_full, config.ROI_MAP, config.ROI_GROUP_NAMES))
    logger.info(f"Generated {len(masks)} ROI masks for subj{subject_id:02d}.")
    return masks

def get_union_roi_mask_and_voxel_indices(subject_id: int):
    """
    Loads the full HCP_MMP1 mask, creates a union mask of all specified ROIs,
    and provides a mapping of individual ROI voxel indices within this union mask.

    Args:
        subject_id (int): The subject number (e.g., 1 for subj01).

    Returns:
        tuple:
            - np.ndarray: A 3D boolean mask representing the union of all specified ROIs.
            - dict: A dictionary where keys are ROI group names (str) and values are
                    np.ndarray of 1D indices (integers) of voxels belonging to that ROI
                    *relative to the flattened union mask*.
            - np.ndarray: The 1D indices of all voxels within the union mask, relative to the full brain volume.
    """
    logger.info(f"Creating union ROI mask and voxel indices for subj{subject_id:02d}.")
    
    # Load the full HCP_MMP1 mask for the subject
    full_hcp_mask_path = os.path.join(config.MASK_ROOT, f"subj{subject_id:02d}", "func1pt8mm", "roi", "HCP_MMP1.nii.gz")
    voxel_HCP_full = load_mask_from_nii(full_hcp_mask_path)
    # Ensure voxel_HCP_full is integer type for mask comparison
    voxel_HCP_full = voxel_HCP_full.astype(int)
    logger.info(f"Full HCP_MMP1 mask loaded for union creation. Shape: {voxel_HCP_full.shape}")

    # Create the union mask
    union_mask = np.zeros(shape=voxel_HCP_full.shape, dtype=bool)
    for g_ids in config.ROI_GROUPS:
        for roi_id in g_ids:
            # Corrected: Check if roi_id (integer) is a KEY in ROI_MAP AND within valid HCP range
            if roi_id in config.ROI_MAP and 0 <= roi_id <= 180: # Added bounds check
                union_mask = np.logical_or(union_mask, voxel_HCP_full == roi_id)
            else:
                logger.warning(f"ROI ID {roi_id} not found in ROI_MAP keys or is out of valid HCP range (0-180) during union mask creation. Skipping.")
    
    if np.sum(union_mask) == 0:
        logger.error(f"Union mask for subj{subject_id:02d} is empty. Check ROI_GROUPS and HCP_MMP1.nii.gz data.")
        return union_mask, {}, np.array([])

    logger.info(f"Union mask created (contains {np.sum(union_mask)} voxels).")

    # Get the 1D indices of all voxels within the union mask, relative to the full brain volume
    # This flattens the 3D mask and gets the indices where it's True
    union_mask_flat_indices = np.where(union_mask.ravel())[0]
    logger.info(f"Flattened union mask has {len(union_mask_flat_indices)} active voxels.")

    # Create a mapping from full brain 1D indices to union mask 1D indices
    # This helps in quickly finding a voxel's position within the compressed union data
    full_to_union_idx_map = np.full(voxel_HCP_full.size, -1, dtype=int)
    full_to_union_idx_map[union_mask_flat_indices] = np.arange(len(union_mask_flat_indices))

    # Initialize the dictionary for ROI voxel indices within the union mask
    roi_voxel_indices_in_union_mask = {} 
    
    for k, g_ids in enumerate(config.ROI_GROUPS):
        roi_name = config.ROI_GROUP_NAMES[k]
        
        # Create a boolean mask for the current individual ROI group (3D)
        individual_roi_mask = np.zeros(shape=voxel_HCP_full.shape, dtype=bool)
        for roi_id in g_ids:
            # Corrected: Check if roi_id (integer) is a KEY in ROI_MAP AND within valid HCP range
            if roi_id in config.ROI_MAP and 0 <= roi_id <= 180: # Added bounds check
                individual_roi_mask = np.logical_or(individual_roi_mask, voxel_HCP_full == roi_id)
        
        # Find the 1D indices of this individual ROI's voxels in the *full brain volume*
        individual_roi_flat_indices_full_brain = np.where(individual_roi_mask.ravel())[0]

        # Map these full brain indices to their positions within the flattened union mask
        # We only care about voxels that are *both* in the individual ROI and in the union mask
        # Use the pre-computed full_to_union_idx_map for efficiency
        indices_in_union = full_to_union_idx_map[individual_roi_flat_indices_full_brain]
        # Filter out -1 values (voxels in individual ROI but not in union mask - should not happen if union is correct)
        indices_in_union = indices_in_union[indices_in_union != -1]

        if len(indices_in_union) == 0:
            logger.warning(f"ROI group '{roi_name}' has no voxels within the union mask. This might indicate an issue.")
        
        roi_voxel_indices_in_union_mask[roi_name] = indices_in_union
        logger.debug(f"ROI '{roi_name}' has {len(indices_in_union)} voxels within the union mask.")

    # Add logging for the count of unique ROIs found within the union mask
    logger.info(f"Union mask contains data for {len(roi_voxel_indices_in_union_mask)} unique ROIs.")
    logger.info(f"Finished creating union mask and individual ROI indices for subj{subject_id:02d}.")
    # Corrected: Use the correct variable name in the return statement
    return union_mask, roi_voxel_indices_in_union_mask, union_mask_flat_indices


if __name__ == '__main__':
    # Example usage for testing this module
    logging.basicConfig(level=config.LOG_LEVEL, format='%(asctime)s - %(levelname)s - %(message)s') # Use config.LOG_LEVEL

    # Test z-scoring
    test_data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float32)
    z_data = z_score(test_data, axis=1)
    print(f"Original data:\n{test_data}")
    print(f"Z-scored data (axis=1):\n{z_data}")

    # Test ROI mask generation for subject 1
    subject_id_test = 1
    try:
        roi_masks = get_subject_roi_masks(subject_id_test)
        print(f"\nFirst 3 ROI masks for subj0{subject_id_test}:")
        for i, (mask, name) in enumerate(roi_masks[:3]):
            print(f"  {name}: mask shape {mask.shape}, sum of True values {np.sum(mask)}")
    except Exception as e:
        print(f"Failed to get ROI masks for subj0{subject_id_test}: {e}")

    # Test union mask creation
    try:
        union_mask, roi_indices_in_union, union_mask_flat_indices = get_union_roi_mask_and_voxel_indices(subject_id_test)
        print(f"\nUnion mask shape: {union_mask.shape}, Total voxels in union: {np.sum(union_mask)}")
        print(f"Total flattened union mask indices: {len(union_mask_flat_indices)}")
        print("\nFirst 3 ROI indices within union mask:")
        for i, roi_name in enumerate(list(roi_indices_in_union.keys())[:3]):
            indices = roi_indices_in_union[roi_name]
            print(f"  {roi_name}: {len(indices)} voxels (first 5 indices: {indices[:5] if len(indices) > 0 else 'N/A'})")
    except Exception as e:
        print(f"Failed to create union mask for subj0{subject_id_test}: {e}")
