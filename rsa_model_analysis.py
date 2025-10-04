# rsa_model_analysis.py

import os
import numpy as np
import pandas as pd
import logging
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
import warnings
from collections import defaultdict
import matplotlib.pyplot as plt # NEW: Import matplotlib for plotting
import seaborn as sns # NEW: Import seaborn for heatmaps

# NEW: Import NSDAccess
from nsd_access import NSDAccess

# Suppress specific warnings that might arise from stats calculations on NaNs
warnings.filterwarnings('ignore', category=RuntimeWarning, message='invalid value encountered in subtract')
warnings.filterwarnings('ignore', category=RuntimeWarning, message='invalid value encountered in true_divide')

# --- Path and Imports (relative imports for standalone execution) ---
# Adjust sys.path if running this script directly and config/feature_processing
# are not in the Python path. For an integrated pipeline, main.py handles this.
import sys
current_dir = os.path.dirname(__file__)
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import config
from feature_processing import (
    load_vlm_annotations, transform_vlm_annotations_to_object_feature_matrices,
    consolidate_vlm_features_to_image_level, CATEGORICAL_MAPPINGS,
    FIXED_OBJECT_CATEGORY_NAMES, OBJECT_QUESTIONS, SCENE_QUESTIONS
)
from data_loader import load_nsd_stim_info, get_subject_fmri_data # Needed for common_nsd_ids

# Configure logging for this module
logger = logging.getLogger(__name__)

def calculate_model_rdm_numerical(feature_vector: np.ndarray) -> np.ndarray:
    """
    Calculates a model RDM for a numerical feature using Euclidean distance.
    NaNs are handled by pairwise deletion (pdist's default behavior).
    """
    # Ensure the feature vector is 2D for pdist (n_samples, n_features=1)
    feature_vector = feature_vector.reshape(-1, 1)
    
    # Filter out rows with NaN values for pairwise distance calculation
    valid_indices = ~np.isnan(feature_vector).flatten()
    clean_feature_vector = feature_vector[valid_indices]

    if clean_feature_vector.shape[0] < 2:
        logger.warning("Not enough valid data points for numerical RDM calculation.")
        return None # Not enough data for RDM

    # Calculate Euclidean distances
    model_rdm_condensed = pdist(clean_feature_vector, metric='euclidean')
    model_rdm_square = squareform(model_rdm_condensed)
    logger.debug(f"Numerical model RDM shape: {model_rdm_square.shape}")
    return model_rdm_square

def calculate_model_rdm_categorical(feature_vector: np.ndarray) -> np.ndarray:
    """
    Calculates a model RDM for a categorical feature using binary (Hamming-like) distance.
    Distance is 0 if categories are the same, 1 if different. NaNs are handled.
    """
    # Convert feature vector to a DataFrame to easily handle NaNs and re-align
    feature_series = pd.Series(feature_vector)
    
    # Filter out NaN values
    valid_indices = ~pd.isna(feature_series)
    clean_feature_series = feature_series[valid_indices]

    if clean_feature_series.empty or len(clean_feature_series) < 2:
        logger.warning("Not enough valid data points for categorical RDM calculation.")
        return None

    # Use a custom function for binary distance for categorical data
    # This ensures that non-matching categories result in a distance of 1, and matching 0.
    def binary_dissimilarity(u, v):
        return 0.0 if u == v else 1.0

    # pdist expects a 2D array, so reshape the series values
    clean_feature_array = clean_feature_series.values.reshape(-1, 1)

    # Calculate distances
    model_rdm_condensed = pdist(clean_feature_array, metric=binary_dissimilarity)
    model_rdm_square = squareform(model_rdm_condensed)
    logger.debug(f"Categorical model RDM shape: {model_rdm_square.shape}")
    return model_rdm_square, valid_indices.values # Return valid_indices to filter neural RDM

def compare_rdms(neural_rdm: np.ndarray, model_rdm: np.ndarray) -> float:
    """
    Compares two RDMs using Spearman's rank correlation.
    Assumes RDMs are square and symmetric. Only compares the upper triangle.
    Handles NaNs by ignoring them in the correlation calculation.
    """
    if neural_rdm is None or model_rdm is None:
        return np.nan

    # Extract upper triangles (excluding diagonal)
    upper_tri_neural = neural_rdm[np.triu_indices_from(neural_rdm, k=1)]
    upper_tri_model = model_rdm[np.triu_indices_from(model_rdm, k=1)]

    # Filter out NaNs from either RDM for correlation
    valid_mask = ~np.isnan(upper_tri_neural) & ~np.isnan(upper_tri_model)
    
    if np.sum(valid_mask) < 2: # Need at least two valid pairs for correlation
        logger.warning("Not enough valid RDM pairs for correlation calculation.")
        return np.nan

    correlation, _ = spearmanr(upper_tri_neural[valid_mask], upper_tri_model[valid_mask])
    return correlation

def plot_rsa_heatmap(results_df: pd.DataFrame, subject_id: int, save_path: str):
    """
    Generates and saves a heatmap of RSA correlation results.
    """
    logger.info(f"Generating RSA heatmap for subj{subject_id:02d}...")
    plt.figure(figsize=(16, 10)) # Adjust figure size as needed

    # Ensure all values are numeric for heatmap, fill NaNs for visualization
    plot_df = results_df.copy().astype(float)
    
    # Use a diverging colormap suitable for correlations (-1 to 1)
    sns.heatmap(plot_df, annot=True, cmap='coolwarm', fmt=".2f",
                linewidths=.5, linecolor='black', cbar_kws={'label': "Spearman's Rho Correlation"})
    
    plt.title(f"RSA Correlation Heatmap for Subject {subject_id:02d}", fontsize=16)
    plt.xlabel("VLM Feature / Object Group", fontsize=12)
    plt.ylabel("ROI", fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"RSA heatmap saved to: {save_path}")


def run_rsa_analysis(subject_id: int):
    """
    Performs RSA by comparing VLM feature model RDMs to neural RDMs for a given subject.
    """
    logger.info(f"--- Starting RSA Analysis for subj{subject_id:02d} ---")
    sub_str = f'subj{subject_id:02d}'

    # --- 1. Load Neural RDMs ---
    neural_rdms = {}
    for roi_name in config.ROI_GROUP_NAMES:
        rdm_path = os.path.join(config.RDM_OUTPUT_PATH, sub_str, f"{roi_name}_RDM.npy")
        if os.path.exists(rdm_path):
            neural_rdms[roi_name] = np.load(rdm_path, allow_pickle=True)
            logger.info(f"Loaded neural RDM for {roi_name}. Shape: {neural_rdms[roi_name].shape}")
        else:
            logger.warning(f"Neural RDM not found for {roi_name}. Skipping this ROI for RSA.")

    if not neural_rdms:
        logger.error("No neural RDMs loaded. Cannot perform RSA. Ensure RDMs are pre-calculated.")
        return

    # --- 2. Load and Process VLM Features ---
    logger.info("Loading and processing VLM features...")
    vlm_json_path = os.path.join(config.VLM_FEATURES_PATH, sub_str, f'{sub_str}_complete_features.json')
    vlm_json_data = load_vlm_annotations(vlm_json_path)
    if not vlm_json_data:
        logger.error(f"No VLM annotation data found for {sub_str}. Exiting.")
        return

    object_feature_matrices, vlm_nsd_ids, processed_vlm_data = \
        transform_vlm_annotations_to_object_feature_matrices(vlm_json_data,
                                                              selection_criterion=config.OBJECT_SELECTION_CRITERION)

    # Get sampled conditions from fMRI data to align VLM features
    nsda = NSDAccess(config.NSD_DATA_ROOT) # Initialize NSDAccess
    rdm_nsd_ids, _, _ = get_subject_fmri_data(subject_id, nsda, conditions_only=True)
    rdm_nsd_ids_0based = rdm_nsd_ids - 1 # Convert to 0-based for indexing

    common_nsd_ids = np.intersect1d(vlm_nsd_ids, rdm_nsd_ids_0based)
    logger.info(f"Found {len(common_nsd_ids)} common NSD IDs for RSA.")
    if len(common_nsd_ids) == 0:
        logger.warning("No common NSD IDs between VLM features and fMRI data. Skipping RSA.")
        return

    master_order = np.sort(common_nsd_ids)
    
    # Filter neural RDMs to common images
    filtered_neural_rdms = {}
    sorted_rdm_master_ids = np.sort(rdm_nsd_ids_0based)
    rdm_filter_indices = np.where(np.isin(sorted_rdm_master_ids, master_order))[0]

    for roi_name, rdm in neural_rdms.items():
        if rdm is not None:
            filtered_neural_rdms[roi_name] = rdm[np.ix_(rdm_filter_indices, rdm_filter_indices)]
            logger.debug(f"Filtered neural RDM for {roi_name} shape: {filtered_neural_rdms[roi_name].shape}")

    # --- 3. Generate Model RDMs and Compare ---
    rsa_results = defaultdict(dict) # roi_name -> feature_name -> correlation_score

    # Process Object-Level Features (Grouped)
    for object_group_name in config.OBJECT_GROUP_NAMES:
        original_categories_in_group = config.OBJECT_GROUPS.get(object_group_name, [])
        if not original_categories_in_group:
            logger.debug(f"No original categories defined for group '{object_group_name}'. Skipping.")
            continue

        for feature_name in OBJECT_QUESTIONS.keys():
            # Get aggregated feature values for the group
            # Note: process_object_level_features returns a numpy array for feature_values
            # and a boolean mask for valid_mask.
            feature_values_for_group, valid_mask_group, _ = \
                _get_aggregated_object_group_feature_values(
                    object_feature_matrices, feature_name, original_categories_in_group, master_order
                )
            
            if feature_values_for_group is None or not np.any(valid_mask_group):
                logger.debug(f"No valid data for object group '{object_group_name}' feature '{feature_name}'. Skipping model RDM.")
                continue

            # Filter feature_values_for_group to only include common_nsd_ids that have valid data
            # This is crucial for aligning the model RDM with the neural RDM
            filtered_feature_values = feature_values_for_group[valid_mask_group]
            
            # Create a mapping from original index to filtered index
            original_indices = np.where(valid_mask_group)[0]
            
            is_categorical = feature_name in CATEGORICAL_MAPPINGS

            if is_categorical:
                model_rdm, model_rdm_valid_indices = calculate_model_rdm_categorical(filtered_feature_values)
            else:
                model_rdm = calculate_model_rdm_numerical(filtered_feature_values)
                model_rdm_valid_indices = np.ones(len(filtered_feature_values), dtype=bool) # All valid if numerical
            
            if model_rdm is None:
                logger.warning(f"Could not create model RDM for group '{object_group_name}' feature '{feature_name}'.")
                continue

            # Align model RDM with neural RDMs by filtering the neural RDM based on the model RDM's valid indices
            # This means the neural RDM will be subsetted to only include images for which the model RDM has data.
            
            # This requires careful re-indexing. The model_rdm is based on `filtered_feature_values`,
            # which itself is a subset of `feature_values_for_group`.
            # The `model_rdm_valid_indices` from `calculate_model_rdm_categorical` (if used)
            # refers to indices *within* `filtered_feature_values`.

            # Let's simplify: the model RDM is built on `filtered_feature_values`.
            # We need to ensure the neural RDM is also subsetted to *exactly* those images.
            
            # The `master_order` defines the images for the `filtered_neural_rdms`.
            # We need to find which images in `master_order` correspond to `original_indices`.
            
            # Create a boolean mask for `master_order` based on `valid_mask_group`
            # This is the mask that was applied to `feature_values_for_group` to get `filtered_feature_values`.
            
            # The `model_rdm` is already square and corresponds to `filtered_feature_values`.
            # We need to create a sub-RDM from `filtered_neural_rdms` that matches these exact images.
            
            # The `valid_mask_group` is relative to `master_order`.
            neural_sub_indices = np.where(valid_mask_group)[0] # Indices within master_order
            
            if len(neural_sub_indices) < 2:
                logger.warning(f"Not enough common valid images for group '{object_group_name}' feature '{feature_name}' for RSA correlation. Skipping.")
                continue

            for roi_name, neural_rdm_filtered in filtered_neural_rdms.items():
                if neural_rdm_filtered.shape[0] != len(master_order):
                    logger.error(f"Mismatch in RDM dimensions for {roi_name}. Expected {len(master_order)}, got {neural_rdm_filtered.shape[0]}. Skipping.")
                    continue

                # Subset the neural RDM to match the images used for the model RDM
                # The neural_sub_indices are relative to the `master_order`
                sub_neural_rdm = neural_rdm_filtered[np.ix_(neural_sub_indices, neural_sub_indices)]
                
                if sub_neural_rdm.shape != model_rdm.shape:
                    logger.warning(f"Shape mismatch between neural sub-RDM ({sub_neural_rdm.shape}) and model RDM ({model_rdm.shape}) for {object_group_name} {feature_name} in {roi_name}. Skipping correlation.")
                    continue

                correlation = compare_rdms(sub_neural_rdm, model_rdm)
                rsa_results[roi_name][f"{object_group_name}_{feature_name}"] = correlation
                logger.info(f"RSA: {roi_name} | Group: {object_group_name} | Feature: {feature_name} | Corr: {correlation:.4f}")

    # Process Scene-Level Features
    for feature_name in SCENE_QUESTIONS.keys():
        scene_col_name = f'scene_{feature_name}'
        # This part of the code needs to correctly extract the scene feature values
        # from processed_vlm_data and align them with master_order.
        # The previous attempt to check `processed_vlm_data.keys()` for `scene_col_name` was incorrect,
        # as `processed_vlm_data` is a dictionary of dictionaries, not a DataFrame.
        # We need to re-consolidate the image_level_feature_df to get the scene features.

        # Re-consolidate image_level_feature_df for the common_nsd_ids (master_order)
        # This ensures scene features are correctly extracted and aligned.
        image_level_feature_df_filtered = consolidate_vlm_features_to_image_level(
            object_feature_matrices, master_order, processed_vlm_data
        )
        
        # Now, extract the specific scene feature column
        if scene_col_name not in image_level_feature_df_filtered.columns:
            logger.warning(f"Scene feature column '{scene_col_name}' not found in consolidated image-level features. Skipping model RDM.")
            continue
            
        feature_values = image_level_feature_df_filtered.reindex(master_order)[scene_col_name].values


        if feature_values is None or np.all(np.isnan(feature_values)):
            logger.debug(f"No valid data for scene feature '{feature_name}'. Skipping model RDM.")
            continue
        
        is_categorical = feature_name in CATEGORICAL_MAPPINGS

        if is_categorical:
            model_rdm, model_rdm_valid_indices = calculate_model_rdm_categorical(feature_values)
        else:
            model_rdm = calculate_model_rdm_numerical(feature_values)
            model_rdm_valid_indices = np.ones(len(feature_values), dtype=bool) # All valid if numerical
        
        if model_rdm is None:
            logger.warning(f"Could not create model RDM for scene feature '{feature_name}'.")
            continue

        # Subset neural RDM based on valid indices for the model RDM
        neural_sub_indices = np.where(model_rdm_valid_indices)[0]
        
        if len(neural_sub_indices) < 2:
            logger.warning(f"Not enough common valid images for scene feature '{feature_name}' for RSA correlation. Skipping.")
            continue

        for roi_name, neural_rdm_filtered in filtered_neural_rdms.items():
            if neural_rdm_filtered.shape[0] != len(master_order):
                logger.error(f"Mismatch in RDM dimensions for {roi_name}. Expected {len(master_order)}, got {neural_rdm_filtered.shape[0]}. Skipping.")
                continue

            sub_neural_rdm = neural_rdm_filtered[np.ix_(neural_sub_indices, neural_sub_indices)]

            if sub_neural_rdm.shape != model_rdm.shape:
                logger.warning(f"Shape mismatch between neural sub-RDM ({sub_neural_rdm.shape}) and model RDM ({model_rdm.shape}) for scene feature {feature_name} in {roi_name}. Skipping correlation.")
                continue

            correlation = compare_rdms(sub_neural_rdm, model_rdm)
            rsa_results[roi_name][f"scene_{feature_name}"] = correlation
            logger.info(f"RSA: {roi_name} | Scene Feature: {feature_name} | Corr: {correlation:.4f}")

    # --- 4. Report Results ---
    logger.info("\n--- RSA Results Summary ---")
    results_df = pd.DataFrame.from_dict(rsa_results, orient='index')
    logger.info(f"\n{results_df.to_string()}")

    # Save results to a CSV file
    output_dir = os.path.join(config.RDM_OUTPUT_PATH, sub_str)
    os.makedirs(output_dir, exist_ok=True)
    results_file = os.path.join(output_dir, f"{sub_str}_rsa_results.csv")
    results_df.to_csv(results_file)
    logger.info(f"RSA results saved to: {results_file}")

    # Generate and save heatmap
    heatmap_file = os.path.join(output_dir, f"{sub_str}_rsa_heatmap.png")
    plot_rsa_heatmap(results_df, subject_id, heatmap_file)

    logger.info(f"--- RSA Analysis for subj{subject_id:02d} Finished ---")

# Helper function to get aggregated object group features (copied from dim_reduction_and_viz)
def _get_aggregated_object_group_feature_values(object_feature_matrices: dict, feature_name: str, 
                                 object_categories_list: list, sampled_conditions: np.ndarray):
    """
    Processes object-level features by aggregating values for a list of categories
    (an object group) across images. This is a helper function for RSA.
    """
    if feature_name not in object_feature_matrices:
        logger.error(f"Feature '{feature_name}' not found in object feature matrices.")
        return None, None, None
    
    feature_matrix = object_feature_matrices[feature_name]
    
    group_feature_values_aligned = np.full(len(sampled_conditions), np.nan, dtype=object) 
    group_categorical_labels = None # Not used for RSA, but kept for consistency with original signature

    is_categorical = feature_name in CATEGORICAL_MAPPINGS

    if is_categorical:
        temp_df_categorical = pd.DataFrame(index=sampled_conditions)
        for cat_name in object_categories_list:
            if cat_name in feature_matrix.index:
                temp_df_categorical[cat_name] = feature_matrix.loc[cat_name].reindex(sampled_conditions)
            else:
                logger.debug(f"Category '{cat_name}' not found in feature matrix for feature '{feature_name}'.")
        
        group_feature_values_series = temp_df_categorical.apply(lambda row: row.dropna().iloc[0] if not row.dropna().empty else np.nan, axis=1)
        group_feature_values_aligned = group_feature_values_series.values

    else: # Numerical feature
        temp_df = pd.DataFrame(index=sampled_conditions)
        for cat_name in object_categories_list:
            if cat_name in feature_matrix.index:
                temp_df[cat_name] = feature_matrix.loc[cat_name].reindex(sampled_conditions)
            else:
                logger.debug(f"Category '{cat_name}' not found in feature matrix for feature '{feature_name}'.")
        
        group_feature_values_aligned = temp_df.mean(axis=1, skipna=True).values

    valid_mask = ~pd.isna(group_feature_values_aligned)
    
    return group_feature_values_aligned, valid_mask, group_categorical_labels


if __name__ == '__main__':
    # Example usage:
    logging.basicConfig(level=config.LOG_LEVEL, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # You can change the subject ID here
    target_subject = 2 
    run_rsa_analysis(target_subject)
