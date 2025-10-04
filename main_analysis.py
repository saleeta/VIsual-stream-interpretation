# main_analysis.py

import os
import argparse
import logging
import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
import re 
# --- Project-specific Imports ---
import config
from data_loader import load_nsd_stim_info
from feature_processing import (
    VLM_FEATURES, OBJECT_QUESTIONS, SCENE_QUESTIONS, FIXED_OBJECT_CATEGORIES,  CATEGORICAL_MAPPINGS,
    transform_vlm_annotations_to_object_feature_matrices,
    consolidate_vlm_features_to_image_level,
    load_vlm_annotations
)
from dim_reduction_and_viz import (
    perform_mds, 
    perform_tsne,
    process_object_level_features,
    process_scene_level_features,
    find_best_clustering_combinations,
    create_color_coded_visualization
)


def main(subject_id: int, roi_name: str):
    """
    Main function to run the analysis pipeline for a single subject and ROI.
    
    Args:
        subject_id (int): The ID of the subject to analyze (e.g., 1).
        roi_name (str): The name of the ROI to analyze (e.g., 'Ventral_Stream_Processing').
    """
    # --- Logging Configuration (Moved inside main function) ---
    log_file_path = os.path.join(config.PROJ_DIR, 'logs', 'viz', f"analysis_{subject_id}_{roi_name}.log")
    os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
    
    logger = logging.getLogger(__name__)
    logger.setLevel(getattr(logging, config.LOG_LEVEL.upper()))
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    if logger.hasHandlers():
        logger.handlers.clear()
        
    file_handler = logging.FileHandler(log_file_path, mode='w')
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    
    logger.info("--- Starting main analysis runner script ---")
    logger.info(f"Analyzing Subject: {subject_id}, ROI: {roi_name}")
    
    config.SUBJECT_ID = subject_id
    config.ROI_NAME = roi_name

    # --- Step 1: Load ROI RDM and Sampled Conditions ---
    rdm_path = os.path.join(config.RDM_OUTPUT_PATH, f"subj{subject_id:02d}", f"{roi_name}_RDM.npy")
    if not os.path.exists(rdm_path):
        logger.error(f"RDM file not found for ROI '{roi_name}' at {rdm_path}. Exiting.")
        return
    
    try:
        roi_rdm = np.load(rdm_path)
        if roi_rdm.ndim == 1:
            roi_rdm = squareform(roi_rdm)
        logger.info(f"Loaded RDM for '{roi_name}' with shape {roi_rdm.shape}")
    except Exception as e:
        logger.error(f"Error loading RDM file: {e}. Exiting.")
        return

    # NEW: Load the sampled conditions to align the VLM features
    sample_file_path = os.path.join(config.CORE_DIR, 'samples', f"subj{subject_id:02d}", 'sample.npy')
    if not os.path.exists(sample_file_path):
        logger.error(f"Sample file not found at {sample_file_path}. Please run gen_sample_files.py first. Exiting.")
        return
    sampled_nsd_ids = np.load(sample_file_path)
    logger.info(f"Loaded {len(sampled_nsd_ids)} sampled NSD IDs.")
    
    # --- Step 2: Load and Process VLM Features ---
    vlm_annotations_path = os.path.join(config.VLM_FEATURES_PATH, f"subj{subject_id:02d}", f"subj{subject_id:02d}_nsd_features_full.json")
    if not os.path.exists(vlm_annotations_path):
        logger.error(f"VLM features file not found at {vlm_annotations_path}. Exiting.")
        return
    vlm_annotations = load_vlm_annotations(vlm_annotations_path)
    
    # Pass the list of sampled IDs to the processing function to align the data
    object_feature_matrices, _, processed_images_data = \
        transform_vlm_annotations_to_object_feature_matrices(vlm_annotations, sampled_nsd_ids=sampled_nsd_ids)

    image_level_feature_df = consolidate_vlm_features_to_image_level(
        object_feature_matrices, sampled_nsd_ids, processed_images_data
    )
    logger.info("VLM features loaded and consolidated.")


    # --- Step 3: Dimensionality Reduction ---
    mds_path = os.path.join('/work/zul2s/output/roi_analyses', f"subj{subject_id:02d}", 'embeddings', 'mds', f"{roi_name}_mds_embedding.npy")
    tsne_path = os.path.join('/work/zul2s/output/roi_analyses', f"subj{subject_id:02d}", 'embeddings', 'tsne', f"{roi_name}_tsne_embedding.npy")
    os.makedirs(os.path.dirname(mds_path), exist_ok=True)
    os.makedirs(os.path.dirname(tsne_path), exist_ok=True)

    mds_embedding = None
    tsne_embedding = None

    if os.path.exists(mds_path) and os.path.exists(tsne_path):
        logger.info("Pre-computed MDS and t-SNE embeddings found. Loading files...")
        try:
            mds_embedding = np.load(mds_path)
            tsne_embedding = np.load(tsne_path)
            logger.info("Embeddings loaded successfully.")
        except Exception as e:
            logger.warning(f"Error loading embedding files: {e}. Re-calculating.")
    
    if mds_embedding is None or tsne_embedding is None:
        logger.info("Embeddings not found or failed to load. Calculating now...")
        mds_embedding = perform_mds(roi_rdm, n_components=2)
        if mds_embedding is None:
            logger.error("MDS failed. Cannot proceed with analysis.")
            return
        np.save(mds_path, mds_embedding)
        logger.info(f"MDS embedding saved to: {mds_path}")

        tsne_embedding = perform_tsne(roi_rdm, n_components=2, init_embedding=mds_embedding)
        if tsne_embedding is None:
            logger.error("t-SNE failed. Cannot proceed with analysis.")
            return
        np.save(tsne_path, tsne_embedding)
        logger.info(f"t-SNE embedding saved to: {tsne_path}")

    # --- Step 4: Analyze and Save for Each Feature ---
    analysis_output_dir = os.path.join(config.CORE_DIR, 'viz_and_clusters', f"subj{subject_id:02d}", roi_name)
    os.makedirs(analysis_output_dir, exist_ok=True)
    
    for feature_name in VLM_FEATURES:
        logger.info(f"\n--- Analyzing feature: '{feature_name}' ---")
        
        feature_values = None
        is_categorical = feature_name in SCENE_QUESTIONS or feature_name in OBJECT_QUESTIONS
        categorical_map = None

        if feature_name in SCENE_QUESTIONS:
            feature_values = process_scene_level_features(image_level_feature_df, feature_name, sampled_nsd_ids)
            categorical_map = {v: k for k, v in CATEGORICAL_MAPPINGS.get(feature_name, {}).items()}
        elif feature_name in OBJECT_QUESTIONS:
            all_object_categories = list(FIXED_OBJECT_CATEGORIES.values())
            feature_values, _, categorical_map = process_object_level_features(
                object_feature_matrices, feature_name, all_object_categories, sampled_nsd_ids
            )
        
        if feature_values is None:
            logger.warning(f"Feature '{feature_name}' not found or could not be processed. Skipping.")
            continue
            
        feature_series = pd.Series(feature_values, index=sampled_nsd_ids, name=feature_name)
        
        # Filter data for consistent plotting and clustering
        valid_mask = feature_series.notna()
        clean_embedding = tsne_embedding[valid_mask]
        clean_feature_series = feature_series[valid_mask]
        
        # Find best clustering combinations for categorical features
        if is_categorical:
            top_combinations = find_best_clustering_combinations(clean_embedding, clean_feature_series)
            
            reverse_map = {}
            if feature_name in CATEGORICAL_MAPPINGS:
                reverse_map = {v: k for k, v in CATEGORICAL_MAPPINGS[feature_name].items()}

            report_path = os.path.join(analysis_output_dir, f"{feature_name}_cluster_combinations.txt")
            try:
                with open(report_path, 'w') as f:
                    f.write(f"Top Clustering Combinations for Feature: '{feature_name}'\n")
                    f.write("="*50 + "\n\n")
                    
                    if top_combinations:
                        for combo_report in top_combinations:
                            # --- CORRECTED LOGIC ---
                            # Split the report into the combination part and the scores part
                            report_lines = combo_report.split('\n')
                            combo_line = report_lines[0] # e.g., "#1: Best Combination: (2) vs (1 + 3)"
                            scores_part = "\n".join(report_lines[1:]) # The rest of the report

                            translated_combo_line = combo_line
                            if reverse_map:
                                # Only translate the labels in the first line
                                for num, name in reverse_map.items():
                                    translated_combo_line = re.sub(f"\\b{num}\\b", name, translated_combo_line)
                            
                            # Recombine the translated first line with the original scores
                            final_report = translated_combo_line + "\n" + scores_part
                            
                            f.write(final_report + "\n\n")
                    else:
                        f.write("No meaningful combinations could be found.\n")
                        
                logger.info(f"Combination analysis report saved to: {report_path}")
            except Exception as e:
                logger.error(f"Failed to save report to {report_path}: {e}")

        logger.info(f"--- Analysis for '{feature_name}' complete ---")
        
    logger.info("--- All analyses for this ROI finished ---")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run full analysis for a single subject and ROI.")
    parser.add_argument("subject_id", type=int, help="The subject ID (e.g., 1).")
    parser.add_argument("roi_name", type=str, help="The name of the ROI (for naming purposes).")
    
    args = parser.parse_args()
    
    main(args.subject_id, args.roi_name)