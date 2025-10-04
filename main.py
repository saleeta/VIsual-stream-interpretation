# main.py

import os
import sys
import logging
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
import warnings
import re
import matplotlib.pyplot as plt

# Suppress warnings
warnings.filterwarnings('ignore')

# --- Path and Imports ---
nsd_parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
nsd_access_path = os.path.join(nsd_parent_dir, 'nsd_access')
if nsd_access_path not in sys.path:
    sys.path.insert(0, nsd_access_path)
from nsd_access import NSDAccess

import config
from data_loader import load_nsd_stim_info, get_subject_fmri_data
from feature_processing import (
    load_vlm_annotations, transform_vlm_annotations_to_object_feature_matrices,
    consolidate_vlm_features_to_image_level, SCENE_QUESTIONS, CATEGORICAL_MAPPINGS,
    FIXED_OBJECT_CATEGORY_NAMES, OBJECT_QUESTIONS, VLM_FEATURES
)
from dim_reduction_and_viz import (
    perform_mds,
    perform_tsne,
    create_color_coded_visualization,
    calculate_embedding_silhouette_score,
    run_constrained_cluster_analysis,
    process_object_level_features,
    process_scene_level_features,
    find_best_clustering_combinations
)
from rsa_analysis import calculate_roi_rdms_for_subject

def create_scene_level_dataframe(vlm_annotations: list, sampled_nsd_ids: np.ndarray):
    """
    Creates scene-level DataFrame by processing all images in a 
    single loop and using the correct 'nsd_idx' key.
    """
    logger = logging.getLogger(__name__)
    logger.info("Creating scene-level DataFrame from VLM annotations...")
    
    scene_data = []
    valid_nsd_ids = []
    
    # Create a mapping for quick lookup of VLM data by 'nsd_idx'
    nsd_to_vlm = {img['nsd_idx']: img for img in vlm_annotations if isinstance(img, dict) and 'nsd_idx' in img}
    
    # Single loop over all sampled images provided from the fMRI data
    for nsd_id in sampled_nsd_ids:
        if nsd_id not in nsd_to_vlm:
            continue
            
        image_data = nsd_to_vlm[nsd_id]
        scene_features = None

        # Check for scene features in common locations within the JSON structure
        if 'scene_features' in image_data:
            scene_features = image_data['scene_features']
        elif 'scene_level_features' in image_data:
            scene_features = image_data['scene_level_features']
        else:
            # Fallback: check if scene features are at the top level of the image data
            scene_features = {key: image_data[key] for key in SCENE_QUESTIONS.keys() if key in image_data}

        # If any scene features were found for this image, process them
        if scene_features:
            scene_row = {f'scene_{name}': scene_features.get(name) for name in SCENE_QUESTIONS.keys()}
            scene_data.append(scene_row)
            valid_nsd_ids.append(nsd_id)
    
    if not scene_data:
        logger.warning("No scene features were found for any of the sampled images.")
        return None, None
    
    # Convert the collected data to a DataFrame, indexed by the NSD ID
    scene_df = pd.DataFrame(scene_data, index=valid_nsd_ids)
    logger.info(f"Created scene DataFrame for {len(valid_nsd_ids)} images with {len(scene_df.columns)} scene features.")
    
    return scene_df, np.array(valid_nsd_ids)

def enhanced_combination_analysis(embedding, feature_series, feature_name, output_path, roi_name=None, subject_id=None, saliency_method=None, image_path=None):
    """
    Enhanced combination analysis with detailed metrics including data ratios and scores.
    """
    logger = logging.getLogger(__name__)
    
    try:
        # Get the best clustering combinations - pass all parameters for centralized output
        top_combinations = find_best_clustering_combinations(embedding, feature_series, feature_name, 
                                                             output_dir=None, roi_name=roi_name, subject_id=subject_id, saliency_method=saliency_method, image_path=image_path)
        
        if not top_combinations:
            logger.warning(f"No meaningful combinations found for {feature_name}")
            return "No meaningful combinations could be found.\n"
        
        enhanced_report = f"Enhanced Clustering Analysis for Feature: '{feature_name}'\n"
        enhanced_report += "="*70 + "\n\n"
        
        # Calculate overall feature statistics
        total_samples = len(feature_series)
        valid_samples = feature_series.notna().sum()
        unique_values = feature_series.nunique()
        
        enhanced_report += f"FEATURE OVERVIEW:\n"
        enhanced_report += f"- Total samples: {total_samples}\n"
        enhanced_report += f"- Valid samples: {valid_samples} ({valid_samples/total_samples*100:.1f}%)\n"
        enhanced_report += f"- Unique values: {unique_values}\n"
        enhanced_report += f"- Feature type: {'Categorical' if feature_name in CATEGORICAL_MAPPINGS else 'Continuous'}\n\n"
        
        # Add value distribution
        if feature_name in CATEGORICAL_MAPPINGS:
            value_counts = feature_series.value_counts()
            enhanced_report += f"VALUE DISTRIBUTION:\n"
            for value, count in value_counts.items():
                enhanced_report += f"- {value}: {count} samples ({count/valid_samples*100:.1f}%)\n"
            enhanced_report += "\n"
        
        enhanced_report += f"TOP CLUSTERING COMBINATIONS:\n"
        enhanced_report += "-"*50 + "\n\n"
        
        for i, combo_report in enumerate(top_combinations[:5], 1):  # Top 5 combinations
            enhanced_report += f"RANK {i}:\n"
            enhanced_report += combo_report + "\n"
            enhanced_report += "-"*40 + "\n\n"
        
        return enhanced_report
        
    except Exception as e:
        logger.error(f"Enhanced combination analysis failed for {feature_name}: {e}")
        return f"Analysis failed for {feature_name}: {str(e)}\n"

def setup_logging(subject_id, roi_name):
    """Sets up logging for a specific subject and ROI job."""
    log_file_path = os.path.join(config.PROJ_DIR, 'logs', f"pipeline_subj{subject_id}_{roi_name.replace('(', '_').replace(')', '')}.log")
    os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
    
    logger = logging.getLogger()
    if logger.hasHandlers():
        logger.handlers.clear()

    logging.basicConfig(level=config.LOG_LEVEL.upper(), format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(log_file_path, mode='w'), logging.StreamHandler()])
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    return logging.getLogger(__name__)

def main(target_subject_id, roi_name):
    """
    Main function to run the analysis pipeline for a SINGLE subject and ROI.
    """
    logger = setup_logging(target_subject_id, roi_name)
    logger.info(f"--- Starting Analysis for Subject: {target_subject_id}, ROI: {roi_name} ---")

    SALIENCY_CRITERIA_TO_RUN = ['vlm_importance', 'highest_saliency_score', 'largest_area', 'closest_to_center']
    RUN_SCENE_PLOTS = True
    RUN_OBJECT_PLOTS = True
    RUN_PLOTS_AND_CLUSTERING = True
    RUN_COMBINATION_ANALYSIS = True
    
    PLOT_CONFIG = {
        'figsize': (10, 8), 'dpi': 300, 'format': 'png', 'bbox_inches': 'tight',
        'pad_inches': 0.1, 'font_size': 12, 'title_size': 14,
        'label_size': 11, 'legend_size': 10
    }

    nsda = NSDAccess(config.NSD_DATA_ROOT)
    stim_info = load_nsd_stim_info()
    sub_str = f'subj{target_subject_id:02d}'
    
    calculate_roi_rdms_for_subject(target_subject_id, nsda, stim_info, target_roi_name=roi_name)
    rdm_nsd_ids, _, _ = get_subject_fmri_data(target_subject_id, nsda, roi_name=None, conditions_only=True)
    rdm_nsd_ids_0based = rdm_nsd_ids - 1

    vlm_json_path = os.path.join(config.VLM_FEATURES_PATH, sub_str, f'{sub_str}_complete_features.json')
    vlm_json_data = load_vlm_annotations(vlm_json_path)
    if not vlm_json_data:
        logger.error(f"No VLM data for {sub_str}. Exiting.")
        return

    logger.info(f"\n--- Analyzing ROI: {roi_name} for {sub_str} ---")
    try:
        rdm_path = os.path.join(config.RDM_OUTPUT_PATH, sub_str, f"{roi_name}_RDM.npy")
        if not os.path.exists(rdm_path):
            logger.warning(f"RDM file not found for ROI '{roi_name}', skipping.")
            return
        full_rdm = np.load(rdm_path, allow_pickle=True)

        mds_file_path = os.path.join(config.RDM_OUTPUT_PATH, sub_str, "embeddings", "mds", f"{roi_name}_mds_embedding.npy")
        tsne_file_path = os.path.join(config.RDM_OUTPUT_PATH, sub_str, "embeddings", "tsne", f"{roi_name}_tsne_embedding.npy")
        os.makedirs(os.path.dirname(mds_file_path), exist_ok=True)
        os.makedirs(os.path.dirname(tsne_file_path), exist_ok=True)

        mds_embedding = np.load(mds_file_path) if os.path.exists(mds_file_path) else perform_mds(full_rdm)
        tsne_embedding = np.load(tsne_file_path) if os.path.exists(tsne_file_path) else perform_tsne(full_rdm, init_embedding=mds_embedding)
        
        if mds_embedding is None or tsne_embedding is None:
            logger.warning(f"Could not get embeddings for ROI '{roi_name}'. Skipping.")
            return
        np.save(mds_file_path, mds_embedding)
        np.save(tsne_file_path, tsne_embedding)

        # --- SCENE-LEVEL ANALYSES ---
        scene_df = None
        if RUN_SCENE_PLOTS:
            logger.info(f"--- Processing Scene-Level Features ---")
            scene_df, scene_nsd_ids = create_scene_level_dataframe(vlm_json_data, rdm_nsd_ids_0based)
            
            if scene_df is not None and len(scene_nsd_ids) > 0:
                scene_rdm_indices = np.where(np.isin(rdm_nsd_ids_0based, scene_nsd_ids))[0]
                scene_mds_embedding = mds_embedding[scene_rdm_indices]
                scene_tsne_embedding = tsne_embedding[scene_rdm_indices]
                
                plt.rcParams.update({
                    'figure.figsize': PLOT_CONFIG['figsize'], 'figure.dpi': PLOT_CONFIG['dpi'],
                    'font.size': PLOT_CONFIG['font_size'], 'axes.titlesize': PLOT_CONFIG['title_size'],
                    'axes.labelsize': PLOT_CONFIG['label_size'], 'legend.fontsize': PLOT_CONFIG['legend_size']
                })

        if RUN_SCENE_PLOTS and RUN_PLOTS_AND_CLUSTERING and scene_df is not None:
            logger.info(f"--- Running Scene Plots & Clustering for ROI: {roi_name} ---")
            scene_output_base_dir = os.path.join(config.RDM_OUTPUT_PATH, sub_str, "scene_plots", roi_name)
            mds_scene_plot_dir = os.path.join(scene_output_base_dir, "mds")
            tsne_scene_plot_dir = os.path.join(scene_output_base_dir, "tsne")
            os.makedirs(mds_scene_plot_dir, exist_ok=True)
            os.makedirs(tsne_scene_plot_dir, exist_ok=True)
            
            for feature_name in SCENE_QUESTIONS.keys():
                scene_feature_col = f'scene_{feature_name}'
                if scene_feature_col not in scene_df.columns or scene_df[scene_feature_col].isna().all():
                    continue
                
                feature_values_str = scene_df[scene_feature_col]
                is_categorical = feature_name in CATEGORICAL_MAPPINGS
                
                feature_values_for_plot = feature_values_str.values
                mapping_for_plot = None

                if is_categorical:
                    int_to_str_map = CATEGORICAL_MAPPINGS.get(feature_name, {})
                    str_to_int_map = {v: k for k, v in int_to_str_map.items()}
                    feature_values_for_plot = feature_values_str.map(str_to_int_map).values
                    mapping_for_plot = int_to_str_map

                mds_save_path = os.path.join(mds_scene_plot_dir, f"{feature_name}.{PLOT_CONFIG['format']}")
                tsne_save_path = os.path.join(tsne_scene_plot_dir, f"{feature_name}.{PLOT_CONFIG['format']}")
                
                try:
                    create_color_coded_visualization(scene_mds_embedding, feature_values_for_plot, feature_name, 
                        f"MDS of {roi_name} | Scene: {feature_name}", mds_save_path, 
                        is_categorical=is_categorical, categorical_mapping=mapping_for_plot)
                    logger.info(f"Successfully saved scene MDS plot: {mds_save_path}")
                except Exception as e:
                    logger.error(f"Failed to create scene MDS plot for {feature_name}: {e}")
                    
                try:
                    create_color_coded_visualization(scene_tsne_embedding, feature_values_for_plot, feature_name, 
                        f"t-SNE of {roi_name} | Scene: {feature_name}", tsne_save_path, 
                        is_categorical=is_categorical, categorical_mapping=mapping_for_plot)
                    logger.info(f"Successfully saved scene t-SNE plot: {tsne_save_path}")
                except Exception as e:
                    logger.error(f"Failed to create scene t-SNE plot for {feature_name}: {e}")

        if RUN_SCENE_PLOTS and RUN_COMBINATION_ANALYSIS and scene_df is not None:
            logger.info(f"--- Running Enhanced Scene Combination Analysis for ROI: {roi_name} ---")
            for feature_name in SCENE_QUESTIONS.keys():
                scene_feature_col = f'scene_{feature_name}'
                if scene_feature_col not in scene_df.columns or scene_df[scene_feature_col].isna().all():
                    continue
                
                feature_series = scene_df[scene_feature_col]
                valid_mask = feature_series.notna()
                if not np.any(valid_mask): continue

                is_categorical = feature_name in CATEGORICAL_MAPPINGS
                if is_categorical:
                    int_to_str_map = CATEGORICAL_MAPPINGS.get(feature_name, {})
                    str_to_int_map = {v: k for k, v in int_to_str_map.items()}
                    feature_series = feature_series.map(str_to_int_map)

                # --- MODIFICATION: Loop over both embeddings for analysis ---
                for emb_type, embedding in [('tsne', scene_tsne_embedding), ('mds', scene_mds_embedding)]:
                    clean_embedding = embedding[valid_mask]
                    clean_feature_series = feature_series[valid_mask]
                    
                    image_save_path = os.path.join(config.RDM_OUTPUT_PATH, sub_str, "scene_plots", roi_name, emb_type, f"{feature_name}.{PLOT_CONFIG['format']}")
                    saliency_method_str = f"scene_level_{emb_type}"

                    try:
                        enhanced_combination_analysis(
                            clean_embedding, clean_feature_series, feature_name, None,
                            roi_name=roi_name, subject_id=sub_str, saliency_method=saliency_method_str,
                            image_path=image_save_path
                        )
                    except Exception as e:
                        logger.error(f"Failed to run enhanced combination analysis for {feature_name} on {emb_type} embedding: {e}")

        # --- OBJECT-LEVEL ANALYSES ---
        if RUN_OBJECT_PLOTS:
            for criterion in SALIENCY_CRITERIA_TO_RUN:
                logger.info(f"\n--- Running Object Analysis for Saliency Criterion: '{criterion}' ---")
                
                obj_matrices, obj_nsd_ids, _ = transform_vlm_annotations_to_object_feature_matrices(vlm_json_data, rdm_nsd_ids_0based, criterion)
                
                if not obj_matrices or len(obj_nsd_ids) == 0:
                    logger.warning(f"No object data found for criterion '{criterion}'. Skipping.")
                    continue

                obj_rdm_indices = np.where(np.isin(rdm_nsd_ids_0based, obj_nsd_ids))[0]
                obj_mds_embedding = mds_embedding[obj_rdm_indices]
                obj_tsne_embedding = tsne_embedding[obj_rdm_indices]
                
                plt.rcParams.update({
                    'figure.figsize': PLOT_CONFIG['figsize'], 'figure.dpi': PLOT_CONFIG['dpi'],
                    'font.size': PLOT_CONFIG['font_size'], 'axes.titlesize': PLOT_CONFIG['title_size'],
                    'axes.labelsize': PLOT_CONFIG['label_size'], 'legend.fontsize': PLOT_CONFIG['legend_size']
                })
                
                if RUN_PLOTS_AND_CLUSTERING:
                    obj_output_base_dir = os.path.join(config.RDM_OUTPUT_PATH, sub_str, "object_plots", roi_name, criterion)
                    for feature_name in OBJECT_QUESTIONS.keys():
                        feature_values, _, mapping = process_object_level_features(obj_matrices, feature_name, list(FIXED_OBJECT_CATEGORY_NAMES), obj_nsd_ids)
                        if feature_values is None or pd.isna(feature_values).all(): continue
                        
                        is_categorical = feature_name in CATEGORICAL_MAPPINGS
                        mds_dir = os.path.join(obj_output_base_dir, "mds")
                        tsne_dir = os.path.join(obj_output_base_dir, "tsne")
                        os.makedirs(mds_dir, exist_ok=True)
                        os.makedirs(tsne_dir, exist_ok=True)
                        mds_plot_path = os.path.join(mds_dir, f"{feature_name}.{PLOT_CONFIG['format']}")
                        tsne_plot_path = os.path.join(tsne_dir, f"{feature_name}.{PLOT_CONFIG['format']}")

                        try:
                            create_color_coded_visualization(obj_mds_embedding, feature_values, feature_name, 
                                f"MDS of {roi_name} | Object: {feature_name} ({criterion})", mds_plot_path, 
                                is_categorical=is_categorical, categorical_mapping=mapping)
                        except Exception as e:
                            logger.error(f"Failed to create MDS plot for {feature_name}: {e}")
                            
                        try:
                            create_color_coded_visualization(obj_tsne_embedding, feature_values, feature_name, 
                                f"t-SNE of {roi_name} | Object: {feature_name} ({criterion})", tsne_plot_path, 
                                is_categorical=is_categorical, categorical_mapping=mapping)
                        except Exception as e:
                            logger.error(f"Failed to create t-SNE plot for {feature_name}: {e}")

                if RUN_COMBINATION_ANALYSIS:
                    # Skip numerical features - these are handled by main_numerical_plots.py
                    numerical_features = {'weight_grams', 'speed_mps', 'depth_meters', 'estimated_bbox_area_meters_squared'}
                    
                    for feature_name in OBJECT_QUESTIONS.keys():
                        if feature_name in numerical_features:
                            logger.info(f"Skipping numerical feature '{feature_name}' - handled by main_numerical_plots.py")
                            continue
                        
                        feature_values, _, _ = process_object_level_features(obj_matrices, feature_name, list(FIXED_OBJECT_CATEGORY_NAMES), obj_nsd_ids)
                        if feature_values is None or pd.isna(feature_values).all(): continue
                        
                        feature_series = pd.Series(feature_values, index=obj_nsd_ids)
                        valid_mask = feature_series.notna()
                        if not np.any(valid_mask): continue

                        # --- MODIFICATION: Loop over both embeddings for analysis ---
                        for emb_type, embedding in [('tsne', obj_tsne_embedding), ('mds', obj_mds_embedding)]:
                            clean_embedding = embedding[valid_mask]
                            clean_feature_series = feature_series[valid_mask]
                            
                            image_save_path = os.path.join(config.RDM_OUTPUT_PATH, sub_str, "object_plots", roi_name, criterion, emb_type, f"{feature_name}.{PLOT_CONFIG['format']}")
                            saliency_method_str = f"{criterion}_{emb_type}"

                            try:
                                enhanced_combination_analysis(
                                    clean_embedding, clean_feature_series, feature_name, None,
                                    roi_name=roi_name, subject_id=sub_str, saliency_method=saliency_method_str,
                                    image_path=image_save_path
                                )
                            except Exception as e:
                                logger.error(f"Failed to run enhanced combination analysis for {feature_name} on {emb_type} embedding: {e}")

    except Exception as e:
        logger.error(f"An unhandled error occurred for ROI {roi_name}: {e}", exc_info=True)

    logger.info("\n--- Pipeline Finished for this ROI ---")

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("Usage: python main.py <subject_id> <roi_name>")
        sys.exit(1)
    
    subject_id_arg = int(sys.argv[1])
    roi_name_arg = sys.argv[2]
    
    main(subject_id_arg, roi_name_arg)
