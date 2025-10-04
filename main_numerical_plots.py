# main_numerical_plots.py - Enhanced for Scene and Object-level Numerical Features

import os
import argparse
import logging
import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for server environments

# --- Project-specific Imports ---
import config
from data_loader import load_nsd_stim_info
from feature_processing import (
    OBJECT_QUESTIONS, SCENE_QUESTIONS, FIXED_OBJECT_CATEGORIES,
    transform_vlm_annotations_to_object_feature_matrices,
    consolidate_vlm_features_to_image_level,
    load_vlm_annotations
)
from dim_reduction_and_viz import (
    perform_mds,
    perform_tsne,
    create_color_coded_visualization,
    process_object_level_features,
    calculate_intra_inter_class_distance,
    # --- NEW: Import silhouette_score ---
    silhouette_score
)

# --- Logging Configuration ---
LOG_FILE = os.path.join(config.PROJ_DIR, 'logs', 'numerical_plots.log')
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
logging.basicConfig(
    level=getattr(logging, 'INFO'),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE, mode='w'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# --- Configuration for Standardized Thesis Plots ---
PLOT_CONFIG = {
    'figsize': (10, 8), 'dpi': 300, 'format': 'png', 'bbox_inches': 'tight',
    'pad_inches': 0.1, 'font_size': 12, 'title_size': 14,
    'label_size': 11, 'legend_size': 10
}

plt.rcParams.update({
    'font.size': PLOT_CONFIG['font_size'], 'axes.titlesize': PLOT_CONFIG['title_size'],
    'axes.labelsize': PLOT_CONFIG['label_size'], 'legend.fontsize': PLOT_CONFIG['legend_size'],
    'figure.dpi': PLOT_CONFIG['dpi']
})

SALIENCY_CRITERIA_TO_RUN = ['vlm_importance', 'highest_saliency_score', 'largest_area', 'closest_to_center']

def get_numerical_features():
    """Define object-level numerical features and their bins for plotting."""
    return {
        'weight_grams': {'bins': np.array([0, 100, 1000, 10000, 100000, np.inf]), 'label': 'Weight (grams)', 'log_scale': True},
        'speed_mps': {'bins': np.array([0, 0.5, 2.0, 5.0, 15.0, 50.0, np.inf]), 'label': 'Speed (m/s)', 'log_scale': False},
        'depth_meters': {'bins': np.array([0, 1, 3, 10, 30, 100, np.inf]), 'label': 'Depth (meters)', 'log_scale': True},
        'estimated_bbox_area_meters_squared': {'bins': np.array([0, 0.1, 1, 10, 100, 1000, np.inf]), 'label': 'Bounding Box Area (m²)', 'log_scale': True}
    }

def find_best_binned_combinations(embedding: np.ndarray, feature_values: np.ndarray, feature_name: str, bins: np.ndarray, output_dir: str = None, roi_name: str = None, subject_id: str = None, saliency_method: str = None, image_path: str = None):
    """
    MODIFIED: Finds and ranks combinations for binned numerical features using BOTH metrics.
    """
    from itertools import combinations
    logger.info(f"Starting binned combination analysis for numerical feature '{feature_name}'...")
    
    valid_indices = ~pd.isna(feature_values)
    if 'depth' not in feature_name.lower() and 'bbox_area' not in feature_name.lower():
        valid_indices &= (feature_values != 0)
        
    if np.sum(valid_indices) < 10:
        logger.warning(f"Insufficient valid data for binned combination analysis of '{feature_name}'. Skipping.")
        return []
        
    filtered_embedding = embedding[valid_indices]
    filtered_feature_values = feature_values[valid_indices]
    
    try:
        binned_values = pd.cut(filtered_feature_values, bins=bins, include_lowest=True)
        unique_bins = binned_values.cat.categories if hasattr(binned_values, 'cat') else pd.Categorical(binned_values).categories
        clean_features = pd.Series([str(val) for val in binned_values], index=range(len(binned_values)))
    except Exception as bin_error:
        logger.error(f"Failed to create bins for {feature_name}: {bin_error}")
        return []
    
    if len(unique_bins) < 2: return []
    
    class_sizes = clean_features.value_counts().to_dict()
    total_size = sum(class_sizes.values())
    unique_labels = [str(bin_range) for bin_range in unique_bins]
    
    results = []
    scored_combos = set()
    
    for num_to_combine in range(1, len(unique_labels)):
        for combo in combinations(unique_labels, num_to_combine):
            combo_labels = tuple(sorted(combo))
            if combo_labels in scored_combos: continue
            
            non_combo_labels = tuple(sorted([label for label in unique_labels if label not in combo_labels]))
            scored_combos.add(non_combo_labels)
            
            binary_labels = np.zeros(len(clean_features))
            binary_labels[clean_features.isin(combo_labels)] = 1
            
            combo_size = sum(class_sizes.get(label, 0) for label in combo_labels)
            percent1 = round((combo_size / total_size) * 100)
            balance_ratio_str = f"{min(percent1, 100 - percent1)}/{max(percent1, 100 - percent1)}"
            is_imbalanced = min(percent1, 100 - percent1) <= 20
            
            try:
                silhouette = silhouette_score(filtered_embedding, binary_labels) if len(np.unique(binary_labels)) > 1 else -np.inf
                intra_dist, inter_dist = calculate_intra_inter_class_distance(filtered_embedding, binary_labels)
                composite = inter_dist - intra_dist if not np.isnan(intra_dist) and not np.isnan(inter_dist) else -np.inf
                results.append((silhouette, composite, intra_dist, inter_dist, list(combo_labels), list(non_combo_labels), balance_ratio_str, is_imbalanced))
            except Exception as e:
                logger.error(f"Error calculating metrics for binned combination {combo_labels}: {e}")
    
    results.sort(key=lambda x: x[0], reverse=True)
    
    top_results_report = []
    for i, res in enumerate(results[:7]):
        silhouette, composite, intra, inter, combo, non_combo, balance, imbalanced_flag = res
        if np.isinf(silhouette): continue
        
        combo_str, non_combo_str = " + ".join(combo), " + ".join(non_combo)
        imbalance_alert = " -- Imbalanced!" if imbalanced_flag else ""
        
        report = (
            f"#{i+1}: Best Binned Combination: ({combo_str}) vs ({non_combo_str})\n"
            f"    - Silhouette Score: {silhouette:.4f}\n"
            f"    - Composite Score (Inter - Intra): {composite:.4f}\n"
            f"    - Balance Ratio: {balance}{imbalance_alert}\n"
            f"    - Intra-class Distance: {intra:.4f} (Cohesion)\n"
            f"    - Inter-class Distance: {inter:.4f} (Separation)"
        )
        top_results_report.append(report)
    
    if subject_id and roi_name and top_results_report:
        saliency_info = f"Saliency Criterion: {saliency_method}\n" if saliency_method else ""
        image_path_info = f"Image Path: {image_path}\n" if image_path else ""
        
        full_report_text = (
            f"Top Binned Clustering Combinations for Numerical Feature: '{feature_name}'\n" +
            saliency_info + image_path_info +
            "============================================================\n\n" +
            "\n\n".join(top_results_report)
        )
        
        cluster_analysis_dir = os.path.join(config.RDM_OUTPUT_PATH, subject_id, "cluster_analysis")
        os.makedirs(cluster_analysis_dir, exist_ok=True)
        
        safe_feature_name = "".join(c for c in feature_name if c.isalnum() or c in ('_', '-')).rstrip()
        safe_roi_name = "".join(c for c in (roi_name or "unknown") if c.isalnum() or c in ('_', '-', '(', ')')).rstrip()
        safe_saliency = "".join(c for c in (saliency_method or "unknown") if c.isalnum() or c in ('_', '-')).rstrip()
        
        filename = f"{subject_id}_{safe_roi_name}_{safe_feature_name}_{safe_saliency}_binned_cluster_combinations.txt"
        file_path = os.path.join(cluster_analysis_dir, filename)
        
        try:
            with open(file_path, 'w') as f: f.write(full_report_text)
            logger.info(f"Saved binned combination analysis report to: {file_path}")
        except Exception as e:
            logger.error(f"Failed to save binned combination report: {e}")
    
    return top_results_report

def create_standardized_plot(embedding, feature_values, feature_name, title, save_path, bins=None):
    """Create standardized plots for thesis with consistent formatting."""
    try:
        valid_indices = ~pd.isna(feature_values)
        if 'depth' not in feature_name.lower() and 'bbox_area' not in feature_name.lower():
            valid_indices &= (feature_values != 0)
        
        if not np.any(valid_indices):
            logger.warning(f"No valid data points for {feature_name}.")
            return
            
        filtered_embedding = embedding[valid_indices]
        filtered_feature_values = feature_values[valid_indices]
        
        fig, ax = plt.subplots(figsize=PLOT_CONFIG['figsize'])
        
        if bins is not None and len(bins) > 1:
            try:
                binned_values = pd.cut(filtered_feature_values, bins=bins, include_lowest=True)
                unique_bins = binned_values.cat.categories if hasattr(binned_values, 'cat') else pd.Categorical(binned_values).categories
                colors = plt.cm.viridis(np.linspace(0, 1, len(unique_bins)))
                
                for i, bin_range in enumerate(unique_bins):
                    mask = binned_values == bin_range
                    if np.any(mask):
                        ax.scatter(filtered_embedding[mask, 0], filtered_embedding[mask, 1], 
                                   c=[colors[i]], label=str(bin_range), alpha=0.7, s=50)
                
                ax.legend(title=feature_name.replace('_', ' ').title(), bbox_to_anchor=(1.05, 1), loc='upper left')
            except Exception as bin_error:
                logger.warning(f"Binning failed for {feature_name}, using continuous coloring: {bin_error}")
                scatter = ax.scatter(filtered_embedding[:, 0], filtered_embedding[:, 1], c=filtered_feature_values, cmap='viridis', alpha=0.7, s=50)
                plt.colorbar(scatter, ax=ax, label=feature_name.replace('_', ' ').title())
        else:
            scatter = ax.scatter(filtered_embedding[:, 0], filtered_embedding[:, 1], c=filtered_feature_values, cmap='viridis', alpha=0.7, s=50)
            plt.colorbar(scatter, ax=ax, label=feature_name.replace('_', ' ').title())
        
        ax.set_xlabel('Dimension 1')
        ax.set_ylabel('Dimension 2')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        plt.savefig(save_path, dpi=PLOT_CONFIG['dpi'], format=PLOT_CONFIG['format'], bbox_inches=PLOT_CONFIG['bbox_inches'], pad_inches=PLOT_CONFIG['pad_inches'])
        plt.close()
        logger.info(f"Saved standardized plot: {save_path}")
    except Exception as e:
        logger.error(f"Failed to create plot for {feature_name}: {e}")
        if 'fig' in locals(): plt.close()

def main(subject_id: int, roi_name: str):
    """
    Enhanced main function for binned plot analysis of object-level numerical features.
    """
    logger.info(f"--- Starting Enhanced Numerical Feature Plotting Script for Subject: {subject_id}, ROI: {roi_name} ---")
    
    object_numerical_features = get_numerical_features()
    
    rdm_path = os.path.join(config.RDM_OUTPUT_PATH, f"subj{subject_id:02d}", f"{roi_name}_RDM.npy")
    if not os.path.exists(rdm_path):
        logger.error(f"RDM file not found for ROI '{roi_name}' at {rdm_path}. Exiting.")
        return
    
    try:
        roi_rdm = np.load(rdm_path)
        if roi_rdm.ndim == 1: roi_rdm = squareform(roi_rdm)
    except Exception as e:
        logger.error(f"Error loading RDM file: {e}. Exiting.")
        return

    sample_file_path = os.path.join(config.CORE_DIR, 'samples', f"subj{subject_id:02d}", 'sample.npy')
    if not os.path.exists(sample_file_path):
        logger.error(f"Sample file not found at {sample_file_path}. Exiting.")
        return
    sampled_nsd_ids = np.load(sample_file_path)

    vlm_annotations_path = os.path.join(config.VLM_FEATURES_PATH, f"subj{subject_id:02d}", f"subj{subject_id:02d}_complete_features.json")
    if not os.path.exists(vlm_annotations_path):
        logger.error(f"VLM features file not found at {vlm_annotations_path}. Exiting.")
        return
    vlm_annotations = load_vlm_annotations(vlm_annotations_path)

    mds_path = os.path.join(config.RDM_OUTPUT_PATH, f"subj{subject_id:02d}", 'embeddings', 'mds', f"{roi_name}_mds_embedding.npy")
    tsne_path = os.path.join(config.RDM_OUTPUT_PATH, f"subj{subject_id:02d}", 'embeddings', 'tsne', f"{roi_name}_tsne_embedding.npy")
    os.makedirs(os.path.dirname(mds_path), exist_ok=True)
    os.makedirs(os.path.dirname(tsne_path), exist_ok=True)

    if os.path.exists(mds_path) and os.path.exists(tsne_path):
        mds_embedding, tsne_embedding = np.load(mds_path), np.load(tsne_path)
    else:
        mds_embedding = perform_mds(roi_rdm, n_components=2)
        tsne_embedding = perform_tsne(roi_rdm, n_components=2, init_embedding=mds_embedding)
        if mds_embedding is None or tsne_embedding is None:
            logger.error("Failed to compute embeddings. Exiting.")
            return
        np.save(mds_path, mds_embedding)
        np.save(tsne_path, tsne_embedding)

    for saliency_criterion in SALIENCY_CRITERIA_TO_RUN:
        logger.info(f"\n--- Processing Saliency Method: '{saliency_criterion}' ---")
        try:
            object_feature_matrices, nsd_ids, _ = transform_vlm_annotations_to_object_feature_matrices(vlm_annotations, sampled_nsd_ids, saliency_criterion)
            obj_output_dir = os.path.join(config.RDM_OUTPUT_PATH, f"subj{subject_id:02d}", 'numerical_plots', roi_name, 'object_level', saliency_criterion)
            os.makedirs(obj_output_dir, exist_ok=True)
            
            common_ids = np.intersect1d(nsd_ids, sampled_nsd_ids)
            rdm_indices = np.where(np.isin(sampled_nsd_ids, common_ids))[0]
            tsne_embedding_filtered = tsne_embedding[rdm_indices]
            
            for feature_name, feature_config in object_numerical_features.items():
                logger.info(f"Processing object feature: {feature_name} with {saliency_criterion}")
                
                if feature_name not in OBJECT_QUESTIONS:
                    logger.warning(f"Feature '{feature_name}' not in OBJECT_QUESTIONS. Skipping.")
                    continue
                
                feature_values, _, _ = process_object_level_features(object_feature_matrices, feature_name, list(FIXED_OBJECT_CATEGORIES.values()), common_ids)
                if feature_values is None or len(feature_values) == 0:
                    logger.warning(f"No data for '{feature_name}' with {saliency_criterion}. Skipping.")
                    continue
                
                title = f"Object {feature_config['label']} | {roi_name} | {saliency_criterion.replace('_', ' ').title()}"
                save_path = os.path.join(obj_output_dir, f"{feature_name}_binned_scatter.{PLOT_CONFIG['format']}")
                
                create_standardized_plot(tsne_embedding_filtered, feature_values, feature_name, title, save_path, bins=feature_config.get('bins'))
                
                find_best_binned_combinations(
                    tsne_embedding_filtered, feature_values, feature_name, 
                    feature_config.get('bins'), obj_output_dir,
                    roi_name=roi_name, subject_id=f"subj{subject_id:02d}", saliency_method=saliency_criterion,
                    image_path=save_path
                )
        except Exception as e:
            logger.error(f"Failed to process saliency criterion '{saliency_criterion}': {e}")
            continue

    logger.info("--- Enhanced Numerical Plotting Finished ---")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run enhanced binned plot analysis for object-level numerical features.")
    parser.add_argument("subject_id", type=int, help="The subject ID (e.g., 1).")
    parser.add_argument("roi_name", type=str, help="The name of the ROI.")
    args = parser.parse_args()
    main(args.subject_id, args.roi_name)
