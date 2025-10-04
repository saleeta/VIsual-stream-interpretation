# dim_reduction_and_viz.py

import os
import numpy as np
import pandas as pd
import logging
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.spatial.distance import squareform, pdist, cdist
from itertools import combinations
import json

# CPU fallback imports (these are always available)
from sklearn.manifold import MDS, TSNE

# Matplotlib imports for color-coded plotting
from matplotlib.colors import ListedColormap, Normalize
import matplotlib.cm as cm

import config
# NEW: Import CATEGORICAL_MAPPINGS directly from feature_processing
from feature_processing import CATEGORICAL_MAPPINGS

# Configure logging for this module (define once at the top level)
logger = logging.getLogger(__name__)

# Initialize GPU availability flags at the module level
GPU_AVAILABLE_TSNE = False
GPU_AVAILABLE_MDS = False
CLUSTERING_AVAILABLE = False # Initialize HDBSCAN availability

# GPU and CPU imports for dimensionality reduction
# FIX: Changed ImportError to a broader Exception catch
try:
    import cuml
    import cupy as cp
    from cupy.cuda import Device
    # cuML 25.06 has t-SNE but not MDS
    from cuml.manifold import TSNE as cuTSNE
    GPU_AVAILABLE_TSNE = True
    logger.info("GPU libraries (cuML, CuPy) successfully imported. t-SNE GPU support available.")
except Exception as e:
    logger.warning(f"GPU libraries not available for t-SNE: {e}. Using CPU-only mode.")

try:
    from mdscuda import MDS as mdsCUDA
    GPU_AVAILABLE_MDS = True # Set to True if import is successful
    logger.info("mdscuda library successfully imported. MDS GPU support available.")
except Exception as e:
    # If import fails, GPU_AVAILABLE_MDS remains False (from initial declaration)
    logger.warning(f"mdscuda library not available: {e}. Using CPU-only mode for MDS.")

try:
    import hdbscan
    CLUSTERING_AVAILABLE = True
    logger.info("hdbscan library successfully imported. HDBSCAN clustering available.")
except ImportError:
    # If import fails, CLUSTERING_AVAILABLE remains False (from initial declaration)
    logger.warning("hdbscan library not available. Clustering functions will be disabled.")


def check_gpu_availability():
    """Check if GPU is available for dimensionality reduction operations."""
    # Check both flags, which are now guaranteed to be defined
    if not GPU_AVAILABLE_TSNE and not GPU_AVAILABLE_MDS:
        return False, "Neither cuML (for t-SNE) nor mdscuda (for MDS) are available."
    
    try:
        import cupy as cp # Ensure cupy is imported for this check
        device_count = cp.cuda.runtime.getDeviceCount()
        if device_count == 0:
            return False, "No CUDA devices found"
        
        # Basic CuPy operation to confirm GPU is truly usable
        test_array = cp.array([1, 2, 3])
        result = cp.sum(test_array)
        
        gpu_info = f"GPU available: {device_count} device(s), t-SNE GPU (cuML): {GPU_AVAILABLE_TSNE}, MDS GPU (mdscuda): {GPU_AVAILABLE_MDS}"
        logger.info(gpu_info)
        return True, gpu_info
    except Exception as e:
        logger.warning(f"Error checking GPU: {e}")
        return False, str(e)

def perform_mds(rdm_matrix: np.ndarray, n_components: int = 2, use_gpu: bool = True, max_size: int = 5000):
    """
    Performs Multidimensional Scaling (MDS) on an RDM.
    Uses mdscuda for GPU acceleration and falls back to sklearn on CPU.
    Includes memory management for large matrices.
    """
    logger.info(f"Performing MDS with {n_components} components.")
    
    # Check matrix size and warn about potential memory issues
    if rdm_matrix.shape[0] > max_size:
        logger.warning(f"Large matrix detected: {rdm_matrix.shape}. This may cause memory issues.")
        logger.warning(f"Consider reducing dataset size to <= {max_size} samples for better performance.")
    
    if rdm_matrix.ndim == 1:
        rdm_matrix_square = squareform(rdm_matrix)
    else:
        rdm_matrix_square = rdm_matrix
    
    # Now GPU_AVAILABLE_MDS is always defined
    if use_gpu and GPU_AVAILABLE_MDS:
        gpu_available, gpu_msg = check_gpu_availability()
        if gpu_available:
            try:
                logger.info("Computing MDS embedding on GPU using mdscuda...")
                rdm_for_gpu = rdm_matrix_square.astype(np.float32)
                mds_gpu = mdsCUDA(n_dims=n_components, verbosity=0)
                embedding = mds_gpu.fit(rdm_for_gpu, sqform=True)
                logger.info("MDS completed successfully on GPU.")
                return embedding
            except Exception as e:
                logger.warning(f"GPU MDS (mdscuda) failed: {e}. Falling back to CPU.")
        else:
            logger.warning(f"GPU not available for MDS: {gpu_msg}. Using CPU.")

    try:
        logger.info("Computing MDS embedding on CPU (sklearn)...")
        
        # For very large matrices, reduce n_init and use fewer jobs to save memory
        if rdm_matrix_square.shape[0] > 3000:
            logger.info("Large matrix: using conservative settings to avoid memory issues")
            n_init = 1
            n_jobs = 1
        else:
            n_init = 4  # Reduced from 10
            n_jobs = -1
            
        mds_cpu = MDS(
            n_components=n_components, 
            dissimilarity='precomputed', 
            random_state=42, 
            n_init=n_init, 
            n_jobs=n_jobs,
            max_iter=100  # Reduced from default 300
        )
        embedding = mds_cpu.fit_transform(rdm_matrix_square)
        logger.info("MDS completed successfully on CPU.")
        return embedding
    except Exception as e:
        logger.error(f"CPU MDS failed: {e}")
        return None


def run_constrained_cluster_analysis(embedding: np.ndarray, feature_series: pd.Series, feature_name: str, min_cluster_size: int = 10):
    """
    Performs a semi-supervised analysis by constraining HDBSCAN results.
    """
    report_lines = ["\n" + "="*60, f"\n--- Constrained Clustering Analysis for Feature: '{feature_name}' ---"]
    valid_mask = feature_series.notna()
    if not valid_mask.any():
        return f"\nFeature '{feature_name}' has no valid data. Skipping.\n"

    clean_embedding = embedding[valid_mask]
    clean_features_str = feature_series[valid_mask]
    
    # <<< FIX: ADDED THIS CHECK TO PREVENT THE CRASH >>>
    if len(clean_embedding) < min_cluster_size:
        report_lines.append(f"\nSkipping HDBSCAN: Not enough data points ({len(clean_embedding)}) for min_cluster_size ({min_cluster_size}).")
        report_lines.append("\n" + "="*60 + "\n")
        return "\n".join(report_lines)

    if not CLUSTERING_AVAILABLE:
        report_lines.append("\nHDBSCAN library not available. Skipping cluster analysis.")
        report_lines.append("\n" + "="*60 + "\n")
        return "\n".join(report_lines)
    
    feature_codes, unique_categories = pd.factorize(clean_features_str)
    k = len(unique_categories)
    report_lines.append(f"Found {k} unique categories: {unique_categories.to_list()}")

    initial_clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size)
    initial_labels = initial_clusterer.fit_predict(clean_embedding)
    
    unique_labels, counts = np.unique(initial_labels[initial_labels != -1], return_counts=True)
    top_k_clusters = [label for _, label in sorted(zip(counts, unique_labels), reverse=True)][:k]
    
    if not top_k_clusters:
        report_lines.append("\nHDBSCAN found no clusters to analyze. All points may be noise.")
        report_lines.append("\n" + "="*60 + "\n")
        return "\n".join(report_lines)

    constrained_labels = np.full_like(initial_labels, -1)
    for i, label in enumerate(initial_labels):
        if label in top_k_clusters:
            constrained_labels[i] = label
            
    ari_score = adjusted_rand_score(feature_codes, constrained_labels)
    report_lines.append(f"\n**Adjusted Rand Index (ARI): {ari_score:.4f}**")
    
    categorical_map = dict(enumerate(unique_categories))
    composition_report = analyze_cluster_composition(
        hdbscan_labels=constrained_labels, feature_values=feature_codes,
        feature_name=feature_name, categorical_labels=categorical_map
    )
    composition_report = composition_report.split("---", 1)[-1].split("---", 1)[-1]
    report_lines.append(composition_report)
    return "\n".join(report_lines)


# In dim_reduction_and_viz.py, replace the existing function with this one:

def find_best_clustering_combinations(embedding: np.ndarray, feature_series: pd.Series, feature_name: str, output_dir: str = None, roi_name: str = None, subject_id: str = None, saliency_method: str = None):
    """
    Finds and ranks top clustering combinations using BOTH Silhouette Score and
    a Composite Score, and saves the full report to a text file.
    """
    logger.info(f"Starting analysis of best-clustering label combinations for '{feature_name}'...")

    valid_mask = feature_series.notna()
    if np.sum(valid_mask) < 2:
        return [f"No meaningful combinations for '{feature_name}' (insufficient data)."]

    clean_embedding = embedding[valid_mask]
    clean_features = feature_series[valid_mask]
    unique_labels = sorted(clean_features.unique())
    
    if len(unique_labels) < 2:
        return [f"No meaningful combinations for '{feature_name}' (only one label present)."]
    
    class_sizes = clean_features.value_counts().to_dict()
    total_size = sum(class_sizes.values())
    
    if total_size > 0:
        max_class_size = max(class_sizes.values())
        min_viable_size = max_class_size * 0.2
        viable_labels = [label for label, count in class_sizes.items() if count >= min_viable_size]
        if len(viable_labels) < 2:
            return [f"No meaningful combinations for '{feature_name}' after disparity filtering."]
        unique_labels = [label for label in unique_labels if label in viable_labels]

    label_name_map = CATEGORICAL_MAPPINGS.get(feature_name, {})
    results = []
    scored_combos = set()

    for num_to_combine in range(1, len(unique_labels)):
        for combo in combinations(unique_labels, num_to_combine):
            combo_labels = tuple(sorted(combo))
            if combo_labels in scored_combos:
                continue

            non_combo_labels = tuple(sorted([label for label in unique_labels if label not in combo_labels]))
            scored_combos.add(non_combo_labels)

            is_in_combo = clean_features.isin(combo_labels)
            binary_labels = np.zeros(len(clean_features))
            binary_labels[is_in_combo] = 1
            
            combo_size = sum(class_sizes.get(label, 0) for label in combo_labels)
            percent1 = round((combo_size / total_size) * 100)
            percent2 = 100 - percent1
            balance_ratio_str = f"{min(percent1, percent2)}/{max(percent1, percent2)}"
            is_imbalanced = min(percent1, percent2) <= 20

            try:
                silhouette = -np.inf
                if len(np.unique(binary_labels)) > 1:
                    silhouette = silhouette_score(clean_embedding, binary_labels)
                
                intra_dist, inter_dist = calculate_intra_inter_class_distance(clean_embedding, binary_labels)
                composite = inter_dist - intra_dist if not np.isnan(intra_dist) and not np.isnan(inter_dist) else -np.inf
                
                # We will sort by silhouette score by default for the text report
                results.append((silhouette, composite, intra_dist, inter_dist, list(combo_labels), list(non_combo_labels), balance_ratio_str, is_imbalanced))
            except Exception as e:
                logger.error(f"Error calculating metrics for combination {combo_labels}: {e}")
    
    results.sort(key=lambda x: x[0], reverse=True) # Sort by silhouette for the report
    
    top_results_report = []
    for i, res in enumerate(results[:7]):
        silhouette, composite, intra, inter, combo, non_combo, balance, imbalanced_flag = res
        if np.isinf(silhouette): continue

        combo_names = [label_name_map.get(label, str(label)) for label in combo]
        non_combo_names = [label_name_map.get(label, str(label)) for label in non_combo]
        combo_str, non_combo_str = " + ".join(combo_names), " + ".join(non_combo_names)
        imbalance_alert = " -- Imbalanced!" if imbalanced_flag else ""

        # MODIFIED: Report now contains BOTH scores
        report = (
            f"#{i+1}: Combination: ({combo_str}) vs ({non_combo_str})\n"
            f"    - Silhouette Score: {silhouette:.4f}\n"
            f"    - Composite Score (Inter - Intra): {composite:.4f}\n"
            f"    - Balance Ratio: {balance}{imbalance_alert}\n"
            f"    - Intra-class Distance: {intra:.4f} (Cohesion)\n"
            f"    - Inter-class Distance: {inter:.4f} (Separation)"
        )
        top_results_report.append(report)

    if subject_id and roi_name and top_results_report:
        saliency_info = f"Saliency Criterion: {saliency_method}\n" if saliency_method else ""
        full_report_text = (
            f"Top Clustering Combinations for Feature: '{feature_name}'\n" + saliency_info +
            "==================================================\n\n" + "\n\n".join(top_results_report)
        )
        
        # ... (rest of the file saving logic remains the same) ...
        import config
        subject_base_dir = os.path.join(config.RDM_OUTPUT_PATH, subject_id)
        cluster_analysis_dir = os.path.join(subject_base_dir, "cluster_analysis")
        os.makedirs(cluster_analysis_dir, exist_ok=True)
        
        safe_feature_name = "".join(c for c in feature_name if c.isalnum() or c in ('_', '-')).rstrip()
        safe_roi_name = "".join(c for c in (roi_name or "unknown") if c.isalnum() or c in ('_', '-', '(', ')')).rstrip()
        safe_saliency = "".join(c for c in (saliency_method or "unknown") if c.isalnum() or c in ('_', '-')).rstrip()
        
        filename = f"{subject_id}_{safe_roi_name}_{safe_feature_name}_{safe_saliency}_cluster_combinations.txt"
        file_path = os.path.join(cluster_analysis_dir, filename)
        try:
            with open(file_path, 'w') as f: f.write(full_report_text)
            logger.info(f"Saved combination analysis report to {file_path}")
        except Exception as e:
            logger.error(f"Failed to write combination report to {file_path}: {e}")

    if not top_results_report:
        return [f"No meaningful combinations could be found for '{feature_name}'."]
    
    return top_results_report

def perform_tsne(rdm_matrix: np.ndarray, n_components: int = 2, 
                  init_embedding: np.ndarray = None, 
                  perplexity: int = 100, **kwargs):
    """
    Performs t-SNE on an RDM using the CPU-based sklearn implementation.
    """
    logger.info(f"Performing t-SNE on CPU with {n_components} components and perplexity {perplexity}.")
    
    if rdm_matrix.ndim == 1:
        rdm_matrix_square = squareform(rdm_matrix)
    else:
        rdm_matrix_square = rdm_matrix
    
    try:
        init_method = 'random'
        if init_embedding is not None and init_embedding.shape[1] == n_components:
            init_method = init_embedding
            logger.info("Initializing CPU t-SNE with MDS embedding.")
        
        tsne_cpu = TSNE(n_components=n_components, metric='precomputed', perplexity=perplexity, 
                        random_state=42, init=init_method, n_jobs=-1)
        embedding = tsne_cpu.fit_transform(rdm_matrix_square)
        logger.info("CPU t-SNE completed successfully.")
        return embedding
    except Exception as e:
        logger.error(f"CPU t-SNE failed: {e}")
        return None


def calculate_intra_inter_class_distance(embedding: np.ndarray, labels: np.ndarray):
    """
    Calculates the average intra-class (cohesion) and inter-class (separation) distances.

    Args:
        embedding (np.ndarray): The 2D embedding of the data points.
        labels (np.ndarray): The cluster labels for each data point.

    Returns:
        tuple: (avg_intra_dist, avg_inter_dist). Returns (np.nan, np.nan) if not enough clusters.
    """
    unique_labels = np.unique(labels[labels != -1])
    if len(unique_labels) < 2:
        return np.nan, np.nan

    all_intra_dists = []
    all_inter_dists = []

    # Calculate intra-class distance for each cluster
    for label in unique_labels:
        cluster_points = embedding[labels == label]
        if len(cluster_points) > 1:
            # Use pdist to find all pairwise distances within the cluster
            intra_dists = pdist(cluster_points, metric='euclidean')
            all_intra_dists.extend(intra_dists)

    # Calculate inter-class distance
    for i in range(len(unique_labels)):
        for j in range(i + 1, len(unique_labels)):
            label_a = unique_labels[i]
            label_b = unique_labels[j]
            cluster_a_points = embedding[labels == label_a]
            cluster_b_points = embedding[labels == label_b]

            # Use cdist to find all pairwise distances between the two clusters
            inter_dists = cdist(cluster_a_points, cluster_b_points, metric='euclidean')
            all_inter_dists.extend(inter_dists.flatten())

    avg_intra_dist = np.mean(all_intra_dists) if all_intra_dists else np.nan
    avg_inter_dist = np.mean(all_inter_dists) if all_inter_dists else np.nan

    return avg_intra_dist, avg_inter_dist




def process_scene_level_features(image_level_feature_df: pd.DataFrame, feature_name: str,
                                 sampled_conditions: np.ndarray):
    """
    Processes scene-level features by extracting and aligning them to the RDM order.
    
    Args:
        image_level_feature_df (pd.DataFrame): The DataFrame with consolidated VLM features.
        feature_name (str): The name of the scene feature to process.
        sampled_conditions (np.ndarray): The array of NSD image IDs (0-based) in the RDM order.
        
    Returns:
        np.ndarray: The feature values aligned to the RDM order. Returns None if the column
                    does not exist.
    """
    logger.info(f"Processing scene-level feature '{feature_name}'")
    scene_col_name = f'scene_{feature_name}'
    if scene_col_name not in image_level_feature_df.columns:
        logger.error(f"Scene feature column '{scene_col_name}' not found in image-level features")
        return None
    
    feature_values_aligned = image_level_feature_df.reindex(sampled_conditions)[scene_col_name]
    logger.info(f"Scene feature '{feature_name}' extracted and aligned")
    return feature_values_aligned.values


def calculate_embedding_silhouette_score(embedding: np.ndarray, labels: np.ndarray):
    """
    Calculates the silhouette score for a 2D embedding based on feature labels.
    """
    valid_indices = ~pd.isna(labels)
    if np.sum(valid_indices) == 0:
        return np.nan
        
    clean_embedding = embedding[valid_indices]
    clean_labels = labels[valid_indices]
    unique_labels = np.unique(clean_labels)
    
    if len(unique_labels) < 2 or len(unique_labels) >= len(clean_embedding):
        return np.nan
        
    try:
        score = silhouette_score(clean_embedding, clean_labels)
        return score
    except Exception as e:
        logger.warning(f"Could not calculate silhouette score: {e}")
        return np.nan




def create_color_coded_visualization(embedding: np.ndarray, feature_values: np.ndarray,
                                     feature_name: str,
                                     title: str, save_path: str,
                                     is_categorical: bool = False,
                                     categorical_mapping: dict = None,
                                     bins: np.ndarray = None,
                                     figsize: tuple = (12, 8), dpi: int = 300):
    """
    Creates a color-coded scatter plot for both categorical and binned numerical features.

    Args:
        embedding (np.ndarray): The 2D embedding (MDS or t-SNE) of the data.
        feature_values (np.ndarray): The feature values to use for coloring.
        feature_name (str): The name of the feature, used for labels and titles.
        title (str): The title for the plot.
        save_path (str): The full path to save the plot.
        is_categorical (bool): If True, plots with a categorical legend.
        categorical_mapping (dict, optional): A mapping from numerical code to string label.
                                              Only used for original categorical plotting.
        bins (np.ndarray, optional): An array of bin edges for numerical features.
        figsize (tuple): Figure size.
        dpi (int): Dots per inch for saving the figure.
    """
    logger.info(f"Creating color-coded visualization for '{feature_name}'")
    fig, ax = plt.subplots(figsize=figsize)
    
    feature_series = pd.Series(feature_values)
    valid_mask = feature_series.notna()
    valid_embedding = embedding[valid_mask]
    
    if np.any(~valid_mask):
        null_embedding = embedding[~valid_mask]
        ax.scatter(null_embedding[:, 0], null_embedding[:, 1], 
                   color=[(0.85, 0.85, 0.85)], s=60, alpha=0.6, 
                   label='No Data', zorder=1)

    if np.any(valid_mask):
        # NEW LOGIC: Bin numerical data for plotting
        if bins is not None:
            valid_numerical_data = feature_series[valid_mask].astype(float)
            # Create a Series with the binned labels
            binned_series = pd.cut(valid_numerical_data, bins=bins, include_lowest=True, right=False)
            
            # Map bin labels to a simple integer code for plotting
            bin_codes, bin_labels = pd.factorize(binned_series)
            
            colors = plt.get_cmap('viridis', len(bin_labels))
            
            # Plot in order of class size (largest first) so minority points appear on top
            class_sizes = [(i, label_str, np.sum(bin_codes == i)) for i, label_str in enumerate(bin_labels)]
            class_sizes.sort(key=lambda x: x[2], reverse=True)  # Sort by size descending
            
            for plot_order, (i, label_str, class_size) in enumerate(class_sizes):
                mask = (bin_codes == i)
                zorder = 2 + (len(class_sizes) - plot_order)  # Smaller classes get higher zorder
                ax.scatter(valid_embedding[mask, 0], valid_embedding[mask, 1],
                           color=[colors(i)], s=70, alpha=0.8,
                           label=str(label_str), zorder=zorder)
            ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=14, 
                     markerscale=1.5, frameon=True, fancybox=True, shadow=True)

        elif is_categorical and categorical_mapping:
            # Original categorical plotting logic
            valid_labels_num = feature_series[valid_mask].astype(int).values
            unique_numerical_labels = np.unique(valid_labels_num)
            unique_numerical_labels.sort()
            
            unique_string_labels = [categorical_mapping.get(num, 'Unknown') for num in unique_numerical_labels]
            
            colors = plt.get_cmap('tab20', len(unique_string_labels))
            
            # Plot in order of class size (largest first) so minority points appear on top
            class_sizes = []
            for i, label_str in enumerate(unique_string_labels):
                num_label = unique_numerical_labels[i]
                mask = (valid_labels_num == num_label)
                class_size = np.sum(mask)
                class_sizes.append((i, label_str, num_label, class_size))
            class_sizes.sort(key=lambda x: x[3], reverse=True)  # Sort by size descending
            
            for plot_order, (i, label_str, num_label, class_size) in enumerate(class_sizes):
                mask = (valid_labels_num == num_label)
                zorder = 2 + (len(class_sizes) - plot_order)  # Smaller classes get higher zorder
                ax.scatter(valid_embedding[mask, 0], valid_embedding[mask, 1],
                           color=[colors(i)], s=70, alpha=0.8,
                           label=label_str, zorder=zorder)
            ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=14, 
                     markerscale=1.5, frameon=True, fancybox=True, shadow=True)
        else:
            # Original numerical plotting with a continuous colorbar
            valid_labels_num = feature_series[valid_mask].values
            scatter = ax.scatter(valid_embedding[:, 0], valid_embedding[:, 1],
                                 c=valid_labels_num, cmap='viridis', s=70,
                                 alpha=0.8, zorder=2)
            cbar = fig.colorbar(scatter, ax=ax)
            cbar.set_label(feature_name.replace("_", " ").title(), rotation=270, labelpad=20, fontsize=14, fontweight='bold')
            cbar.ax.tick_params(labelsize=12)
            if np.any(~valid_mask):
                ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=14, 
                         markerscale=1.5, frameon=True, fancybox=True, shadow=True)

    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel("Dimension 1", fontsize=14, fontweight='bold')
    ax.set_ylabel("Dimension 2", fontsize=14, fontweight='bold')
    
    # Make tick labels larger for publication
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.tick_params(axis='both', which='minor', labelsize=10)
    ax.grid(True, linestyle='--', alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=dpi)
    plt.close(fig)

# In dim_reduction_and_viz.py, replace the whole function with this:

def process_object_level_features(object_feature_matrices: dict, feature_name: str, 
                                     object_categories_list: list, sampled_conditions: np.ndarray):
    """
    Processes object-level features by aggregating the single representative value
    for each image from the pre-computed feature matrices.
    """
    logger.info(f"Processing object-level feature '{feature_name}'")

    if feature_name not in object_feature_matrices:
        logger.error(f"Feature '{feature_name}' not found in object feature matrices.")
        return None, None, None
    
    feature_matrix = object_feature_matrices[feature_name]
    
    # For each image (column), find the first non-NaN value. This works because
    # your new logic ensures only one representative object's value is present.
    aggregated_values = feature_matrix.apply(
        lambda col: col.dropna().iloc[0] if not col.dropna().empty else np.nan, axis=0
    )
    
    feature_values_aligned = aggregated_values.reindex(sampled_conditions).values
    valid_mask = ~pd.isna(feature_values_aligned)
    
    categorical_map = None
    if feature_name in CATEGORICAL_MAPPINGS:
        original_mapping = CATEGORICAL_MAPPINGS.get(feature_name, {})
        categorical_map = {v: k for k, v in original_mapping.items()}

    return feature_values_aligned, valid_mask, categorical_map




def analyze_cluster_composition(hdbscan_labels: np.ndarray, feature_values: np.ndarray, 
                                 feature_name: str, categorical_labels: dict):
    """
    Analyzes the composition of HDBSCAN clusters against a predefined feature.
    """
    report_lines = ["\n" + "="*50, f"\n--- Composition Analysis vs. Feature: '{feature_name}' ---\n"]
    valid_feature_mask = ~pd.isna(feature_values)
    clean_hdbscan = hdbscan_labels[valid_feature_mask]
    clean_features = feature_values[valid_feature_mask].astype(int)
    # The categorical_labels dictionary is now passed in the correct format (int: string)
    # so we can use it to rename the columns directly.
    contingency_table = pd.crosstab(clean_hdbscan, clean_features)
    if categorical_labels:
        contingency_table.rename(columns=categorical_labels, inplace=True)
    new_index = {idx: f"Cluster {idx}" for idx in contingency_table.index if idx != -1}
    new_index[-1] = "Noise"
    contingency_table.rename(index=new_index, inplace=True)
    report_lines.append("Breakdown of each HDBSCAN cluster by feature category:")
    report_lines.append(contingency_table.to_string())
    percent_table = contingency_table.div(contingency_table.sum(axis=0), axis=1) * 100
    report_lines.append("\n\nDistribution of each feature category across HDBSCAN clusters (%):")
    report_lines.append(percent_table.to_string(float_format="%.1f%%"))
    report_lines.append("\n" + "="*50 + "\n")
    return "\n".join(report_lines)

def create_binned_bar_plot(feature_values: np.ndarray, bins: np.ndarray, feature_name: str, 
                           title: str, save_path: str, figsize: tuple = (12, 8), dpi: int = 300):
    """
    Creates a bar plot showing the distribution of a numerical feature in manually defined bins.
    
    Args:
        feature_values (np.ndarray): The numerical feature values.
        bins (np.ndarray): An array of bin edges.
        feature_name (str): The name of the feature, used for labels and titles.
        title (str): The title for the plot.
        save_path (str): The full path to save the plot.
        figsize (tuple): Figure size.
        dpi (int): Dots per inch for saving the figure.
    """
    logger.info(f"Creating binned bar plot for '{feature_name}'")
    fig, ax = plt.subplots(figsize=figsize)
    
    valid_data = feature_values[~pd.isna(feature_values)]
    
    if len(valid_data) == 0:
        logger.warning(f"No valid data points for feature '{feature_name}'. Skipping plot generation.")
        return
        
    # Use numpy's histogram function to get the counts and bin edges
    counts, bin_edges = np.histogram(valid_data, bins=bins)
    
    # Create descriptive labels for the bins
    bin_labels = [f"{bin_edges[i]:.2f}-{bin_edges[i+1]:.2f}" for i in range(len(bin_edges) - 1)]
    
    # Plot the bar chart
    ax.bar(bin_labels, counts, width=0.8, color='skyblue', edgecolor='black')
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel(f"{feature_name.replace('_', ' ').title()} Bins", fontsize=12)
    ax.set_ylabel("Number of Data Points", fontsize=12)
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45, ha='right')
    
    # Add counts on top of the bars
    for i, count in enumerate(counts):
        ax.text(i, count + 5, str(count), ha='center', va='bottom', fontsize=10)
        
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=dpi)
    plt.close(fig)