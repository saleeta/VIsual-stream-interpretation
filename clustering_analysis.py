# clustering_analysis.py

import os
import numpy as np
import logging

# GPU and CPU imports
try:
    import cuml
    import cupy as cp
    from cupy.cuda import Device
    from cuml.cluster import KMeans as cuKMeans
    from cuml.cluster import DBSCAN as cuDBSCAN
    from cuml.metrics import silhouette_score as cu_silhouette_score
    GPU_AVAILABLE = True
    logger = logging.getLogger(__name__)
    logger.info("GPU libraries (cuML, CuPy) successfully imported for clustering.")
except ImportError as e:
    GPU_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning(f"GPU libraries not available for clustering: {e}. Using CPU-only mode.")

# CPU fallback imports
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score

import config

# Configure logging for this module
logger = logging.getLogger(__name__)

def check_gpu_availability():
    """Check if GPU is available for clustering operations."""
    if not GPU_AVAILABLE:
        return False, "GPU libraries not available"
    
    try:
        device_count = cp.cuda.runtime.getDeviceCount()
        if device_count == 0:
            return False, "No CUDA devices found"
        
        device = Device()
        gpu_info = f"GPU available for clustering: {device_count} device(s), Current device: {device.id}"
        logger.info(gpu_info)
        return True, gpu_info
    except Exception as e:
        logger.warning(f"Error checking GPU for clustering: {e}")
        return False, str(e)

def perform_clustering(feature_matrix: np.ndarray, n_clusters: int = None, 
                      method: str = 'kmeans', use_gpu: bool = True, **kwargs):
    """
    Performs clustering on the given feature matrix with GPU acceleration support.

    Args:
        feature_matrix (np.ndarray): The feature matrix (n_samples, n_features).
        n_clusters (int, optional): The number of clusters for KMeans.
        method (str): Clustering method ('kmeans' or 'dbscan').
        use_gpu (bool): Whether to use GPU acceleration if available.
        **kwargs: Additional parameters for clustering algorithms.

    Returns:
        np.ndarray: Cluster labels for each sample.
    """
    logger.info(f"Starting clustering using {method} method.")

    if method == 'kmeans' and n_clusters is None:
        logger.error("n_clusters must be specified for KMeans clustering.")
        return None

    cluster_labels = None

    # Try GPU first if requested and available
    if use_gpu and GPU_AVAILABLE:
        gpu_available, gpu_msg = check_gpu_availability()
        if gpu_available:
            try:
                logger.info(f"Attempting {method} clustering on GPU...")
                # Convert to CuPy array
                feature_matrix_gpu = cp.asarray(feature_matrix, dtype=cp.float32)
                
                if method == 'kmeans':
                    # GPU KMeans
                    kmeans_gpu = cuKMeans(
                        n_clusters=n_clusters, 
                        random_state=kwargs.get('random_state', 42),
                        init=kwargs.get('init', 'k-means++'),
                        max_iter=kwargs.get('max_iter', 300),
                        tol=kwargs.get('tol', 1e-4)
                    )
                    cluster_labels_gpu = kmeans_gpu.fit_predict(feature_matrix_gpu)
                    
                elif method == 'dbscan':
                    # GPU DBSCAN
                    dbscan_gpu = cuDBSCAN(
                        eps=kwargs.get('eps', 0.5),
                        min_samples=kwargs.get('min_samples', 5)
                    )
                    cluster_labels_gpu = dbscan_gpu.fit_predict(feature_matrix_gpu)
                
                else:
                    raise ValueError(f"Unsupported clustering method for GPU: {method}")
                
                # Convert back to CPU numpy array
                cluster_labels = cp.asnumpy(cluster_labels_gpu)
                
                if method == 'kmeans':
                    logger.info(f"KMeans clustering completed successfully on GPU with {n_clusters} clusters.")
                elif method == 'dbscan':
                    n_clusters_found = len(np.unique(cluster_labels)) - (1 if -1 in cluster_labels else 0)
                    logger.info(f"DBSCAN clustering completed successfully on GPU. Found {n_clusters_found} clusters.")
                
                return cluster_labels
                
            except Exception as e:
                logger.warning(f"GPU {method} clustering failed: {e}. Falling back to CPU.")
        else:
            logger.warning(f"GPU not available for clustering: {gpu_msg}. Using CPU.")

    # CPU fallback
    try:
        logger.info(f"Performing {method} clustering on CPU...")
        
        if method == 'kmeans':
            kmeans_cpu = KMeans(
                n_clusters=n_clusters, 
                random_state=kwargs.get('random_state', 42), 
                n_init=kwargs.get('n_init', 10),
                init=kwargs.get('init', 'k-means++'),
                max_iter=kwargs.get('max_iter', 300),
                tol=kwargs.get('tol', 1e-4)
            )
            cluster_labels = kmeans_cpu.fit_predict(feature_matrix)
            logger.info(f"KMeans clustering completed successfully on CPU with {n_clusters} clusters.")
            
        elif method == 'dbscan':
            dbscan_cpu = DBSCAN(
                eps=kwargs.get('eps', 0.5), 
                min_samples=kwargs.get('min_samples', 5)
            )
            cluster_labels = dbscan_cpu.fit_predict(feature_matrix)
            n_clusters_found = len(np.unique(cluster_labels)) - (1 if -1 in cluster_labels else 0)
            logger.info(f"DBSCAN clustering completed successfully on CPU. Found {n_clusters_found} clusters.")
            
        else:
            logger.error(f"Unsupported clustering method: {method}. Choose 'kmeans' or 'dbscan'.")
            return None
            
    except Exception as e:
        logger.error(f"CPU {method} clustering failed: {e}")
        return None

    return cluster_labels

def calculate_cluster_quality_metrics(feature_matrix: np.ndarray, cluster_labels: np.ndarray, 
                                     use_gpu: bool = True):
    """
    Calculates clustering quality metrics with GPU acceleration support.

    Args:
        feature_matrix (np.ndarray): The feature matrix used for clustering.
        cluster_labels (np.ndarray): The cluster labels assigned to each sample.
        use_gpu (bool): Whether to use GPU acceleration if available.

    Returns:
        dict: A dictionary containing the calculated metrics.
    """
    logger.info("Calculating cluster quality metrics.")
    metrics = {}

    # Basic cluster statistics
    unique_labels = np.unique(cluster_labels)
    n_clusters = len(unique_labels)
    if -1 in unique_labels:  # DBSCAN noise points
        n_clusters -= 1

    if n_clusters < 2:
        logger.warning(f"Need at least 2 clusters for quality metrics. Found {n_clusters} clusters.")
        metrics['silhouette_score'] = np.nan
        metrics['davies_bouldin_index'] = np.nan
        return metrics

    if n_clusters >= len(feature_matrix) - 1:
        logger.warning(f"Too many clusters ({n_clusters}) for dataset size ({len(feature_matrix)}).")
        metrics['silhouette_score'] = np.nan
        metrics['davies_bouldin_index'] = np.nan
        return metrics

    # Handle noise points for DBSCAN
    if -1 in cluster_labels:
        non_noise_indices = cluster_labels != -1
        clean_features = feature_matrix[non_noise_indices]
        clean_labels = cluster_labels[non_noise_indices]
    else:
        clean_features = feature_matrix
        clean_labels = cluster_labels

    # Silhouette Score with GPU support
    try:
        if use_gpu and GPU_AVAILABLE:
            gpu_available, _ = check_gpu_availability()
            if gpu_available:
                try:
                    logger.info("Calculating Silhouette Score on GPU...")
                    clean_features_gpu = cp.asarray(clean_features, dtype=cp.float32)
                    clean_labels_gpu = cp.asarray(clean_labels, dtype=cp.int32)
                    
                    silhouette_avg_gpu = cu_silhouette_score(clean_features_gpu, clean_labels_gpu)
                    silhouette_avg = float(cp.asnumpy(silhouette_avg_gpu))
                    
                    metrics['silhouette_score'] = silhouette_avg
                    logger.info(f"Silhouette Score (GPU): {silhouette_avg:.4f}")
                except Exception as e:
                    logger.warning(f"GPU Silhouette Score calculation failed: {e}. Using CPU.")
                    raise  # Force CPU fallback
            else:
                raise Exception("GPU not available")
        else:
            raise Exception("GPU not requested or not available")
            
    except Exception:
        # CPU fallback for Silhouette Score
        try:
            silhouette_avg = silhouette_score(clean_features, clean_labels)
            metrics['silhouette_score'] = silhouette_avg
            logger.info(f"Silhouette Score (CPU): {silhouette_avg:.4f}")
        except Exception as e:
            logger.warning(f"Could not calculate Silhouette Score: {e}")
            metrics['silhouette_score'] = np.nan

    # Davies-Bouldin Index (CPU only - cuML doesn't have this metric)
    try:
        db_index = davies_bouldin_score(clean_features, clean_labels)
        metrics['davies_bouldin_index'] = db_index
        logger.info(f"Davies-Bouldin Index (CPU): {db_index:.4f}")
    except Exception as e:
        logger.warning(f"Could not calculate Davies-Bouldin Index: {e}")
        metrics['davies_bouldin_index'] = np.nan

    logger.info("Cluster quality metrics calculation complete.")
    return metrics

if __name__ == '__main__':
    # Test the module
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # Check GPU availability
    gpu_available, gpu_msg = check_gpu_availability()
    print(f"GPU Status for clustering: {gpu_msg}")
    