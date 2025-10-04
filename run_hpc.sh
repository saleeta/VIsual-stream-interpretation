#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=4:00:00
#SBATCH --job-name=enhanced_clustering
#SBATCH --output=enhanced_clustering_%j.out
#SBATCH --error=enhanced_clustering_%j.err

# Load required modules
module load cuda

# Set environment variables for memory management
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8

# Log system info
echo "Job started at: $(date)"
echo "Running on node: $(hostname)"
echo "GPU devices: $CUDA_VISIBLE_DEVICES"
nvidia-smi

# Run the enhanced clustering pipeline
cd /media/ext4-data/project_salain/thesis/thesis/nsd/nsd_extended
python run_enhanced_clustering.py

echo "Job completed at: $(date)"