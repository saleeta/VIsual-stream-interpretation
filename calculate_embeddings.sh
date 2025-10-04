#!/bin/bash

# =========================================================================
# Slurm Script for Parallel MDS and t-SNE Embedding Calculation
# This script uses a job array to run the Python script for each ROI in parallel.
# =========================================================================

# --- Specify Resources and Job Details (Mandatory) ---

#SBATCH --job-name=embeds_gen_array          # Name of the job
#SBATCH --output=slurm_logs/slurm_embeds.%A_%a.out    # Output file (%A=job ID, %a=task ID)
#SBATCH --error=slurm_logs/slurm_embeds.%A_%a.err     # Error file
#SBATCH --partition=hpc                      # Partition (queue) to use
#SBATCH --nodes=1                            # Number of nodes per task
#SBATCH --ntasks-per-node=1                  # Number of tasks per node
#SBATCH --mem=32G                            # NEW: Request 32 GB of memory per task
#SBATCH --time=12:00:00                      # Maximum runtime (12 hours)
#SBATCH --array=1-144                          # NEW: Create a job array of 6 tasks (1 for each ROI)

# --- Core Job Commands (Executed for Each Task) ---

# Create the directory for log files if it doesn't already exist
mkdir -p slurm_logs

# Load any necessary environment modules (e.g., CUDA)
module load cuda
module load python/3.10

# Activate the conda virtual environment
# This replaces the old 'source embeds/bin/activate' command
source /home/zul2s/miniconda3/bin/activate embeds-gpu

# Execute the Python script. The script will use the SLURM_ARRAY_TASK_ID
# environment variable, which is automatically set by the cluster,
# to determine which ROI to process.
#python /home/zul2s/zstash/sthesis/gen/embedding_calculator.py
python /home/zul2s/zstash/sthesis/gen/embedding_calculator.py

# Deactivate the virtual environment
conda deactivate
