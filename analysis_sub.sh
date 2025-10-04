#!/bin/bash

# =========================================================================
# Slurm Script for Parallel Visualization Generation
# This script uses a job array to run the main_runner.py for each ROI.
# =========================================================================

# --- Specify Resources and Job Details (Mandatory) ---

#SBATCH --job-name=analysis_sub_array             # Name of the job
#SBATCH --output=slurm_logs/slurm_viz.%A_%a.out       # Output file (%A=job ID, %a=task ID)
#SBATCH --error=slurm_logs/slurm_viz.%A_%a.err        # Error file
#SBATCH --partition=hpc                      # Use a general partition since this part is not GPU-intensive
#SBATCH --nodes=1                            # Number of nodes per task
#SBATCH --ntasks-per-node=1                  # Number of tasks per node
#SBATCH --mem=8G                             # Request a reasonable amount of memory
#SBATCH --time=04:00:00                      # Maximum runtime (4 hours should be plenty)
#SBATCH --array=0-48                         # Create a job array for all 49 ROIs

# --- Define Job Array Parameters ---

# Get the ROI name for this specific task
ROIS_TO_PROCESS=(
    
    
    # Early Visual Cortex
    "Primary_Visual_Cortex_V1(EarlyVisualCortex)"
    "Second_Visual_Area_V2(EarlyVisualCortex)"
    "Third_Visual_Area_V3(EarlyVisualCortex)"
    "Fourth_Visual_Area_V4(EarlyVisualCortex)"
    # Dorsal Strea
    "V3A(DorsalStream)"
    "V3B(DorsalStream)"
    "V6(DorsalStream)"
    "V7(DorsalStream)"
    "V6A(DorsalStream)"
    "Intraparietal_Sulcus_IPS1(DorsalStream)"
    "Frontal_Eye_Fields_FEF(DorsalStream)"
    "Lateral_Intraparietal_Area_LIPd(DorsalStream)"
    "Anterior_Intraparietal_Area_AIP(DorsalStream)"
    # MT+ Comple
    "V3CD(MT+)"
    "MST(MT+)"
    "Middle_Temporal_Area_MT_V5(MT+)"
    "V4t(MT+)"
    "FST(MT+)"
    # Ventral Strea
    "V8(VentralStream)"
    "Ventral_Visual_Complex(VentralStream)"
    "PIT_Complex(VentralStream)"
    "Fusiform_Face_Complex(VentralStream)"
    "VMV1(VentralStream)"
    "VMV3(VentralStream)"
    "VMV2(VentralStream)"
    "LOC1(VentralStream)"
    "LOC2(VentralStream)"
    "LOC3(VentralStream)"
    "Parahippocampal_Cortex_PH(VentralStream)"
    "Retrosplenial_Cortex_RSC(VentralStream)"
    "PHA1(VentralStream)"
    "PHA2(VentralStream)"
    "PHA3(VentralStream)"

    # Mixed Dorsal + Ventral Stream Groups
    "Object_Recognition_and_Form_Analysis"
    "Motion_and_Stability_Detection"
    "Visuomotor_Action_Planning"
    "Integrated_Object_and_Motion_Processing"
    "Tool_and_Action_Execution"
    "Scene_and_Contextual_Processing"
    "Detailed_Visual_Feature_Processing"
    "Ventral_Stream_Processing"
    "Face_and_Dynamic_Social_Cues"
    "Social_Perception_and_Movement"
    "Dorsal_Stream_and_Action_Planning"
    "Aesthetic_and_Higher_Visual_Processing"
    "Spatial_Attention_and_Navigation"
    "Emotional_and_Social_Scene_Processing"
    "Integrated_Action_and_Scene_Context"
    "Spatial_and_Contextual_Reasoning"
    "Resource_and_Scene_Understanding"
    "Multisensory_Integration"
    "Temporal_and_Dynamic_Scene_Processing"
    # New specific mixed group
    "Visually_Guided_Grasping_AIP"
    "Place_and_Scene_Recognition"
    "Expanded_Spatial_Attention_and_Navigation"
    # Appended Groups based on variable
    "Activity_type"
    "Aesthetic_quality"
    "Clutter_Status"
    "Emotional_evocation"
    "Escape_route_assesment"
    "Exploration_drive"
    "Predator_hiding"
    "Resource_Availability"
    "Scene_type"
    "Smell_association"
    "Sound_prediction"
    "Temperature_feel"
    "Temporal_energy"
    "Viewer_inclusion"
) # Corrected: Added the missing closing parenthesis

ROI_NAME=${ROIS_TO_PROCESS[$SLURM_ARRAY_TASK_ID]}
SUBJECT_ID=1

# Create the directory for log files if it doesn't already exist
mkdir -p slurm_logs

# Load any necessary environment modules
# Fix: The CUDA module must be loaded *before* activating the conda environment
# to ensure the correct drivers are available.
module load cuda/12.2

# Activate the conda virtual environment
source /home/zul2s/miniconda3/bin/activate embeds-gpu

# Execute the Python runner script
# We pass the subject ID and the ROI name as arguments
python /home/zul2s/zstash/sthesis/gen/main_analysis.py "$SUBJECT_ID" "$ROI_NAME"

# Deactivate the virtual environment
conda deactivate