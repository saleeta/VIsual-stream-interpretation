# config.py

import os
import time
import logging # Import logging here

# --- Project Root and Output Directories ---
# Assuming the script is run from the 'thesis' directory or its parent
# Adjust base_dir if your project structure is different
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')) # Adjust as needed to point to your 'thesis' directory or its parent


NSD_DATA_ROOT = "/home/zul2s/project_salain/thesis/thesis/hpc_data/data" # Path to nsddata, nsddata_stimuli, nsddata_betas
PROJ_DIR = os.path.join(BASE_DIR, 'nsddatapaper_rsa', 'NSD') # Your project-specific directory
CORE_DIR = "/home/zul2s/project_salain/thesis/thesis/nsd/nsd_extended" # Path to core utilities, if any
BETAS_DIR = os.path.join(PROJ_DIR, 'rsa') # Directory for RSA-related outputs, including betas
MODELS_DIR = os.path.join(PROJ_DIR, 'rsa', 'serialised_models') # For serialized models, if any
SEM_DIR = os.path.join(PROJ_DIR, 'derivatives', 'ecoset') # For semantic models, if any
DATA_DIR = "/home/zul2s/project_salain/thesis/thesis/hpc_data/output" # For semantic models, if any

#
# >>> ADD THIS LINE TO YOUR FILE <<<
#
# Path to VLM Features, which was previously hardcoded in main.py  
VLM_FEATURES_PATH = "/home/zul2s/project_salain/thesis/thesis/VLM_Features"
#
# >>> END OF LINE TO ADD <<<
#

# Output path for RDM analyses
RDM_OUTPUT_PATH = os.path.join(DATA_DIR, 'roi_analyses')
os.makedirs(RDM_OUTPUT_PATH, exist_ok=True) # Ensure output directory exists

# --- NSD Data Paths ---

EXP_DESIGN_FILE = os.path.join(NSD_DATA_ROOT, 'nsddata', 'experiments', 'nsd', 'nsd_expdesign.mat')
NSD_STIMINFO_FILE = '/media/ext4-data/project_salain/thesis/thesis/sthesis/gen/data/nsd_stim_info_merged.pkl' # Mounted from HPC
MASK_ROOT = os.path.join(NSD_DATA_ROOT, 'nsddata', 'ppdata') # Path to subject-specific ROI masks

# --- Experiment Parameters ---
N_SESSIONS = 40
N_SUBJECTS = 8 # As per your update, processing all 8 subjects

# --- NEW: Object Selection Configuration ---
# Options: 'largest_area', 'closest_to_center', 'highest_saliency_score'
OBJECT_SELECTION_CRITERION = 'largest_area' # Default criterion for selecting objects
# Note: 'highest_saliency_score' assumes a 'saliency' field under 'advanced_features' in VLM object features.
# Note: 'closest_to_center' requires 'bbox' field in VLM object features.
# Note: Objects with 'depth_meters' == 0 or 'estimated_mask_area_meters_squared' == 0 will be ignored.

# --- NEW: Broader Object Categories for Analysis ---
# This mapping defines how your FIXED_OBJECT_CATEGORIES are grouped.
# The keys are the new broad group names, and values are lists of original category names.
OBJECT_GROUPS = {
    "Humans": ["person"],
    "Animals": ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"],
    "Vehicles": ["bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "street sign", "stop sign", "parking meter"],
    "Food_and_Drink": ["bottle", "plate", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake"],
    "Furniture_and_Decor": ["teddy bear", "bench", "potted plant", "bed", "mirror", "dining table", "window", "desk", "toilet", "door", "vase", "clock"],
    "Electronics_and_Appliances": ["tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "blender", "hair drier"],
    "Accessories_and_Clothing": ["hat", "backpack", "umbrella", "shoe", "eye glasses", "handbag", "tie", "suitcase", "hair brush"],
    "Sports_and_Recreation": ["frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket"],
    "Tools_and_Household": ["scissors", "toothbrush", "book"]
}

# The names of the new object groups, in a desired order for iteration
OBJECT_GROUP_NAMES = [
    "Humans",
    "Animals",
    "Vehicles",
    "Food_and_Drink",
    "Furniture_and_Decor",
    "Electronics_and_Appliances",
    "Accessories_and_Clothing",
    "Sports_and_Recreation",
    "Tools_and_Household"
]


# --- ROI Definitions (HCP_MMP1 Atlas) ---
# This map comes directly from your notebook snippet
# Updated ROI_MAP and INVERTED_ROI_MAP for reference
ROI_MAP = {
    0: "other", 1: "V1", 2: "MST", 3: "V6", 4: "V2", 5: "V3", 6: "V4", 7: "V8",
    8: "4", 9: "3b", 10: "FEF", 11: "PEF", 12: "55b", 13: "V3A", 14: "RSC",
    15: "POS2", 16: "V7", 17: "IPS1", 18: "FFC", 19: "V3B", 20: "LO1",
    21: "LO2", 22: "PIT", 23: "MT", 24: "A1", 25: "PSL", 26: "SFL",
    27: "PCV", 28: "STV", 29: "7Pm", 30: "7m", 31: "POS1", 32: "23d",
    33: "v23ab", 34: "d23ab", 35: "31pv", 36: "5m", 37: "5mv", 38: "23c",
    39: "5L", 40: "24dd", 41: "24dv", 42: "7AL", 43: "SCEF", 44: "6ma",
    45: "7Am", 46: "7Pl", 47: "7PC", 48: "LIPv", 49: "VIP", 50: "MIP",
    51: "1", 52: "2", 53: "3a", 54: "6d", 55: "6mp", 56: "6v", 57: "p24pr",
    58: "33pr", 59: "a24pr", 60: "p32pr", 61: "a24", 62: "d32", 63: "8BM",
    64: "p32", 65: "10r", 66: "47m", 67: "8Av", 68: "8Ad", 69: "9m",
    70: "8BL", 71: "9p", 72: "10d", 73: "8C", 74: "44", 75: "45", 76: "47l",
    77: "a47r", 78: "6r", 79: "IFJa", 80: "IFJp", 81: "IFSp", 82: "IFSa",
    83: "p9-46v", 84: "46", 85: "a9-46v", 86: "9-46d", 87: "9a", 88: "10v",
    89: "a10p", 90: "10pp", 91: "11l", 92: "13l", 93: "OFC", 94: "47s",
    95: "LIPd", 96: "6a", 97: "i6-8", 98: "s6-8", 99: "43", 100: "OP4",
    101: "OP1", 102: "OP2-3", 103: "52", 104: "RI", 105: "PFcm", 106: "PoI2",
    107: "TA2", 108: "FOP4", 109: "MI", 110: "Pir", 111: "AVI", 112: "AAIC",
    113: "FOP1", 114: "FOP3", 115: "FOP2", 116: "PFt", 117: "AIP", 118: "EC",
    119: "PreS", 120: "H", 121: "ProS", 122: "PeEc", 123: "STGa", 124: "PBelt",
    125: "A5", 126: "PHA1", 127: "PHA3", 128: "STSda", 129: "STSdp", 130: "STSvp",
    131: "TGd", 132: "TE1a", 133: "TE1p", 134: "TE2a", 135: "TF", 136: "TE2p",
    137: "PHT", 138: "PH", 139: "TPOJ1", 140: "TPOJ2", 141: "TPOJ3", 142: "DVT",
    143: "PGp", 144: "IP2", 145: "IP1", 146: "IP0", 147: "PFop", 148: "PF",
    149: "PFm", 150: "PGi", 151: "PGs", 152: "V6A", 153: "VMV1", 154: "VMV3",
    155: "PHA2", 156: "V4t", 157: "FST", 158: "V3CD", 159: "LO3", 160: "VMV2",
    161: "31pd", 162: "31a", 163: "VVC", 164: "25", 165: "s32", 166: "pOFC",
    167: "PoI1", 168: "Ig", 169: "FOP5", 170: "p10p", 171: "p47r", 172: "TGv",
    173: "MBelt", 174: "LBelt", 175: "A4", 176: "STSva", 177: "TE1m", 178: "PI",
    179: "a32pr", 180: "p24"
}

# Inverted map for convenience
INVERTED_ROI_MAP = {v: k for k, v in ROI_MAP.items()}

# Your specific ROI groups for analysis, with added regions
ROI_GROUPS = [
    # Early Visual Cortex
    [1],        # V1
    [4],        # V2
    [5],        # V3
    [6],        # V4

    # Dorsal Stream (New regions added: FEF, LIPd, AIP)
    [13],       # V3A
    [19],       # V3B
    [3],        # V6
    [16],       # V7
    [152],      # V6A
    [17],       # IPS1
    [10],       # FEF
    [95],       # LIPd
    [117],      # AIP

    # MT+ Complex
    [158],      # V3CD
    [2],        # MST
    [23],       # MT/V5
    [156],      # V4t
    [157],      # FST

    # Ventral Stream (New regions added: RSC, PHA1, PHA2, PHA3)
    [7],        # V8
    [163],      # VVC
    [22],       # PIT_Complex
    [18],       # FFC
    [153],      # VMV1
    [154],      # VMV3
    [160],      # VMV2
    [20],       # LO1
    [21],       # LO2
    [159],      # LO3
    [138],      # PH
    [14],       # RSC
    [126],      # PHA1
    [155],      # PHA2
    [127],      # PHA3

    # Mixed Dorsal + Ventral Stream Groups (with new and updated combinations)
    [20, 21, 159],
    [2, 23, 156, 157, 158],
    [17, 20, 21, 159],
    [6, 7, 18, 22, 153, 154, 160, 163, 20, 21, 159, 17, 2, 23, 158, 156, 157],
    [17],
    [138],
    [7, 18, 20, 21, 159, 22, 153, 154, 160, 163],
    [6, 7, 18, 20, 21, 159, 22, 153, 154, 160, 163],
    [18, 23],
    [23],
    [5, 13, 19, 3, 16, 152, 17, 2, 23, 158, 156, 157],
    [7, 18, 22, 153, 154, 160, 163],
    [13, 19, 3, 16, 152, 17],
    [7, 18, 22, 138, 153, 154, 160, 163, 2, 23],
    [13, 19, 3, 16, 152, 17, 20, 21, 159, 138],
    [17, 138],
    [20, 21, 159, 138],
    [17, 23],
    [2, 23, 158, 156, 157, 17, 7, 22, 153, 154, 160, 163],
    # New specific mixed groups
    [17, 117, 20, 21, 159], # Visually-Guided Grasping (LOC -> AIP/IPS1)
    [138, 14, 126, 155, 127], # Place and Scene Recognition (PHC subregions + RSC)
    [13, 19, 3, 16, 152, 17, 14, 10, 95], # Expanded Spatial Attention and Navigation (Parietal + Frontal)

    # Appended Groups based on variables
    [5, 19, 16, 2, 23, 156, 157, 163, 22, 18, 154, 20, 21, 159, 138, 155, 118, 123], # Activity_type
    [19, 16, 17, 95, 158, 2, 23, 157, 163, 18, 153, 154, 20, 159, 138, 118, 123], # Aesthetic_quality
    [4, 5, 13, 19, 157, 163, 153, 154, 159, 138, 155], # Clutter_Status
    [16, 2, 23, 157, 163, 20, 159, 138], # Emotional_evocation
    [19, 16, 2, 23, 156, 163, 18, 154, 159, 138], # Escape_route_assesment
    [19, 17, 158, 163, 153, 154, 20, 138, 126, 155, 118, 123], # Exploration_drive
    [16, 17, 158, 163], # Predator_hiding
    [158, 23, 156, 154, 20, 155], # Resource_Availability
    [19, 23, 156, 163, 153, 154, 20, 138, 126], # Scene_type
    [19, 23, 156, 157, 163, 18, 154, 20, 159, 138, 118, 123], # Smell_association
    [4, 19, 152, 23, 156, 157, 7, 163, 18, 154, 20, 159, 138, 118, 123], # Sound_prediction
    [158, 23, 156, 157, 7, 163, 154, 20, 21, 159, 138, 126, 155], # Temperature_feel
    [16, 2, 23, 156, 157, 7, 18, 20, 159, 138, 21], # Temporal_energy
    [16, 2, 23, 7, 20, 138, 118] # Viewer_inclusion
]

# Names for your ROI groups, with added regions
ROI_GROUP_NAMES = [
    # Early Visual Cortex
    "Primary_Visual_Cortex_V1(EarlyVisualCortex)",
    "Second_Visual_Area_V2(EarlyVisualCortex)",
    "Third_Visual_Area_V3(EarlyVisualCortex)",
    "Fourth_Visual_Area_V4(EarlyVisualCortex)",

    # Dorsal Stream
    "V3A(DorsalStream)",
    "V3B(DorsalStream)",
    "V6(DorsalStream)",
    "V7(DorsalStream)",
    "V6A(DorsalStream)",
    "Intraparietal_Sulcus_IPS1(DorsalStream)",
    "Frontal_Eye_Fields_FEF(DorsalStream)",
    "Lateral_Intraparietal_Area_LIPd(DorsalStream)",
    "Anterior_Intraparietal_Area_AIP(DorsalStream)",

    # MT+ Complex
    "V3CD(MT+)",
    "MST(MT+)",
    "Middle_Temporal_Area_MT_V5(MT+)",
    "V4t(MT+)",
    "FST(MT+)",

    # Ventral Stream
    "V8(VentralStream)",
    "Ventral_Visual_Complex(VentralStream)",
    "PIT_Complex(VentralStream)",
    "Fusiform_Face_Complex(VentralStream)",
    "VMV1(VentralStream)",
    "VMV3(VentralStream)",
    "VMV2(VentralStream)",
    "LOC1(VentralStream)",
    "LOC2(VentralStream)",
    "LOC3(VentralStream)",
    "Parahippocampal_Cortex_PH(VentralStream)",
    "Retrosplenial_Cortex_RSC(VentralStream)",
    "PHA1(VentralStream)",
    "PHA2(VentralStream)",
    "PHA3(VentralStream)",

    # Mixed Dorsal + Ventral Stream Groups
    "Object_Recognition_and_Form_Analysis",
    "Motion_and_Stability_Detection",
    "Visuomotor_Action_Planning",
    "Integrated_Object_and_Motion_Processing",
    "Tool_and_Action_Execution",
    "Scene_and_Contextual_Processing",
    "Detailed_Visual_Feature_Processing",
    "Ventral_Stream_Processing",
    "Face_and_Dynamic_Social_Cues",
    "Social_Perception_and_Movement",
    "Dorsal_Stream_and_Action_Planning",
    "Aesthetic_and_Higher_Visual_Processing",
    "Spatial_Attention_and_Navigation",
    "Emotional_and_Social_Scene_Processing",
    "Integrated_Action_and_Scene_Context",
    "Spatial_and_Contextual_Reasoning",
    "Resource_and_Scene_Understanding",
    "Multisensory_Integration",
    "Temporal_and_Dynamic_Scene_Processing",
    # New specific mixed groups
    "Visually_Guided_Grasping_AIP",
    "Place_and_Scene_Recognition",
    "Expanded_Spatial_Attention_and_Navigation",

    # Appended Groups based on variables
    "Activity_type",
    "Aesthetic_quality",
    "Clutter_Status",
    "Emotional_evocation",
    "Escape_route_assesment",
    "Exploration_drive",
    "Predator_hiding",
    "Resource_Availability",
    "Scene_type",
    "Smell_association",
    "Sound_prediction",
    "Temperature_feel",
    "Temporal_energy",
    "Viewer_inclusion"
]

# --- Logging Configuration ---
LOG_FILE = os.path.join(CORE_DIR, 'rsa_pipeline.log')
LOG_LEVEL = 'DEBUG' # <--- Set to DEBUG here for verbose logging

print(f"Configuration loaded. Project base directory: {BASE_DIR}")
print(f"RDM outputs will be saved to: {RDM_OUTPUT_PATH}")
