# feature_processing.py

import os
import pandas as pd
import numpy as np
from collections import defaultdict
import logging
import json
from data_loader import load_nsd_stim_info
import config

# Configure logging for this module
logger = logging.getLogger(__name__)

# --- Fixed Set of Object Categories ---
FIXED_OBJECT_CATEGORIES = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane",
    6: "bus", 7: "train", 8: "truck", 9: "boat", 10: "traffic light",
    11: "fire hydrant", 12: "street sign", 13: "stop sign", 14: "parking meter",
    15: "bench", 16: "bird", 17: "cat", 18: "dog", 19: "horse",
    20: "sheep", 21: "cow", 22: "elephant", 23: "bear", 24: "zebra",
    25: "giraffe", 26: "hat", 27: "backpack", 28: "umbrella", 29: "shoe",
    30: "eye glasses", 31: "handbag", 32: "tie", 33: "suitcase", 34: "frisbee",
    35: "skis", 36: "snowboard", 37: "sports ball", 38: "kite", 39: "baseball bat",
    40: "baseball glove", 41: "skateboard", 42: "surfboard", 43: "tennis racket",
    44: "bottle", 45: "plate", 46: "wine glass", 47: "cup", 48: "fork",
    49: "knife", 50: "spoon", 51: "bowl", 52: "banana", 53: "apple",
    54: "sandwich", 55: "orange", 56: "broccoli", 57: "carrot", 58: "hot dog",
    59: "pizza", 60: "donut", 61: "cake", 62: "chair", 63: "couch",
    64: "potted plant", 65: "bed", 66: "mirror", 67: "dining table", 68: "window",
    69: "desk", 70: "toilet", 71: "door", 72: "tv", 73: "laptop",
    74: "mouse", 75: "remote", 76: "keyboard", 77: "cell phone",
    78: "microwave", 79: "oven", 80: "toaster", 81: "sink", 82: "refrigerator",
    83: "blender", 84: "book", 85: "clock", 86: "vase", 87: "scissors",
    88: "teddy bear", 89: "hair drier", 90: "toothbrush", 91: "hair brush"
}

FIXED_OBJECT_CATEGORY_NAMES = [name for id, name in sorted(FIXED_OBJECT_CATEGORIES.items())]

# --- VLM Features and Mappings ---
VLM_FEATURES = [
    # Object-Level Features
    'occlusion_status', 'stability_status', 'reachability', 'shape_type',
    'hand_size_compatibility', 'material_hardness', 'weapon_potential',
    'object_importance', 'contextual_appropriateness', 'recognizability',
    'surface_finish', 'apparent_gender', 'apparent_age',
    'healthiness', 'meal_association', 'social_status_indicator',
    'weight_grams', 'speed_mps',
    'depth_meters', 'estimated_bbox_area_meters_squared',
    # Scene-Level Features
    'clutter_status', 'scene_type', 'time_of_day', 'activity_type',
    'aesthetic_quality', 'viewer_inclusion', 'emotional_evocation',
    'exploration_drive', 'predator_hiding', 'resource_availability',
    'sound_prediction', 'smell_association', 'temperature_feel',
    'escape_route_assessment', 'temporal_energy',
    'action_speed_classification', 'action_directionality', 'biological_motion_presence',
    'apparent_effort_level', 'tool_object_interaction', 'predicted_sound_loudness',
    'predicted_sound_source_type', 'predicted_sound_abruptness',
    'event_progression_stage', 'implied_causality', 'motion_blur_presence'
]

CATEGORICAL_MAPPINGS = {
    'occlusion_status': {'Fully visible': 0, 'Partially occluded': 1, 'Heavily occluded': 2, 'Cannot determine': np.nan, 'Not applicable': np.nan},
    'stability_status': {'Stable/grounded': 0, 'Falling/in motion': 1, 'Precariously balanced/unstable': 2, 'Cannot determine': np.nan},
    'reachability': {'Reachable': 0, 'Not reachable': 1, 'Ambiguous': np.nan, 'Not applicable': np.nan},
    'shape_type': {'Elongated': 0, 'Rounded': 1, 'Neither': np.nan},
    'hand_size_compatibility': {'Yes, hand-sized': 0, 'Too large': 1, 'Too small': 2, 'Not applicable': np.nan},
    'material_hardness': {'Hard/rigid': 0, 'Soft/flexible': 1, 'Cannot determine': np.nan},
    'weapon_potential': {'Yes, weapon potential': 0, 'No weapon potential': 1, 'Unclear': np.nan},
    'object_importance': {'Main subject': 0, 'Secondary element': 1, 'Background object': 2},
    'contextual_appropriateness': {'Contextually appropriate': 0, 'Out of place': 1, 'Ambiguous': np.nan},
    'recognizability': {'Immediately recognizable': 0, 'Somewhat recognizable': 1, 'Difficult to recognize': 2, 'Unrecognizable': np.nan},
    'surface_finish': {'Shiny/smooth': 0, 'Rough/textured': 1, 'Mixed textures': 2, 'Cannot determine': np.nan},
    'apparent_gender': {'Female': 0, 'Male': 1, 'Cannot determine': np.nan, 'Not a person': np.nan, 'Not applicable': np.nan},
    'apparent_age': {'Child': 0, 'Adult': 1, 'Cannot determine': np.nan, 'Not a person': np.nan, 'Not applicable': np.nan},
    'social_status_indicator': {'High status': 0, 'Middle status': 1, 'Low status': 2, 'No status implication': np.nan},
    'healthiness': {'Very healthy': 0, 'Healthy': 1, 'Neutral': 2, 'Unhealthy': 3, 'Very unhealthy': 4, 'Not food': np.nan},
    'meal_association': {'Breakfast': 0, 'Lunch': 1, 'Dinner': 2, 'Snack': 3, 'Dessert': 4, 'Any meal': 5, 'Not food': np.nan},
    'clutter_status': {'organized': 0, 'cluttered': 1},
    'scene_type': {'indoor': 0, 'cityscape': 1, 'scenery': 2, 'undetermined': np.nan},
    'time_of_day': {'day': 0, 'night': 1, 'undetermined': np.nan},
    'activity_type': {
        'Scene-only (no visible action)': 0, 'Manipulative/Tool Use': 1, 'Locomotion/Movement': 2, 'Social/Interaction': 3,
        'Precision Tasks': 4, 'Passive/Resting': 5, 'Sports-related': 6
    },
    'aesthetic_quality': {'Highly appealing': 0, 'Moderately appealing': 1, 'Average': 2, 'Poor quality': 3},
    'viewer_inclusion': {'Highly inclusive': 0, 'Somewhat inclusive': 1, 'Detached/observational': 2},
    'emotional_evocation': {
        'Joy': 0, 'Awe': 1, 'Excitement': 2, 'Tranquility': 3, 'Nostalgia': 4,
        'Melancholy': 5, 'Tension': 6, 'Comfort': 7, 'Curiosity': 8, 'Neutral': 9
    },
    'exploration_drive': {'Must explore': 0, 'Somewhat curious': 1, 'Satisfied with view': 2, 'Want to leave': 3},
    'predator_hiding': {'Perfect hiding': 0, 'Good hiding': 1, 'Some hiding': 2, 'Poor hiding': 3, 'No hiding': 4},
    'resource_availability': {'Very abundant': 0, 'Adequate': 1, 'Scarce': 2, 'Very scarce': 3, 'Cannot determine': np.nan},
    'sound_prediction': {
        'Silent': 0, 'Nature sounds': 1, 'Human chatter': 2,
        'Traffic/machinery': 3, 'Music': 4, 'Mixed noise': 5
    },
    'smell_association': {
        'Fresh/clean': 0, 'Food aromas': 1, 'Nature/outdoors': 2,
        'Chemical/artificial': 3, 'Musty/old': 4, 'Unpleasant': 5
    },
    'temperature_feel': {'Very hot': 0, 'Warm': 1, 'Comfortable': 2, 'Cool': 3, 'Cold': 4, 'Freezing': 5},
    'escape_route_assessment': {'Multiple easy exits': 0, 'One clear exit': 1, 'Difficult to exit': 2, 'Trapped': 3},
    'temporal_energy': {'Just happened': 0, 'Happening now': 1, 'About to happen': 2, 'Nothing happening': 3},
    'action_speed_classification': {'very_slow': 0, 'slow': 1, 'moderate': 2, 'fast': 3, 'very_fast': 4, 'stationary': np.nan, 'not_applicable': np.nan},
    'action_directionality': {'towards_viewer': 0, 'away_from_viewer': 1, 'lateral_circular': 2, 'stationary': np.nan, 'not_applicable': np.nan},
    'biological_motion_presence': {'biological': 0, 'non_biological': 1, 'static': np.nan, 'not_applicable': np.nan},
    'apparent_effort_level': {'none': 0, 'low': 1, 'moderate': 2, 'high': 3, 'very_high': 4, 'not_applicable': np.nan},
    'tool_object_interaction': {'yes': 0, 'no': 1, 'not_applicable': np.nan},
    'predicted_sound_loudness': {'very_quiet': 0, 'quiet': 1, 'moderate': 2, 'loud': 3, 'very_loud': 4, 'silent': np.nan, 'not_applicable': np.nan},
    'predicted_sound_source_type': {'human_vocalization': 0, 'animal_sound': 1, 'natural_phenomenon': 2, 'mechanical_noise': 3, 'music': 4, 'other': np.nan, 'silent': np.nan, 'not_applicable': np.nan},
    'predicted_sound_abruptness': {'abrupt': 0, 'sustained': 1, 'mixed': 2, 'silent': np.nan, 'not_applicable': np.nan},
    'event_progression_stage': {'beginning': 0, 'in_progress': 1, 'finished': 2, 'static': np.nan, 'not_applicable': np.nan},
    'implied_causality': {'yes': 0, 'no': 1, 'ambiguous': np.nan},
    'motion_blur_presence': {'yes': 0, 'no': 1}
}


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

OBJECT_QUESTIONS = {
    'occlusion_status': 'What is the occlusion status of the object?',
    'stability_status': 'What is the stability status of the object?',
    'reachability': 'What is the reachability of the object?',
    'shape_type': 'What is the shape type of the object?',
    'hand_size_compatibility': 'Is the object hand-sized?',
    'material_hardness': 'What is the material hardness of the object?',
    'weapon_potential': 'Could this object be used as a weapon?',
    'object_importance': 'How important is this object in the image?',
    'contextual_appropriateness': 'Is the object contextually appropriate?',
    'recognizability': 'How recognizable is the object?',
    'surface_finish': 'What is the apparent surface finish of the object?',
    'apparent_gender': 'What is the apparent gender of the person?',
    'apparent_age': 'What is the apparent age of the person?',
    'healthiness': 'How healthy does the food appear?',
    'meal_association': 'What meal is this food associated with?',
    'social_status_indicator': 'Does the object indicate social status?',
    'weight_grams': 'What is the approximate weight of the object in grams?',
    'speed_mps': 'What is the approximate speed of the object in meters per second?',
    # NEW: Add depth and estimated size features
    'depth_meters': 'What is the depth of the object in meters?',
    'estimated_bbox_area_meters_squared': 'What is the estimated bounding box area of the object in meters squared?'
}

SCENE_QUESTIONS = {
    'clutter_status': 'What is the clutter status of the scene?',
    'scene_type': 'Is this a scenery, a cityscape, or an indoor setting? Choose one: scenery / cityscape / indoor / undetermined.',
    'time_of_day': 'Is this image taken during the day or at night? Choose one: day / night / undetermined.',
    'activity_type': 'Which category best describes the main activity: Manipulative/Tool Use, Locomotion/Movement, Social/Interaction, Precision Tasks, Passive/Resting, Sports-related, or Scene-only (no visible action)?',
    'aesthetic_quality': 'Evaluate the visual appeal (composition, color, clarity). Choose one: Highly appealing / Moderately appealing / Average / Poor quality.',
    'viewer_inclusion': 'Does the camera angle make the viewer feel part of the scene or a distant observer? Choose one: Highly inclusive / Somewhat inclusive / Detached/observational.',
    'emotional_evocation': 'What is the strongest emotion this image evokes? Choose one: Joy / Awe / Excitement / Tranquility / Nostalgia / Melancholy / Tension / Comfort / Curiosity / Neutral.',
    'exploration_drive': 'How much does this scene make you want to explore? Choose one: Must explore / Somewhat curious / Satisfied with view / Want to leave.',
    'predator_hiding': 'How well could a predator hide here? Choose one: Perfect hiding / Good hiding / Some hiding / Poor hiding / No hiding.',
    'resource_availability': 'How abundant do resources (food, water, shelter) appear? Choose one: Very abundant / Adequate / Scarce / Very scarce / Cannot determine.',
    'sound_prediction': 'What would be the dominant sound? Choose one: Silent / Nature sounds / Human chatter / Traffic/machinery / Music / Mixed noise.',
    'smell_association': 'What would this scene most likely smell like? Choose one: Fresh/clean / Food aromas / Nature/outdoors / Chemical/artificial / Musty/old / Unpleasant.',
    'temperature_feel': 'What temperature does this scene suggest? Choose one: Very hot / Warm / Comfortable / Cool / Cold / Freezing.',
    'escape_route_assessment': 'How easy would it be to exit this scene quickly? Choose one: Multiple easy exits / One clear exit / Difficult to exit / Trapped.',
    'temporal_energy': 'Does this scene feel like something just happened, is happening now, or is about to happen? Choose one: Just happened / Happening now / About to happen / Nothing happening.',
    'action_speed_classification': 'How fast is the main activity or movement in this image? Choose one: very_slow / slow / moderate / fast / very_fast / stationary / not_applicable.',
    'action_directionality': 'Is the primary direction of the main activity/movement towards the viewer, away from the viewer, or lateral/circular? Choose one: towards_viewer / away_from_viewer / lateral_circular / stationary / not_applicable.',
    'biological_motion_presence': 'Does this image primarily depict biological motion (e.g., human or animal movement) or non-biological motion (e.g., car, water)? Choose one: biological / non_biological / static / not_applicable.',
    'apparent_effort_level': 'How much physical effort does the main activity appear to require? Choose one: none / low / moderate / high / very_high / not_applicable.',
    'tool_object_interaction': 'Does the main activity involve direct interaction with a tool or a manipulable object? Choose one: yes / no / not_applicable.',
    'predicted_sound_loudness': 'If sound is predicted from this scene, how loud would it be? Choose one: very_quiet / quiet / moderate / loud / very_loud / silent / not_applicable.',
    'predicted_sound_source_type': 'If sound is predicted, what is its primary source? Choose one: human_vocalization / animal_sound / natural_phenomenon / mechanical_noise / music / other / silent / not_applicable.',
    'predicted_sound_abruptness': 'If sound is predicted, would it be abrupt/percussive or sustained/continuous? Choose one: abrupt / sustained / mixed / silent / not_applicable.',
    'event_progression_stage': 'Does the scene look like an event is just starting, in progress, or just finished? Choose one: beginning / in_progress / finished / static / not_applicable.',
    'implied_causality': 'Does the scene imply a direct cause-and-effect relationship (something happened because of something else, or will happen due to something)? Choose one: yes / no / ambiguous.',
    'motion_blur_presence': 'Is there noticeable motion blur in the image? Choose one: yes / no.',
}


# Validate feature consistency
defined_vlm_features_set = set(VLM_FEATURES)
combined_question_features_set = set(list(OBJECT_QUESTIONS.keys()) + list(SCENE_QUESTIONS.keys()))
if defined_vlm_features_set != combined_question_features_set:
    logger.warning("Mismatch between VLM_FEATURES and combined OBJECT_QUESTIONS/SCENE_QUESTIONS keys.")
    logger.warning(f"Features in VLM_FEATURES but not in questions: {defined_vlm_features_set - combined_question_features_set}")
    logger.warning(f"Features in questions but not in VLM_FEATURES: {combined_question_features_set - defined_vlm_features_set}")

logger.info(f"Defined {len(OBJECT_QUESTIONS)} object-level and {len(SCENE_QUESTIONS)} scene-level features.")

# --- Utility Functions ---
def bin_numerical_feature(series: pd.Series, bins: int = 3, labels: list = None, include_lowest: bool = True):
    """Bins a numerical pandas Series into discrete categories."""
    valid_data = series.dropna()
    if valid_data.empty:
        return pd.Series(np.nan, index=series.index)

    try:
        binned_series = pd.cut(valid_data, bins=bins, labels=labels,
                              include_lowest=include_lowest, right=True)
        return binned_series.reindex(series.index)
    except ValueError as e:
        logger.error(f"Error during binning: {e}")
        return pd.Series(np.nan, index=series.index)

def load_vlm_annotations(vlm_annotations_path: str):
    """Loads VLM annotations from a JSON file."""
    logger.info(f"Loading VLM annotations from: {vlm_annotations_path}")
    try:
        with open(vlm_annotations_path, 'r') as f:
            vlm_anns = json.load(f)

        if not isinstance(vlm_anns, list) or (vlm_anns and not isinstance(vlm_anns[0], dict)):
            raise TypeError("VLM annotations expected to be a list of image entry dictionaries.")

        logger.info("VLM annotations loaded successfully.")
        return vlm_anns
    except FileNotFoundError:
        logger.error(f"VLM annotations file not found at {vlm_annotations_path}")
        return None
    except Exception as e:
        logger.error(f"Error loading VLM annotations: {e}")
        return None

def select_representative_object_by_feature(objects_data_for_image: list, feature_name: str, nsd_id: int):
    """
    Selects the single most representative object for a given feature based on a hierarchy of rules.

    Args:
        objects_data_for_image (list): List of all VLM-annotated objects for a single image.
        feature_name (str): The specific object feature to prioritize.
        nsd_id (int): The NSD image ID for logging purposes.

    Returns:
        dict or None: The dictionary of VLM features for the selected object, or None if no object is found.
    """
    if not objects_data_for_image:
        return None
    
    valid_objects = []
    for obj in objects_data_for_image:
        object_depth = obj.get('advanced_features', {}).get('depth_meters')
        object_weight_grams = obj.get('vlm_features', {}).get('weight_grams')
        
        # A value of 0 for these features is considered invalid and should be filtered out
        if object_depth is not None and object_depth == 0:
            continue
        if object_weight_grams is not None and object_weight_grams == 0:
            continue
        
        valid_objects.append(obj)
    
    if not valid_objects:
        logger.debug(f"No valid objects found after filtering for NSD ID {nsd_id}.")
        return None

    # Implement feature-specific prioritization logic
    
    # Rule 3a: Food-related features -> prioritize food objects
    food_features = ['meal_association', 'healthiness']
    if feature_name in food_features:
        food_objects = [obj for obj in valid_objects if obj.get('category_name') in config.OBJECT_GROUPS['Food_and_Drink']]
        if food_objects:
            valid_objects = food_objects
            logger.debug(f"Prioritizing food objects for feature '{feature_name}' on NSD ID {nsd_id}.")

    # Rule 3b: Person-related features -> prioritize human objects
    person_features = ['apparent_gender', 'apparent_age']
    if feature_name in person_features:
        person_objects = [obj for obj in valid_objects if obj.get('category_name') in config.OBJECT_GROUPS['Humans']]
        if person_objects:
            valid_objects = person_objects
            logger.debug(f"Prioritizing person objects for feature '{feature_name}' on NSD ID {nsd_id}.")
    
    # Rule 3c: General object properties -> exclude humans and animals
    non_human_animal_features = ['surface_finish', 'material_hardness', 'hand_size_compatibility', 'shape_type']
    if feature_name in non_human_animal_features:
        non_h_a_objects = [
            obj for obj in valid_objects
            if obj.get('category_name') not in config.OBJECT_GROUPS['Humans'] and
               obj.get('category_name') not in config.OBJECT_GROUPS['Animals']
        ]
        if non_h_a_objects:
            valid_objects = non_h_a_objects
            logger.debug(f"Excluding humans and animals for feature '{feature_name}' on NSD ID {nsd_id}.")
    
    # --- Apply General Prioritization Rules (1 & 2) ---

    # Rule 1: Prioritize by 'object_importance' ('Main subject')
    main_subjects = [obj for obj in valid_objects if obj.get('vlm_features', {}).get('object_importance') == 'Main subject']
    
    final_candidates = main_subjects if main_subjects else valid_objects
    
    if len(final_candidates) == 1:
        # If there's only one candidate, return it
        selected_object = final_candidates[0]
    else:
        # Rule 2 (Tie-breaker or no 'Main subject'): Use VLM saliency score
        # Find the object with the highest saliency score
        highest_saliency_score = -np.inf
        selected_object = None
        
        for obj in final_candidates:
            saliency_score = obj.get('advanced_features', {}).get('saliency', -np.inf)
            if saliency_score > highest_saliency_score:
                highest_saliency_score = saliency_score
                selected_object = obj

    if selected_object:
        # Combine vlm_features and advanced_features
        combined_features = selected_object.get('vlm_features', {}).copy()
        combined_features.update(selected_object.get('advanced_features', {}))
        return combined_features
    
    return None


def _get_valid_objects(objects_data_for_image: list, nsd_id: int):
    """Filters out objects with invalid data (e.g., depth=0)."""
    valid_objects = []
    for obj in objects_data_for_image:
        # Filter out objects with zero depth or area, which indicates bad data
        if obj.get('advanced_features', {}).get('depth_meters', -1) == 0:
            continue
        if obj.get('advanced_features', {}).get('estimated_mask_area_meters_squared', -1) == 0:
            continue
        valid_objects.append(obj)
    if not valid_objects:
        logger.debug(f"No valid objects found after filtering for NSD ID {nsd_id}.")
    return valid_objects

def _select_by_vlm_importance(valid_objects: list):
    """Selects by 'object_importance' with saliency as a tie-breaker."""
    if not valid_objects:
        return None
    
    main_subjects = [obj for obj in valid_objects if obj.get('vlm_features', {}).get('object_importance') == 'Main subject']
    candidates = main_subjects if main_subjects else valid_objects
    
    # Tie-breaker: highest saliency score
    return max(candidates, key=lambda obj: obj.get('advanced_features', {}).get('saliency', -1))

def _select_by_highest_saliency(valid_objects: list):
    """Selects the object with the highest saliency score."""
    if not valid_objects:
        return None
    return max(valid_objects, key=lambda obj: obj.get('advanced_features', {}).get('saliency', -1))

def _select_by_largest_area(valid_objects: list):
    """Selects the object with the largest bounding box area."""
    if not valid_objects:
        return None
    return max(valid_objects, key=lambda obj: obj.get('advanced_features', {}).get('estimated_bbox_area_meters_squared', -1))

def _select_by_closest_to_center(valid_objects: list, image_dims=(425, 425)):
    """Selects the object with a bounding box closest to the image center."""
    if not valid_objects:
        return None
    
    center_x, center_y = image_dims[1] / 2, image_dims[0] / 2
    
    min_dist = float('inf')
    chosen_object = None
    
    for obj in valid_objects:
        bbox = obj.get('bbox')
        if not bbox:
            continue
        obj_center_x = bbox[0] + bbox[2] / 2
        obj_center_y = bbox[1] + bbox[3] / 2
        dist = np.sqrt((obj_center_x - center_x)**2 + (obj_center_y - center_y)**2)
        if dist < min_dist:
            min_dist = dist
            chosen_object = obj
            
    return chosen_object if chosen_object else (valid_objects[0] if valid_objects else None)

# --- REVISED MAIN TRANSFORMATION FUNCTION ---

def transform_vlm_annotations_to_object_feature_matrices(vlm_annotations_list_of_dicts: list, 
                                                         sampled_nsd_ids: np.ndarray,
                                                         selection_criterion: str):
    """
    Transforms raw VLM annotations into object-level feature matrices using a specified selection criterion.
    """
    logger.info(f"Transforming VLM annotations with selection criterion: '{selection_criterion}'")
    
    stim_info_df = load_nsd_stim_info()
    coco_to_nsd_map = pd.Series(stim_info_df.nsdId.values, index=stim_info_df.cocoId).to_dict()

    processed_images_data = {}
    sampled_nsd_ids_set = set(sampled_nsd_ids)
    
    filtered_vlm_annotations = [
        entry for entry in vlm_annotations_list_of_dicts 
        if coco_to_nsd_map.get(entry.get('image_id')) in sampled_nsd_ids_set
    ]

    for image_entry in filtered_vlm_annotations:
        nsd_id = coco_to_nsd_map.get(image_entry['image_id'])
        if nsd_id is None: continue

        objects_for_image = image_entry.get('object_features', [])
        valid_objects = _get_valid_objects(objects_for_image, nsd_id)
        
        selected_obj = None
        if selection_criterion == 'vlm_importance':
            selected_obj = _select_by_vlm_importance(valid_objects)
        elif selection_criterion == 'highest_saliency_score':
            selected_obj = _select_by_highest_saliency(valid_objects)
        elif selection_criterion == 'largest_area':
            selected_obj = _select_by_largest_area(valid_objects)
        elif selection_criterion == 'closest_to_center':
            selected_obj = _select_by_closest_to_center(valid_objects)
        else:
            raise ValueError(f"Unknown selection criterion: {selection_criterion}")
        
        processed_images_data[nsd_id] = {
            'scene_features': image_entry.get('scene_features', {}),
            'selected_object': selected_obj
        }

    feature_matrices = {}
    for feature_name in OBJECT_QUESTIONS.keys():
        feature_df = pd.DataFrame(index=FIXED_OBJECT_CATEGORY_NAMES, columns=sampled_nsd_ids, dtype=object)
        for nsd_id in sampled_nsd_ids:
            image_data = processed_images_data.get(nsd_id)
            if not image_data or not image_data.get('selected_object'):
                continue
            
            sel_obj = image_data['selected_object']
            obj_cat = sel_obj.get('category_name')
            
            if obj_cat in feature_df.index:
                # Handle features from different sources
                if feature_name in ['depth_meters', 'estimated_bbox_area_meters_squared']:
                    feature_value = sel_obj.get('advanced_features', {}).get(feature_name)
                else:
                    feature_value = sel_obj.get('vlm_features', {}).get(feature_name)
                    
                if feature_name in CATEGORICAL_MAPPINGS:
                    feature_df.loc[obj_cat, nsd_id] = CATEGORICAL_MAPPINGS[feature_name].get(feature_value, np.nan)
                else:
                    try:
                        feature_df.loc[obj_cat, nsd_id] = float(feature_value)
                    except (ValueError, TypeError):
                        feature_df.loc[obj_cat, nsd_id] = np.nan
        
        if feature_name not in CATEGORICAL_MAPPINGS:
            feature_df = feature_df.astype(float)
        feature_matrices[feature_name] = feature_df

    return feature_matrices, sampled_nsd_ids, processed_images_data


def consolidate_vlm_features_to_image_level(object_feature_matrices: dict, 
                                           ordered_nsd_ids: np.ndarray, 
                                           processed_images_data: dict):
    """Consolidates object-level and scene-level features into image-level DataFrame."""
    logger.info("Consolidating VLM features to image-level DataFrame.")

    if not object_feature_matrices and not processed_images_data:
        logger.warning("No data provided for consolidation.")
        return pd.DataFrame(index=ordered_nsd_ids)
    
    # Collect all relevant columns from both object and scene features
    object_cols = []
    for feat_name in OBJECT_QUESTIONS.keys():
        for obj_cat in FIXED_OBJECT_CATEGORY_NAMES:
            object_cols.append(f"{feat_name}_{obj_cat}")

    scene_cols = [f"scene_{feat}" for feat in SCENE_QUESTIONS.keys()]
    all_consolidated_cols = object_cols + scene_cols

    # Create a DataFrame to hold the consolidated features
    consolidated_df = pd.DataFrame(index=ordered_nsd_ids, columns=all_consolidated_cols)

    # Populate object-level features
    for nsd_id_int in ordered_nsd_ids:
        image_entry = processed_images_data.get(nsd_id_int)
        if image_entry is None:
            continue
        
        selected_object_features_for_image = image_entry.get('selected_object_features', {})

        for feature_name, selected_object_features in selected_object_features_for_image.items():
            if isinstance(selected_object_features, dict) and 'category_name' in selected_object_features:
                obj_cat = selected_object_features['category_name']
                col_name = f"{feature_name}_{obj_cat}"
                
                if col_name in consolidated_df.columns:
                    feature_value = selected_object_features.get(feature_name)
                    if feature_name in CATEGORICAL_MAPPINGS:
                        mapped_value = CATEGORICAL_MAPPINGS[feature_name].get(feature_value, np.nan)
                        consolidated_df.loc[nsd_id_int, col_name] = mapped_value
                    else:
                        try:
                            consolidated_df.loc[nsd_id_int, col_name] = float(feature_value)
                        except (ValueError, TypeError):
                            consolidated_df.loc[nsd_id_int, col_name] = np.nan
    
    # Populate scene-level features
    for nsd_id_int in ordered_nsd_ids:
        image_entry = processed_images_data.get(nsd_id_int)
        if image_entry and 'scene_features' in image_entry:
            scene_features = image_entry['scene_features']
            for scene_feat_name, scene_feat_value in scene_features.items():
                if scene_feat_name == "error": continue
                
                col_name = f"scene_{scene_feat_name}"
                if col_name in consolidated_df.columns:
                    if scene_feat_name in CATEGORICAL_MAPPINGS:
                        mapping_dict = CATEGORICAL_MAPPINGS[scene_feat_name]
                        mapped_value = np.nan
                        if scene_feat_value is not None:
                            if scene_feat_value in mapping_dict:
                                mapped_value = mapping_dict[scene_feat_value]
                            else:
                                for key, value in mapping_dict.items():
                                    if str(key).lower() == str(scene_feat_value).lower():
                                        mapped_value = value
                                        break
                        consolidated_df.loc[nsd_id_int, col_name] = mapped_value
                    else:
                        try:
                            consolidated_df.loc[nsd_id_int, col_name] = float(scene_feat_value)
                        except (ValueError, TypeError):
                            consolidated_df.loc[nsd_id_int, col_name] = np.nan

    logger.info(f"Consolidated image-level feature matrix shape: {consolidated_df.shape}")
    return consolidated_df