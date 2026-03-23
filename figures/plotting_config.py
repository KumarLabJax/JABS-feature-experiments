"""
Shared configuration for plotting scripts in the figures directory.
Contains keypoint set definitions, metrics, behavior order, and training data counts.
Import these variables in your plotting scripts to avoid duplication.
"""

# Folder with all combined exported CSV trained outfiles
# Update this path if your data location changes
DATA_FOLDER = '/projects/kumar-lab/choij/cvpr_2024/behavior_exported_classifiers/outfiles/'

# Metrics to analyze and plot for each behavior
METRICS = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

# Named keypoint sets for filter group analysis
NAMED_KEYPOINT_SETS = [
    'keypoints', 'mars_no_front_paws_no_center_spine', 'moseq_no_paws_no_tail',
    'sun_wang_paper_mars_no_tail', 'segmentation'
]

# Other keypoint sets for filter group analysis
OTHER_KEYPOINT_SETS = [
    'keypoints', 'no_tail', 'no_ears', 'no_nose_no_tail',
    'no_paws', 'paws_and_nose', 'nose_butt', 'segmentation'
]

# Order to plot behaviors in figures
BEHAVIOR_ORDER = [
    "rearing_supported",      # JABS Supported Rearing
    "rearing_unsupported",    # JABS Unsupported Rearing
    "scratch",                # Scratch
    "left_turn",              # Left Turn
    "right_turn",             # Right Turn
    "Supported",              # Sturman Supported Rearing
    "Unsupported",            # Sturman Unsupported Rearing
    "grooming"                # Grooming
]

# Hard-coded training data counts for each behavior
TRAINING_DATA_COUNTS = {
    "rearing_supported": 6782,
    "rearing_unsupported": 9379,
    "scratch": 9758,
    "left_turn": 10034,
    "right_turn": 8971,
    "Supported": 304754,
    "Unsupported": 304754,
    "grooming": 2181790,
}

# Display names for filter sets (for cleaner plot labels)
FILTER_SET_DISPLAY_NAMES = {
    'keypoints': 'All Keypoints',
    'mars_no_front_paws_no_center_spine': 'MARS Keypoints',
    'moseq_no_paws_no_tail': 'MoSeq Keypoints',
    'segmentation': 'Segmentation',
    'sun_wang_paper_mars_no_tail': 'Mouse Resource',
    'no_ears': 'No Ears',
    'no_nose_no_tail': 'No Nose or Tail',
    'no_paws': 'No Paws',
    'no_tail': 'No Tail',
    'nose_butt': 'Nose and Base Tail',
    'paws_and_nose': 'Nose and Paws'
}

# Display names for behaviors (for cleaner plot labels)
BEHAVIOR_DISPLAY_NAMES = {
    'rearing_supported': 'JABS Supported Rearing',
    'rearing_unsupported': 'JABS Unsupported Rearing', 
    'scratch': 'Scratch',
    'left_turn': 'Left Turn',
    'right_turn': 'Right Turn',
    'Supported': 'Sturman Supported Rearing',
    'Unsupported': 'Sturman Unsupported Rearing',
    'grooming': 'Grooming'
} 