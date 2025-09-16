# src/configs/config.py

import os

# --- Base Directory ---
# Adjust this to your actual database base path
DATA_BASE_DIR = "D:\\RESEARCH\\DATABASE\\"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

WAVELET_NAME = 'db4'  # Example: 'db4', 'haar', 'sym5'
WAVELET_LEVEL = 5  
GLOBAL_SEED = 42
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')

TEST_SPLIT_RATIO = 0.2

# --- Dataset Paths ---
DATASET_PATHS = {
    "bonn": {
        's': os.path.join(DATA_BASE_DIR, "Bonn Univ Dataset", "s", "S"),
        'z': os.path.join(DATA_BASE_DIR, "Bonn Univ Dataset", "z", "Z"),
        'n': os.path.join(DATA_BASE_DIR, "Bonn Univ Dataset", "n", "N"),
        'o': os.path.join(DATA_BASE_DIR, "Bonn Univ Dataset", "o", "O"),
        'f': os.path.join(DATA_BASE_DIR, "Bonn Univ Dataset", "f", "F")
    },
    "hauz": {
        'ictal': os.path.join(DATA_BASE_DIR, "Neurology_Sleep_Centre_Hauz Khas", "EEG Epilepsy Datasets", "ictal"),
        'interictal': os.path.join(DATA_BASE_DIR, "Neurology_Sleep_Centre_Hauz Khas", "EEG Epilepsy Datasets", "interictal"),
        'preictal': os.path.join(DATA_BASE_DIR, "Neurology_Sleep_Centre_Hauz Khas", "EEG Epilepsy Datasets", "preictal")
    }
}

# --- Sampling Frequencies ---
SAMPLING_FREQ = {
    "bonn": 173.61, # Hz
    "hauz": 250.0, # Hz
    "chb_mit": 256.0 # CHB-MIT's original sampling frequency (if used)
}

# --- Preprocessing Parameters ---
HIGH_PASS_FREQ = 1.0 # Hz (Adjusted from 0.5 Hz to potentially mitigate filter_length warning)
LOW_PASS_FREQ = 45   # Hz (upper band for filtering)

# Define the length of segments in seconds for preprocessing
SEGMENT_LENGTH_SEC = 4.0 # Using 4 seconds as per your all_run_24.py snippet logic
OVERLAP_RATIO = 0 # 0 for no overlap, 0.5 for 50% overlap

# Target sampling rate for resampling all datasets to a common frequency
TARGET_SAMPLING_RATE = 250.0 # Hz (e.g., 250 Hz is common, and matches Hauz original freq)

# NEW: Minimum number of samples a segment must have to be valid for feature extraction
MIN_SAMPLES_FOR_FEATURES = 250 # Equivalent to 1 second at TARGET_SAMPLING_RATE (250 Hz)

# Channel selection configuration for preprocessing
# 'all' means use all available channels for the dataset
# Or specify a list of channel indices (e.g., [0, 1, 5, 10]) or names (if supported by loader)
CHANNEL_SELECTION = {
    "bonn": 'all', # Bonn has 1 channel
    "hauz": 'all', # Assuming Hauz has multiple channels. If specific, specify here.
    "chb_mit": list(range(23)) # Example for CHB-MIT
}

# --- Label Mappings ---
# Maps specific dataset categories to numerical labels
LABEL_MAPPINGS = {
    "bonn_ictal_vs_non_ictal": {
        "s": 1,   # Map 's' (seizure) to class 1 (ictal)
        "z": 0,   # Map 'z' (healthy, eyes open) to class 0 (non-ictal)
        "o": 0,   # Map 'o' (healthy, eyes closed) to class 0 (non-ictal)
        "n": 0,   # Map 'n' (tumor region) to class 0 (non-ictal)
        "f": 0    # Map 'f' (seizure-free, hippocampus) to class 0 (non-ictal)
    },
    "bonn_s_z": {"s": 1, "z": 0},
    "bonn_s_n": {"s": 1, "n": 0},
    "bonn_s_o": {"s": 1, "o": 0},
    "bonn_s_f": {"s": 1, "f": 0},
    "bonn_s_vs_others": {"s": 1, "z": 0, "n": 0, "o": 0, "f": 0},
    "bonn_multi_bonn": {"s": 0, "z": 1, "n": 2, "o": 3, "f": 4},

    "hauz_ictal_vs_interictal": {"ictal": 1, "interictal": 0},
    "hauz_interictal_vs_ictal": {"interictal": 0, "ictal": 1},
    "hauz_interictal_vs_preictal": {"interictal": 0, "preictal": 1},
    "hauz_ictal_preictal_vs_interictal": {"ictal": 1, "preictal": 1, "interictal": 0},
    "hauz_multi_hauz": {"ictal": 0, "interictal": 1, "preictal": 2},
    "hauz_ictal_vs_others": {"ictal": 1, "interictal": 0, "preictal": 0},
}

# --- Task Definitions ---
# Each dictionary defines a classification task.
# "dataset" corresponds to a key in DATASET_PATHS.
# "classification" describes the specific classification problem and maps categories to labels via LABEL_MAPPINGS.
TASKS_TO_RUN = [
    #{"dataset": "hauz", "classification": "hauz_ictal_vs_others"},
    #{"dataset": "hauz", "classification": "hauz_interictal_vs_ictal"},
    #{"dataset": "hauz", "classification": "hauz_interictal_vs_preictal"},
    #{"dataset": "hauz", "classification": "hauz_ictal_preictal_vs_interictal"},
    {"dataset": "bonn", "classification": "bonn_s_z"},
    {"dataset": "hauz", "classification": "hauz_ictal_vs_interictal"},
    {"dataset": "bonn", "classification": "bonn_s_n"},
    {"dataset": "bonn", "classification": "bonn_s_o"},
    {"dataset": "bonn", "classification": "bonn_s_f"},
    {"dataset": "bonn", "classification": "bonn_multi_bonn"},
    {"dataset": "bonn", "classification": "bonn_s_vs_others"},
    #{"dataset": "hauz", "classification": "hauz_multi_hauz"},
    
]

# --- Domain Generalization Task (Optional) ---
DOMAIN_GENERALIZATION_TASK = {
    "train_dataset": "bonn",
    "train_classification_key": "bonn_s_vs_others",
    "eval_dataset": "hauz",
    "eval_classification_key": "hauz_ictal_vs_others"
}

# --- Feature Selection Parameters ---
USE_FEATURE_SELECTION = True
FEATURE_SELECTION_METHOD = 'rfe' # 'none', 'mutual_info', 'rfe'
NUM_FEATURES_TO_SELECT = 100 # Number of top features to select
RFE_ESTIMATOR = 'LogisticRegression' # 'LogisticRegression', 'SVC', 'RandomForestClassifier'

# --- Feature Extraction Parameters (General EEG properties) ---
# Define standard EEG frequency bands for feature extraction
FREQ_BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45) # Often up to 45-50 Hz for typical EEG
}

DEFAULT_MODEL_PARAMS = {
    # Existing RecurrentAttentionSNN parameters (if you still have them)
    "RecurrentAttentionSNN": {
        "hidden_dim": 64, # Example value
        "simulation_timesteps": 25, # Example value
    },
    # --- ADD THIS NEW ENTRY ---
    "AdversarialTransformerSNNClassifier": {
        "hidden_dim": 128,  # Example: Increased hidden dimension for Transformer
        "simulation_timesteps": 1, # This should be 1 if you're feeding pre-extracted, single-vector features per segment
                                  # If your features are a time-series (e.g., from raw signal or sub-windows), adjust this to the actual time steps.
        "num_transformer_layers": 2, # Example: Number of Transformer Encoder Blocks
        "num_heads": 8,              # Example: Number of attention heads
        "ff_dim": 256,               # Example: Feed-forward dimension in Transformer
        "dropout": 0.1,              # Example: Dropout rate for Transformer
    }
}

# --- ALSO ADD THIS NEW SECTION FOR ADVERSARIAL PARAMETERS ---
ADVERSARIAL_TRAINING_PARAMS = {
    "use_adversarial_training": True, # Set to False to disable adversarial training
    "epsilon": 0.1,                   # Perturbation magnitude (e.g., 0.05 to 0.2 is common)
    "attack_method": "pgd",           # 'fgsm' or 'pgd'
    "pgd_iterations": 10,             # Number of iterations for PGD
    "pgd_alpha": 0.01,                # Step size for PGD (epsilon / num_iterations is a good starting point)
    "adversarial_loss_weight": 0.5    # Weight for adversarial loss if combined with clean loss
}

# LIF Neuron Parameters (used by RecurrentAttentionSNN and other snntorch LIFs)
LIF_PARAMS = {
    "beta": 0.8853097787598204,      # Decay rate for LIF neurons (membrane potential decay)
    "threshold": 0.9941287219464874, # Firing threshold for LIF neurons
    "spike_grad": "atan",            # Surrogate gradient function for backprop
    "surrogate_scale": 2.0           # Scale parameter for the surrogate gradient
}

# Optimizer Configurations
OPTIMIZER_CONFIGS = {
    "Adam": {
        "lr": 0.000430855512305473, # Learning rate
        "weight_decay": 0.0         # L2 regularization (often 0.0 for SNNs or very small)
    },
    # Add other optimizers if needed
}

# --- Early Stopping Configuration ---
EARLY_STOPPING_PARAMS = {
    "patience": 15,        # Number of epochs to wait for improvement on the validation set
    "min_delta": 0.001,   # Minimum change in the monitored metric to qualify as an improvement
    "monitor": "val_accuracy" # Metric to monitor for early stopping ('val_loss' or 'val_accuracy')
}

# --- Training Hyperparameters (General) ---
TRAINING_HYPERPARAMS = {
    "num_epochs": 50, # Maximum number of training epochs
    "batch_size": 64,
    "disable_tqdm_batches": False, # Set to True to hide individual batch progress bars during training
}