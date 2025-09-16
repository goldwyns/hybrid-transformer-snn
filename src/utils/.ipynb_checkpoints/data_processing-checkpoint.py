# src/data_processing.py (or wherever your main data loading logic resides)

import numpy as np
import os
import glob # Needed for Bonn/Hauz if they are file-based
# from src.utils.data_loader import load_signal_from_mat, load_signal_from_txt # If you use them for Bonn/Hauz
from config import DATASET_PATHS, LABEL_MAPPINGS, SAMPLING_FREQ # Import your config

# Assuming feature extraction also happens here or in another utility
# You'd need your feature extraction logic (e.g., PSD, etc.) if not pre-extracted for Bonn/Hauz

def get_dataset_for_task(dataset_name, classification_task_name):
    """
    Loads and prepares features and labels for a specified dataset and task.
    This function should be called by your main training script.
    """
    all_features = []
    all_labels = []

    # Get the specific label mapping for the current task
    current_label_map = LABEL_MAPPINGS[classification_task_name]

    print(f"Loading data for dataset: {dataset_name}, task: {classification_task_name}")

    if dataset_name == "bonn":
        # Example logic for Bonn. This assumes your Bonn data is in .mat or .txt files
        # and you extract features on-the-fly, or load pre-extracted NPZs based on task name.
        # ADJUST THIS TO YOUR ACTUAL BONN LOADING LOGIC.
        
        # Determine which source files ('s', 'z', 'n', 'o', 'f') are needed for this task
        source_keys = []
        for raw_class_name, mapped_label in current_label_map.items():
            if raw_class_name in DATASET_PATHS["bonn"]:
                source_keys.append(raw_class_name)

        if not source_keys:
            raise ValueError(f"No source files found in DATASET_PATHS for Bonn task: {classification_task_name}")
        
        for key in source_keys:
            file_path = DATASET_PATHS["bonn"][key]
            # Assuming Bonn data is stored with multiple files, 
            # and you use load_signal_from_txt or load_signal_from_mat
            # You'd then need to segment and extract features from this raw signal
            
            # --- Placeholder: Your Bonn data loading and feature extraction ---
            # This is where you would load individual raw files (e.g., .txt or .mat)
            # using load_signal_from_txt or load_signal_from_mat
            # Then segment and extract features (e.g., PSD) just like you did when
            # you originally prepared your Bonn data for input to the SNN.
            
            # Example if Bonn files are individual raw signals:
            # signal = load_signal_from_txt(f"{file_path}.txt") # Or .mat
            # if signal is not None:
            #     # segment_and_extract_features is a hypothetical function you have
            #     # or need to create, which takes raw signal and returns features for epochs
            #     epochs_features = segment_and_extract_features(signal, SAMPLING_FREQ["bonn"], 
            #                                                      EPOCH_LENGTH_SECONDS=YOUR_EPOCH_LEN,
            #                                                      channels=YOUR_CHANNELS) 
            #     epochs_labels = np.full(epochs_features.shape[0], current_label_map[key])
            #     all_features.append(epochs_features)
            #     all_labels.append(epochs_labels)
            # --- End Placeholder ---

            # OR, if your Bonn data is already pre-processed into task-specific NPZs
            # (e.g., bonn_s_z.npz as a single file)
            # Then it would look more like the CHB-MIT loading below.
            
            # For now, let's just assume a simplified pre-extracted NPZ if it exists for the task:
            # This is *highly dependent* on how your Bonn data is currently stored and loaded.
            # If your Bonn data is like: D:\... \bonn\bonn_s_z_features_labels.npz
            npz_path_for_task = os.path.join(os.path.dirname(DATASET_PATHS["bonn"]['s']), f"{classification_task_name}_features_labels.npz")
            if os.path.exists(npz_path_for_task):
                data = np.load(npz_path_for_task)
                all_features.append(data['features'])
                all_labels.append(data['labels'])
                print(f"  Loaded pre-processed NPZ for Bonn task: {npz_path_for_task}")
            else:
                print(f"  Warning: No pre-processed NPZ found for Bonn task: {classification_task_name} at {npz_path_for_task}. Implement raw data loading/feature extraction here.")
                # This is where you'd put your original Bonn loading logic that uses load_signal_from_txt/mat
                # and then extracts features from the raw signals.


    elif dataset_name == "hauz":
        # Similar logic for Hauz. ADJUST THIS TO YOUR ACTUAL HAUZ LOADING LOGIC.
        print(f"Loading data for Hauz task: {classification_task_name}")
        # Hauz likely also involves combining multiple raw files and extracting features
        # Or loading a single pre-extracted NPZ if you created one for each Hauz task.
        
        # Example for pre-extracted Hauz NPZ:
        npz_path_for_task = os.path.join(os.path.dirname(DATASET_PATHS["hauz"]['ictal']), f"{classification_task_name}_features_labels.npz")
        if os.path.exists(npz_path_for_task):
            data = np.load(npz_path_for_task)
            all_features.append(data['features'])
            all_labels.append(data['labels'])
            print(f"  Loaded pre-processed NPZ for Hauz task: {npz_path_for_task}")
        else:
             print(f"  Warning: No pre-processed NPZ found for Hauz task: {classification_task_name} at {npz_path_for_task}. Implement raw data loading/feature extraction here.")


    elif dataset_name == "chb_mit":
        # --- THIS IS THE NEW LOGIC FOR CHB-MIT ---
        # CHB-MIT data is expected to be a single, pre-processed .npz file
        chb_mit_npz_path = DATASET_PATHS[dataset_name]['seizure_nonseizure_npz']

        if not os.path.exists(chb_mit_npz_path):
            raise FileNotFoundError(f"CHB-MIT NPZ file not found at: {chb_mit_npz_path}. "
                                    "Please run the CHB-MIT preprocessing script to generate this file first.")

        # Load the features and labels directly from the NPZ
        data = np.load(chb_mit_npz_path)
        features = data['features']
        labels_raw = data['labels'] # These should be 0s and 1s from your preprocessing script

        # For CHB-MIT, if your preprocessing script already saved labels as 0/1, no mapping is needed.
        # If your preprocessing saved them as strings ("seizure", "non_seizure"),
        # then you'd map them using `current_label_map`.
        # Assuming your CHB-MIT preprocessing already outputted 0/1:
        labels_mapped = labels_raw

        all_features.append(features)
        all_labels.append(labels_mapped)
        print(f"  Loaded CHB-MIT data from: {chb_mit_npz_path}")

    else:
        raise ValueError(f"Unknown dataset specified in config.py: {dataset_name}")

    if not all_features:
        raise ValueError(f"No data loaded for task: {classification_task_name}")

    final_features = np.concatenate(all_features, axis=0)
    final_labels = np.concatenate(all_labels, axis=0)

    # Perform any final dataset-wide operations (e.g., normalization)
    # Ensure final_features.shape[1] matches your model's input_size (e.g., 119)

    print(f"Successfully loaded {final_features.shape[0]} samples with {final_features.shape[1]} features.")
    print(f"Label distribution: {np.unique(final_labels, return_counts=True)}")

    return final_features, final_labels

# Example of how you might call this in your main training loop:
# for task_config in TASKS_TO_RUN:
#     dataset_name = task_config["dataset"]
#     classification_task_name = task_config["classification"]
#     
#     X, y = get_dataset_for_task(dataset_name, classification_task_name)
#     
#     # Now proceed with your K-fold cross-validation, model training, etc.
#     # ...