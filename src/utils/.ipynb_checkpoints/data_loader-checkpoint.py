#data_loader
import numpy as np
import os
import glob
import mne
from scipy.io import loadmat
import time # Added for performance measurement (e.g., in all_run.py)

# Assuming these imports are correct at the top of your data_loader.py
# Removed: BONN_CLASSIFICATION_TASK, HAUZ_CLASSIFICATION_TASK, EEG_CHANNELS, TARGET_SAMPLING_RATE
# These are no longer directly imported as they are either derived or not used in this function.
from configs.config import LABEL_MAPPINGS, SAMPLING_FREQ, CHANNEL_SELECTION 

def load_dataset_raw(dataset_name, dataset_paths, classification_type):
    """
    Loads raw EEG data and corresponding labels for a given dataset and classification task.
    """
    raw_data_dict = {}
    raw_labels_dict = {}

    # Determine file categories dynamically from the provided dataset_paths keys
    # This is the key change to resolve the ImportError
    file_categories = dataset_paths.keys() 
    current_label_mapping = LABEL_MAPPINGS[classification_type]

    if dataset_name == "bonn":
        print(f"--- DEBUG (data_loader.py): Loading Bonn dataset for classification: {classification_type}")

        for category in file_categories:
            path_pattern = os.path.join(dataset_paths[category], "*.txt")
            print(f"--- DEBUG (data_loader.py): Searching for Bonn files in: {path_pattern}")
            files = glob.glob(path_pattern)
            if not files:
                print(f"--- WARNING (data_loader.py): No files found for Bonn category '{category}' at '{dataset_paths[category]}'")
                continue 

            category_data = [] 
            category_labels = [] 

            label_value = current_label_mapping.get(category, None)
            if label_value is None:
                print(f"--- WARNING (data_loader.py): No label defined for category '{category}' in mapping '{classification_type}'. Skipping.")
                continue

            for file_path in files:
                try:
                    data = np.loadtxt(file_path)
                    if data.ndim == 1:
                        data = data[:, np.newaxis]
                    category_data.append(data)
                    category_labels.append(label_value) # <--- CORRECTED LINE: Append the scalar label
                except Exception as e:
                    print(f"--- ERROR (data_loader.py): Could not load Bonn file {file_path}: {e}")
                    continue

            raw_data_dict[category] = category_data
            raw_labels_dict[category] = category_labels

    elif dataset_name == "hauz":
        print(f"--- DEBUG (data_loader.py): Loading Hauz dataset for classification: {classification_type}")
        
        for category in file_categories: # Use file_categories derived from dataset_paths
            path_pattern = os.path.join(dataset_paths[category], "*.mat")
            print(f"--- DEBUG (data_loader.py): Searching for Hauz files in: {path_pattern}")
            files = glob.glob(path_pattern)
            if not files:
                print(f"--- WARNING (data_loader.py): No files found for Hauz category '{category}' at '{dataset_paths[category]}'")
                continue 

            category_data = [] 
            category_labels = [] 
            
            label_value = current_label_mapping.get(category, None)
            if label_value is None:
                print(f"--- WARNING (data_loader.py): No label defined for category '{category}' in mapping '{classification_type}'. Skipping.")
                continue
            
            for file_path in files:
                raw_eeg_segment = None 
                eeg_data_mne_format = None 

                try:
                    mat_content = loadmat(file_path)
                    
                    if category in mat_content:
                        raw_eeg_segment = mat_content[category]
                    elif 'data' in mat_content:
                        raw_eeg_segment = mat_content['data']
                    elif 'X' in mat_content:
                        raw_eeg_segment = mat_content['X']
                    else:
                        raise KeyError(f"Could not find EEG data key ('{category}', 'data', or 'X') in .mat file. Available keys: {mat_content.keys()}")

                    if raw_eeg_segment is None: 
                        raise ValueError("EEG segment extraction failed unexpectedly.")

                    if raw_eeg_segment.ndim == 1:
                        eeg_data_mne_format = raw_eeg_segment[np.newaxis, :] 
                    elif raw_eeg_segment.ndim == 2:
                        eeg_data_mne_format = raw_eeg_segment.T 
                    else:
                        raise ValueError(f"Unexpected dimension ({raw_eeg_segment.ndim}) for EEG data in .mat file: {raw_eeg_segment.shape}. Expected 1D or 2D.")

                    if eeg_data_mne_format is not None:
                        n_channels = eeg_data_mne_format.shape[0]
                        ch_names = [f'EEG {i:03d}' for i in range(n_channels)]
                        ch_types = ['eeg'] * n_channels
                        
                        current_sfreq = SAMPLING_FREQ.get(dataset_name, 200)
                        info = mne.create_info(ch_names=ch_names, sfreq=current_sfreq, ch_types=ch_types, verbose=False)
                        
                        raw_mne_object = mne.io.RawArray(eeg_data_mne_format, info, verbose=False)
                        
                        category_data.append(raw_mne_object)
                        category_labels.append(label_value)
                        
                        #print(f"--- DEBUG (data_loader.py): Loaded Hauz file '{os.path.basename(file_path)}', EEG shape: {eeg_data_mne_format.shape}, {info['nchan']} channels, {info['sfreq']} Hz")
                    else:
                        print(f"--- ERROR (data_loader.py): eeg_data_mne_format was not defined after data extraction from {file_path}. Skipping.")

                except Exception as e:
                    print(f"--- ERROR (data_loader.py): Could not load or process Hauz .mat file {file_path}: {e}")
                    continue
            
            raw_data_dict[category] = category_data
            raw_labels_dict[category] = category_labels
    
            # --- NEW ADDITION START ---
        
        # After all categories are processed, check overall distribution
        all_loaded_labels = [label for sublist in raw_labels_dict.values() for label in sublist]
        from collections import Counter
        label_counts = Counter(all_loaded_labels)
        print(f"--- INFO (data_loader.py): Hauz dataset label distribution for '{classification_type}':")
        for label, count in sorted(label_counts.items()):
            print(f"    Label {label}: {count} samples")
    
        # Optional: Add an assertion or warning if severe imbalance is detected
        if len(label_counts) > 1:
            min_samples = min(label_counts.values())
            max_samples = max(label_counts.values())
            if max_samples / min_samples > 2.0: # Example threshold for imbalance
                print(f"--- WARNING (data_loader.py): Significant class imbalance detected for '{classification_type}'. Max/Min ratio: {max_samples / min_samples:.2f}")
        
        # ... (rest of the function that combines raw_data_dict and raw_labels_dict into all_data, all_labels)
        # This part is assumed to exist after the snippet you provided.
        # Ensure that all_data and all_labels are correctly flattened lists of MNE objects and their corresponding labels.
        
        # Example (if not already present):
        all_data = []
        all_labels = []
        for category in file_categories:
            if category in raw_data_dict:
                all_data.extend(raw_data_dict[category])
                all_labels.extend(raw_labels_dict[category])

    return all_data, all_labels

    else:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")

    print(f"--- DEBUG (data_loader.py): Raw data loaded for {dataset_name}. Categories loaded: {raw_data_dict.keys()}")
    return raw_data_dict, raw_labels_dict