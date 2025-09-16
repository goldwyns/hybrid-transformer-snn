# src/utils/data_preprocessing.py

import numpy as np
import scipy.signal as sp
import mne
from configs.config import TARGET_SAMPLING_RATE, HIGH_PASS_FREQ, LOW_PASS_FREQ, MIN_SAMPLES_FOR_FEATURES # Added MIN_SAMPLES_FOR_FEATURES

def preprocess_signal(
    raw_data_dict,
    raw_labels_dict,
    dataset_name,
    original_sampling_freq,      
    target_segment_length_sec,
    channels_to_use
):
    #print(f"--- DEBUG (data_preprocessing.py): Starting signal preprocessing for {dataset_name}...")
    #print(f"--- DEBUG (data_preprocessing.py): Target Fs: {TARGET_SAMPLING_RATE}, Target Segment Length: {target_segment_length_sec}s, Channels to use: {channels_to_use}")
    #print(f"--- DEBUG (data_preprocessing.py): Min samples for features: {MIN_SAMPLES_FOR_FEATURES}")


    processed_segments = []
    processed_labels = []

    target_sampling_rate = TARGET_SAMPLING_RATE
    min_samples_for_features = MIN_SAMPLES_FOR_FEATURES # Get from config

    for category, list_of_raw_data_or_mne_objects in raw_data_dict.items():
        if category not in raw_labels_dict:
            print(f"--- WARNING (data_preprocessing.py): No labels found for category '{category}' in raw_labels_dict. Skipping.")
            continue
        list_of_raw_labels = raw_labels_dict[category] 

        if not list_of_raw_data_or_mne_objects:
            print(f"--- WARNING (data_preprocessing.py): No raw data/MNE objects found for category '{category}' in {dataset_name}. Skipping.")
            continue

        for i, raw_input_data in enumerate(list_of_raw_data_or_mne_objects):
            if raw_input_data is None:
                print(f"--- WARNING (data_preprocessing.py): Skipping None raw_input_data for category {category}, index {i}.")
                continue
            
            current_raw_label_value = list_of_raw_labels[i] 

            raw_signal_np = None
            current_sfreq = None

            # --- Hauz Data (MNE RawArray) ---
            if dataset_name == "hauz" and isinstance(raw_input_data, mne.io.RawArray):
                #print(f"\n--- DEBUG (data_preprocessing.py - Hauz): Processing MNE RawArray. Category: {category}, Index: {i}")
                
                # Make a copy to avoid modifying original RawArray in case it's reused
                raw_mne_object = raw_input_data.copy()
                current_sfreq = raw_mne_object.info['sfreq']
                
                #print(f"--- DEBUG (data_preprocessing.py - Hauz): RawArray info: {raw_mne_object.info}")
                #print(f"--- DEBUG (data_preprocessing.py - Hauz): RawArray n_times: {raw_mne_object.n_times}, n_channels: {len(raw_mne_object.ch_names)}")

                # Apply channel selection FIRST (if 'all' is not used, or specific indices)
                if channels_to_use != 'all' and isinstance(channels_to_use, list):
                    # Pick channels by index. If channels_to_use contains names, this would need `raw_mne_object.pick_channels`
                    original_ch_names = raw_mne_object.ch_names
                    ch_indices_to_pick = [idx for idx in channels_to_use if idx < len(original_ch_names)]
                    
                    if not ch_indices_to_pick:
                        print(f"--- WARNING (data_preprocessing.py): No valid channels to select from {len(original_ch_names)} for Hauz for category {category}, index {i}. Skipping file.")
                        continue
                    
                    # Create a list of channel names to pick based on indices
                    channels_to_pick_names = [original_ch_names[idx] for idx in ch_indices_to_pick]
                    raw_mne_object.pick_channels(channels_to_pick_names, ordered=False) # ordered=False avoids reordering
                    #print(f"--- DEBUG (data_preprocessing.py): Hauz data channel selection applied. New channels: {raw_mne_object.ch_names} for category {category}, index {i}.")
                elif channels_to_use != 'all':
                    print(f"--- WARNING (data_preprocessing.py): Unsupported channels_to_use type '{type(channels_to_use)}' for Hauz. Using all channels for this file from category {category}, index {i}.")
                
                # Check for empty data after channel picking
                if raw_mne_object.n_times == 0 or len(raw_mne_object.ch_names) == 0:
                    print(f"--- WARNING (data_preprocessing.py - Hauz): Empty Hauz signal after channel selection for category {category}, index {i}. Skipping file.")
                    continue

                # Apply MNE filtering on the RawArray object itself
                if HIGH_PASS_FREQ is not None and HIGH_PASS_FREQ > 0:
                    #print(f"--- DEBUG (data_preprocessing.py - Hauz): Applying high-pass filter ({HIGH_PASS_FREQ} Hz).")
                    raw_mne_object.filter(l_freq=HIGH_PASS_FREQ, h_freq=None, fir_design='firwin', phase='zero', verbose=False)
                if LOW_PASS_FREQ is not None and LOW_PASS_FREQ < current_sfreq / 2:
                    #print(f"--- DEBUG (data_preprocessing.py - Hauz): Applying low-pass filter ({LOW_PASS_FREQ} Hz).")
                    raw_mne_object.filter(l_freq=None, h_freq=LOW_PASS_FREQ, fir_design='firwin', phase='zero', verbose=False)
                
                # Get the filtered data
                raw_signal_np = raw_mne_object.get_data().T # Transpose to (n_samples, n_channels)
                #print(f"--- DEBUG (data_preprocessing.py - Hauz): After MNE filtering (on RawArray) and get_data(), shape (samples x channels): {raw_signal_np.shape} for category {category}, index {i}.")

            # --- Bonn Data (NumPy Array) ---
            elif dataset_name == "bonn" and isinstance(raw_input_data, np.ndarray):
                raw_signal_np = raw_input_data
                current_sfreq = original_sampling_freq
                
                if raw_signal_np.ndim == 1:
                    raw_signal_np = raw_signal_np[:, np.newaxis] # Makes it (n_samples, 1)

                # Apply channel selection for Bonn.
                if channels_to_use != 'all':
                    if isinstance(channels_to_use, list):
                        valid_channels = [c for c in channels_to_use if c < raw_signal_np.shape[1]]
                        if not valid_channels:
                            print(f"--- WARNING (data_preprocessing.py): No valid channels to select from {raw_signal_np.shape[1]} for Bonn for category {category}, index {i}. Skipping file.")
                            continue
                        raw_signal_np = raw_signal_np[:, valid_channels]
                        print(f"--- DEBUG (data_preprocessing.py): Bonn data channel selection applied. New shape: {raw_signal_np.shape} for category {category}, index {i}.")
                    else:
                        print(f"--- WARNING (data_preprocessing.py): Unsupported channels_to_use type '{type(channels_to_use)}' for Bonn. Using all channels for this file from category {category}, index {i}.")

                # Apply MNE filtering for Bonn (on NumPy array directly).
                if raw_signal_np.shape[0] > 0 and raw_signal_np.shape[1] > 0:
                    if HIGH_PASS_FREQ is not None and HIGH_PASS_FREQ > 0:
                        raw_signal_np = mne.filter.filter_data(raw_signal_np.T, current_sfreq, HIGH_PASS_FREQ, None, verbose=False, fir_design='firwin', phase='zero').T
                    if LOW_PASS_FREQ is not None and LOW_PASS_FREQ < current_sfreq / 2:
                        raw_signal_np = mne.filter.filter_data(raw_signal_np.T, current_sfreq, None, LOW_PASS_FREQ, verbose=False, fir_design='firwin', phase='zero').T
                    #print(f"--- DEBUG (data_preprocessing.py - Bonn): After MNE filtering, shape (samples x channels): {raw_signal_np.shape} for category {category}, index {i}.")
                else:
                    print(f"--- WARNING (data_preprocessing.py - Bonn): Empty Bonn signal (shape {raw_signal_np.shape}) encountered before filtering for category {category}, index {i}. Skipping filtering.")
                    continue

            else:
                print(f"--- ERROR (data_preprocessing.py): Unexpected data type for {dataset_name} or unsupported dataset: {type(raw_input_data)}. Skipping file from category '{category}' index {i}.")
                continue

            # Ensure raw_signal_np is valid before proceeding to resampling/segmentation
            if raw_signal_np is None or raw_signal_np.size == 0 or raw_signal_np.shape[0] < min_samples_for_features or raw_signal_np.shape[1] == 0:
                print(f"--- WARNING (data_preprocessing.py): Skipping empty or too-short signal (shape {raw_signal_np.shape}) after initial processing for category {category}, index {i}.")
                continue
            
            # --- Continue with Resampling and Segmentation using raw_signal_np (which is now (samples, channels)) ---

            # 2. Resampling (if actual sampling frequency differs from TARGET_SAMPLING_RATE)
            if current_sfreq != target_sampling_rate:
                resampled_signal_channels = []
                num_samples_original = raw_signal_np.shape[0]
                num_channels_current = raw_signal_np.shape[1]

                num_samples_target = int(num_samples_original * (target_sampling_rate / current_sfreq))

               # print(f"--- DEBUG (data_preprocessing.py - Resampling): Processing signal for category '{category}', index {i}. Original shape: {raw_signal_np.shape}, Original Fs: {current_sfreq}, Target Fs: {target_sampling_rate}, Target Samples: {num_samples_target}")

                if num_samples_target < min_samples_for_features: # Check if target length is too short
                    print(f"--- WARNING (data_preprocessing.py): Resampling would result in too few samples ({num_samples_target}) for a signal from category '{category}', index {i}. Skipping.")
                    continue
                
                for channel_idx in range(num_channels_current):
                    channel_data_1d = raw_signal_np[:, channel_idx]
                    
                    if channel_data_1d.shape[0] < min_samples_for_features: # Skip channels that are too short
                        print(f"--- WARNING (data_preprocessing.py - Resampling): Channel {channel_idx} for category '{category}', index {i} has {channel_data_1d.shape[0]} samples (less than {min_samples_for_features}) before resampling! Skipping this channel.")
                        # Append zeros to maintain channel count, or just skip this whole file if critical
                        # For now, let's skip this channel and if all channels for a file are skipped, the resampled_signal_channels will be empty, leading to a skip later.
                        continue
                    
                    try:
                        resampled_channel = sp.resample(channel_data_1d, num_samples_target)
                        resampled_signal_channels.append(resampled_channel)
                    except ValueError as e:
                        print(f"--- ERROR (data_preprocessing.py): Resampling failed for channel {channel_idx} of signal from category '{category}', index {i}. Error: {e}. Skipping entire signal.")
                        resampled_signal_channels = [] # Clear if any channel fails
                        break
                
                if not resampled_signal_channels: # If all channels were skipped or resampling failed
                    print(f"--- WARNING (data_preprocessing.py): No channels successfully resampled for category '{category}', index {i}. Skipping signal.")
                    continue

                resampled_signal = np.array(resampled_signal_channels).T # Back to (n_samples, n_channels)
                #print(f"--- DEBUG (data_preprocessing.py - Resampling): After resampling, signal shape (samples x channels): {resampled_signal.shape} for category '{category}', index {i}.")
                resampled_label = current_raw_label_value 
            else:
                resampled_signal = raw_signal_np # No resampling needed
                #print(f"--- DEBUG (data_preprocessing.py - No Resampling): Signal shape (no resampling): {resampled_signal.shape} for category '{category}', index {i}.")
                resampled_label = current_raw_label_value # Label is already correct

            # Final check after resampling
            if resampled_signal.size == 0 or resampled_signal.shape[0] < min_samples_for_features or resampled_signal.shape[1] == 0:
                print(f"--- WARNING (data_preprocessing.py): Resampled signal is empty or too short after resampling for category '{category}', index {i}. Skipping.")
                continue

            # 3. Segmentation
            samples_per_segment = int(target_segment_length_sec * target_sampling_rate)

            if samples_per_segment < min_samples_for_features: # Ensure target segment length is reasonable
                print(f"--- WARNING (data_preprocessing.py): Calculated samples per segment ({samples_per_segment}) is less than MIN_SAMPLES_FOR_FEATURES. Check TARGET_SAMPLING_RATE or SEGMENT_LENGTH_SEC. Skipping segmentation for category '{category}', index {i}.")
                continue

            if resampled_signal.shape[0] < samples_per_segment:
                print(f"--- WARNING (data_preprocessing.py): Signal too short for at least one full segment after resampling. Skipping. (Samples: {resampled_signal.shape[0]}, Required: {samples_per_segment}) for category '{category}', index {i}.")
                continue

            num_segments = resampled_signal.shape[0] // samples_per_segment

            #print(f"--- DEBUG (data_preprocessing.py): Current signal segmentation details for category '{category}', index {i}: Samples per segment: {samples_per_segment}, Num segments for this signal: {num_segments}")

            for seg_idx in range(num_segments):
                start_idx = seg_idx * samples_per_segment
                end_idx = start_idx + samples_per_segment
                segment_data = resampled_signal[start_idx:end_idx, :]
                
                # A final check on the extracted segment before adding
                if segment_data.shape[0] != samples_per_segment or segment_data.shape[0] < min_samples_for_features:
                    print(f"--- WARNING (data_preprocessing.py): Extracted segment {seg_idx} has unexpected shape {segment_data.shape} or is too short. Skipping.")
                    continue

                segment_final_label = resampled_label 

                processed_segments.append(segment_data)
                processed_labels.append(segment_final_label)

    if not processed_segments:
        print(f"--- WARNING (data_preprocessing.py): No segments processed for {dataset_name}.")
        return np.array([]), np.array([]) # Return empty arrays if no segments

    # Convert lists of segments and labels to numpy arrays for final output
    # This assumes all processed segments already have the same number of samples and channels
    # If not, you might need padding or a more complex concatenation.
    
    # Check if all segments have consistent shapes
    if processed_segments:
        first_segment_shape = processed_segments[0].shape
        if not all(s.shape == first_segment_shape for s in processed_segments):
            print(f"--- ERROR (data_preprocessing.py): Inconsistent segment shapes detected. Cannot create a single NumPy array. Example shapes: {first_segment_shape} and other shapes present. Returning empty arrays.")
            return np.array([]), np.array([])

    final_segments = np.array(processed_segments)
    final_labels = np.array(processed_labels)

    # Ensure final_segments has a consistent 3D shape (num_segments, samples_per_segment, n_channels)
    if final_segments.ndim == 3 and final_segments.shape[0] > 0:
        example_shape = final_segments[0].shape
    elif final_segments.ndim == 2 and final_segments.shape[0] > 0 and (final_segments.shape[1] == samples_per_segment): # Single channel, (segments, samples)
        example_shape = (final_segments.shape[1], 1) # Representing it as (samples, channels)
        # Reshape to 3D for consistency if needed downstream
        final_segments = final_segments[:, :, np.newaxis] # (num_segments, samples, 1)
        print(f"--- DEBUG (data_preprocessing.py): Reshaping 2D final_segments to 3D. New shape: {final_segments.shape}")
    else: # This means something unexpected happened, likely final_segments is empty
        example_shape = "N/A (no segments or unexpected shape)"

    # Final check on collected segments before converting to numpy array
    clean_processed_segments = []
    clean_processed_labels = []
    expected_segment_samples = int(target_segment_length_sec * target_sampling_rate)

    if expected_segment_samples == 0: # Avoid division by zero or nonsensical checks
        print(f"--- WARNING (data_preprocessing.py): Expected segment samples is 0. This indicates an invalid config. Returning empty arrays.")
        return np.array([]), np.array([])


    for idx, seg in enumerate(processed_segments):
        # Check if segment has the expected number of samples for its primary dimension
        # And ensure it's not too short based on MIN_SAMPLES_FOR_FEATURES
        # Assuming (samples, channels) shape for a single segment
        if seg.ndim < 1: # Empty array or scalar
            print(f"--- WARNING (data_preprocessing.py): Detected empty or scalar segment at collected index {idx}. Skipping.")
            continue
        
        # Determine the samples dimension. For (samples, channels) it's seg.shape[0].
        # For (samples,) it's seg.shape[0].
        # If it's a 1-channel Bonn segment, it might be (samples,) if you didn't reshape to (samples, 1) earlier.
        num_samples_in_this_segment = seg.shape[0] 
        if seg.ndim == 2: # Typical case (samples, channels)
             num_samples_in_this_segment = seg.shape[0]
        elif seg.ndim == 1: # Single channel, potentially (samples,)
             num_samples_in_this_segment = seg.shape[0]
        else: # Unexpected ndim
            print(f"--- WARNING (data_preprocessing.py): Segment at collected index {idx} has unexpected dimensions {seg.ndim} with shape {seg.shape}. Skipping.")
            continue

        if num_samples_in_this_segment < expected_segment_samples or num_samples_in_this_segment < min_samples_for_features:
            print(f"--- WARNING (data_preprocessing.py): Collected segment at index {idx} has {num_samples_in_this_segment} samples (expected {expected_segment_samples} based on config, min {min_samples_for_features}). Skipping this segment.")
            continue
        
        # If it passed all checks, keep it
        clean_processed_segments.append(seg)
        clean_processed_labels.append(processed_labels[idx])

    if not clean_processed_segments:
        print(f"--- WARNING (data_preprocessing.py): All segments were filtered out by the final length check. Returning empty arrays for {dataset_name}.")
        return np.array([]), np.array([])

    final_segments = np.array(clean_processed_segments)
    final_labels = np.array(clean_processed_labels)


    # The existing consistency check you added is crucial and should stay:
    if final_segments.ndim == 3 and final_segments.shape[0] > 0:
        example_shape = final_segments[0].shape
    elif final_segments.ndim == 2 and final_segments.shape[0] > 0 and (final_segments.shape[1] == expected_segment_samples or final_segments.shape[0] == expected_segment_samples): # Single channel, (segments, samples) or (samples, segments)
        # Assuming (num_segments, samples_per_segment) if 2D for a 1-channel dataset
        if final_segments.shape[1] == expected_segment_samples:
            example_shape = (final_segments.shape[1], 1) # Representing it as (samples, channels)
            final_segments = final_segments[:, :, np.newaxis] # (num_segments, samples, 1)
            print(f"--- DEBUG (data_preprocessing.py): Reshaping 2D final_segments to 3D. New shape: {final_segments.shape}")
        else: # This path might be hit if shape is (samples_per_segment, num_segments) which is unlikely for this code.
            example_shape = (final_segments.shape[0], 1) # fallback if (segments, samples) assumption is wrong
            final_segments = final_segments.T[:, :, np.newaxis] # Try to transpose and add channel dim
            print(f"--- WARNING (data_preprocessing.py): Unexpected 2D final_segments orientation, attempting reshape. New shape: {final_segments.shape}")
    else: # This means something unexpected happened, likely final_segments is empty
        example_shape = "N/A (no segments or unexpected shape)"

    print(f"--- DEBUG (data_preprocessing.py): Preprocessing complete for {dataset_name}. Total segments: {len(final_segments)}, Segment shape example (samples x channels): {example_shape}")
    return final_segments, final_labels