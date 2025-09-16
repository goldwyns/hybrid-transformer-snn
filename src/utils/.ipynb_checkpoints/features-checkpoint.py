# src/utils/features.py
import numpy as np
from scipy.signal import welch, stft
from scipy.stats import skew, kurtosis
import pywt
from configs.config import FREQ_BANDS # Import FREQ_BANDS from config

# --- Existing Additional/New Feature Functions (NO CHANGE, but understand they operate on 1D input) ---
# NOTE: These functions are designed to take a 1D signal (a single channel's data segment).
# They will be called for each channel.
def compute_pseudo_covariance(segment_1d):
    """Computes pseudo-covariance for a 1D segment."""
    segment_1d = np.asarray(segment_1d)
    if len(segment_1d) == 0: return 0.0
    return np.mean(np.abs(segment_1d) * np.sign(segment_1d))

def compute_shannon_entropy(segment_1d):
    """Computes Shannon Entropy for a 1D segment."""
    segment_1d = np.asarray(segment_1d)
    if len(segment_1d) == 0: return 0.0
    total_abs_sum = np.sum(np.abs(segment_1d))
    if total_abs_sum == 0:
        return 0.0
    probabilities = np.abs(segment_1d) / total_abs_sum
    # Add a small epsilon to log2 argument to avoid log(0) for zero probabilities
    return -np.sum(probabilities * np.log2(probabilities + 1e-8))

def compute_inter_energy_kurtosis_covariance(segment_1d):
    """Computes a combined metric of kurtosis and variance for a 1D segment."""
    segment_1d = np.asarray(segment_1d)
    if len(segment_1d) < 4: return 0.0 # Kurtosis requires at least 4 samples
    return kurtosis(segment_1d) * np.var(segment_1d)

def extract_wavelet_features(segment_1d, wavelet='db4', level=5):
    """Extracts features based on DWT coefficients (mean absolute value) for a 1D segment."""
    segment_1d = np.asarray(segment_1d)
    if len(segment_1d) == 0:
        return np.zeros(level + 1)
    
    try:
        w = pywt.Wavelet(wavelet)
    except ValueError:
        print(f"Warning: Invalid wavelet name '{wavelet}'. Using 'db4'.")
        w = pywt.Wavelet('db4')

    max_level = pywt.dwt_max_level(len(segment_1d), w.dec_len)
    actual_level = min(level, max_level)

    if actual_level <= 0 or len(segment_1d) < w.dec_len:
        return np.zeros(level + 1)
    
    coeffs = pywt.wavedec(segment_1d, w, level=actual_level)
    wavelet_features_list = [np.mean(np.abs(c)) for c in coeffs]
    
    # Pad if actual_level was less than requested level
    if len(wavelet_features_list) < (level + 1):
        wavelet_features_list.extend([0.0] * ((level + 1) - len(wavelet_features_list)))
    return np.array(wavelet_features_list)

def compute_stft_features(segment_1d, fs, window='hann'):
    """Computes mean magnitude of STFT frequency bins for a 1D segment."""
    segment_1d = np.asarray(segment_1d)
    if len(segment_1d) < 2:
        # Return an array of appropriate size, assuming at least one bin for consistency
        return np.zeros(1) if len(segment_1d) == 0 else np.zeros(int(len(segment_1d)/2)+1)
    
    nperseg_dynamic = len(segment_1d) # Using segment length as nperseg
    
    # Ensure nperseg is at least 4 if the signal is short, otherwise stft might fail
    # scipy's stft requires nperseg >= 2
    if nperseg_dynamic < 2: # Min nperseg for STFT
        nperseg_dynamic = max(2, len(segment_1d)) # Ensure it's at least 2
    
    try:
        f, t, Zxx = stft(segment_1d, fs, window=window, nperseg=nperseg_dynamic, noverlap=nperseg_dynamic // 2)
        if Zxx.size == 0:
            return np.zeros(int(nperseg_dynamic/2)+1)
        stft_features = np.mean(np.abs(Zxx), axis=1)
        if np.max(stft_features) > 0:
            stft_features = stft_features / (np.max(stft_features) + 1e-8)
        return stft_features
    except ValueError as e:
        print(f"STFT Error for segment length {len(segment_1d)}: {e}")
        # Return zeros matching the expected output length for consistency
        # num_freq_bins = nperseg_dynamic // 2 + 1 for real signals
        return np.zeros(nperseg_dynamic // 2 + 1)


def compute_spectral_energy_ratios(segment_1d, fs):
    """Computes power ratios in standard EEG bands relative to total power for a 1D segment."""
    segment_1d = np.asarray(segment_1d)
    if len(segment_1d) < 2: return np.zeros(len(FREQ_BANDS))
    
    nperseg_dynamic = len(segment_1d)
    # Ensure nperseg is at least 4 for welch. scipy's welch requires nperseg >= 4
    if nperseg_dynamic < 4:
        nperseg_dynamic = max(4, len(segment_1d)) # Ensure it's at least 4
        
    try:
        f, Pxx = welch(segment_1d, fs=fs, nperseg=nperseg_dynamic, noverlap=nperseg_dynamic // 2, window='hann')
    except ValueError as e:
        print(f"Welch Error in compute_spectral_energy_ratios for segment length {len(segment_1d)}: {e}")
        return np.zeros(len(FREQ_BANDS))
    
    total_power = np.sum(Pxx)
    if total_power == 0:
        return np.zeros(len(FREQ_BANDS))

    energy_ratios = np.array([np.sum(Pxx[(f >= low) & (f < high)]) / total_power
                              for band, (low, high) in FREQ_BANDS.items()])
    return energy_ratios


# --- Main Feature Extraction Function ---
def extract_features(eeg_segment_multichannel, fs, wavelet='db4', wavelet_level=5, stft_window='hann'):
    """
    Extracts a comprehensive set of time-domain, frequency-domain,
    wavelet, and spectral ratio features from a MULTI-CHANNEL EEG segment.

    Args:
        eeg_segment_multichannel (np.array): The EEG segment (expected: samples x channels).
        fs (int): Sampling frequency of the EEG data.
        wavelet (str): Wavelet to use for DWT features (e.g., 'db4').
        wavelet_level (int): Decomposition level for wavelet features.
        stft_window (str): Window function for STFT (e.g., 'hann').

    Returns:
        np.array: A concatenated array of all extracted features across all channels.
                  Shape should be (num_channels * features_per_channel).
    """
    if eeg_segment_multichannel.ndim != 2:
        raise ValueError(f"Input EEG segment must be 2D (samples x channels), but got {eeg_segment_multichannel.shape}")

    # --- CRITICAL CHANGE: Correctly unpack shape (samples, channels) ---
    num_samples, num_channels = eeg_segment_multichannel.shape 
    
    # --- CRITICAL: Define expected feature vector length for a *single channel* ---
    # This must be constant for all channels and all segments.
    # For a segment of `num_samples` (e.g., 250 samples at 250Hz for 1 second)
    
    # Calculate expected STFT feature length for a single channel
    # This assumes nperseg is num_samples, and a real signal (num_samples/2 + 1 freq bins)
    # Account for min nperseg=2 for STFT, if num_samples is 0 or 1, it will default to 1 bin.
    if num_samples > 1:
        expected_stft_features_length_per_channel = int(num_samples / 2) + 1
    else: # If num_samples is 0 or 1, stft will return 1 frequency bin (0 Hz)
        expected_stft_features_length_per_channel = 1 
    
    features_per_single_channel = (
        8 +  # Original time-domain features (mean, std, max, min, ptp, rms, skew, kurtosis)
        3 +  # New time-domain features (pseudo_covariance, shannon_entropy, inter_energy_kurtosis_covariance)
        len(FREQ_BANDS) + 2 + # Welch features (bandpowers for each band, total power, peak freq)
        (wavelet_level + 1) + # Wavelet features (one coeff per level + approximation)
        expected_stft_features_length_per_channel + # STFT features (mean magnitude per freq bin)
        len(FREQ_BANDS) # Spectral energy ratios (normalized band powers)
    )

    all_features_concatenated = []

    for i in range(num_channels):
        # --- CRITICAL CHANGE: Extract one channel (1D) correctly from (samples, channels) ---
        segment_1d = eeg_segment_multichannel[:, i] 
        
        if len(segment_1d) < 2:
            print(f"--- WARNING (features.py): Channel {i} segment too short for robust feature extraction (length={len(segment_1d)}). Returning zeros for this channel.")
            all_features_concatenated.extend(np.zeros(features_per_single_channel).tolist())
            continue
            
        current_channel_features = []

        # --- Original Time-domain features ---
        current_channel_features.append(np.mean(segment_1d))
        current_channel_features.append(np.std(segment_1d))
        current_channel_features.append(np.max(segment_1d))
        current_channel_features.append(np.min(segment_1d))
        current_channel_features.append(np.ptp(segment_1d)) # Peak-to-peak
        current_channel_features.append(np.sqrt(np.mean(segment_1d**2))) # RMS
        current_channel_features.append(skew(segment_1d))
        current_channel_features.append(kurtosis(segment_1d))

        # --- ADDING NEW TIME-DOMAIN FEATURES ---
        current_channel_features.append(compute_pseudo_covariance(segment_1d))
        current_channel_features.append(compute_shannon_entropy(segment_1d))
        current_channel_features.append(compute_inter_energy_kurtosis_covariance(segment_1d))

        # --- Frequency-domain features (Welch PSD) ---
        nperseg_val = len(segment_1d) 
        if nperseg_val < 4: # Ensure nperseg is not too small for welch (min 4 required)
            nperseg_val = max(4, len(segment_1d)) # Default to 4 or current len if smaller

        try:
            f, Pxx = welch(segment_1d, fs=fs, nperseg=nperseg_val, noverlap=nperseg_val // 2, window='hann')
            
            def bandpower(freqs, psd, band_low, band_high):
                idx_band = np.where((freqs >= band_low) & (freqs < band_high))
                if len(idx_band[0]) > 0:
                    return np.trapz(psd[idx_band], freqs[idx_band])
                return 0.0

            for band_name, (low, high) in FREQ_BANDS.items():
                current_channel_features.append(bandpower(f, Pxx, low, high))

            # Total power (from all available frequencies)
            current_channel_features.append(np.trapz(Pxx, f))

            # Peak frequency (frequency with highest power)
            if len(Pxx) > 0 and len(f) > 0:
                current_channel_features.append(f[np.argmax(Pxx)])
            else:
                current_channel_features.append(0.0)

        except ValueError as e:
            print(f"--- ERROR (features.py): Welch PSD calculation failed for channel {i}, segment length {len(segment_1d)}: {e}. Returning zeros for freq-domain features.")
            # Ensure we append the correct number of zeros if an error occurs
            for _ in range(len(FREQ_BANDS) + 2):
                current_channel_features.append(0.0)

        # --- ADDING WAVELET FEATURES ---
        wavelet_features = extract_wavelet_features(segment_1d, wavelet=wavelet, level=wavelet_level)
        current_channel_features.extend(wavelet_features.tolist())

        # --- ADDING STFT FEATURES ---
        stft_features = compute_stft_features(segment_1d, fs=fs, window=stft_window)
        # Ensure STFT features always have the expected length. Pad with zeros if necessary.
        if len(stft_features) < expected_stft_features_length_per_channel:
            stft_features = np.pad(stft_features, (0, expected_stft_features_length_per_channel - len(stft_features)), 'constant')
        elif len(stft_features) > expected_stft_features_length_per_channel:
            stft_features = stft_features[:expected_stft_features_length_per_channel] # Truncate if too long
        current_channel_features.extend(stft_features.tolist())

        # --- ADDING SPECTRAL ENERGY RATIOS (normalized band powers) ---
        spectral_ratios = compute_spectral_energy_ratios(segment_1d, fs=fs)
        # Ensure ratios array always has the correct length (len(FREQ_BANDS))
        if len(spectral_ratios) < len(FREQ_BANDS):
            spectral_ratios = np.pad(spectral_ratios, (0, len(FREQ_BANDS) - len(spectral_ratios)), 'constant')
        current_channel_features.extend(spectral_ratios.tolist())
        
        # --- Finalize and append per-channel features ---
        # Ensure current_channel_features has exactly 'features_per_single_channel' elements
        if len(current_channel_features) != features_per_single_channel:
            print(f"--- WARNING (features.py): Channel {i} features length mismatch! Expected {features_per_single_channel}, Got {len(current_channel_features)}. Padding/Truncating to fix.")
            if len(current_channel_features) < features_per_single_channel:
                current_channel_features.extend([0.0] * (features_per_single_channel - len(current_channel_features)))
            else:
                current_channel_features = current_channel_features[:features_per_single_channel]

        all_features_concatenated.extend(current_channel_features)

    # Ensure all features are floats, handle potential NaNs and Infs
    features_array = np.array(all_features_concatenated, dtype=np.float32)
    features_array[np.isnan(features_array)] = 0.0 # Replace NaN with 0
    features_array[np.isinf(features_array)] = 0.0 # Replace Inf with 0

    return features_array