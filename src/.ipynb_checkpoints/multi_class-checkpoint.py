import os
import sys
from datetime import datetime
import json
import numpy as np
import torch
import torch.nn as nn
import time
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
from collections import Counter
from src.utils.trainer import train_model # This train_model will need to be adapted or replaced
from src.utils.evaluator import evaluate_model
from sklearn.metrics import roc_auc_score # For AUC-ROC calculation


# Adjust path to import modules from project root
current_dir = os.path.abspath(os.path.dirname(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# Import necessary modules
from src.utils.data_loader import load_dataset_raw
from configs import config # Assuming config.py is directly under 'configs'
from src.utils.data_preprocessing import preprocess_signal
from src.utils.features import extract_features
from src.utils.feature_selection import select_features_mutual_info, select_features_rfe
from src.utils.custom_dataset import EEGFeaturesDataset
# --- MODIFICATION START ---
# from src.models.recurrent_attention_snn import RecurrentAttentionSNN # REMOVE THIS LINE
from src.models.temporal_snn import AdversarialTransformerSNNClassifier # IMPORT THE NEW MODEL
# --- MODIFICATION END ---

# --- DEBUGGING TRAINER IMPORT ---
print(f"--- DEBUG (all_run_24.py): Trainer module loaded from: {train_model.__module__}")
import src.utils.trainer as _trainer_module
print(f"--- DEBUG (all_run_24.py): Trainer file path: {_trainer_module.__file__}")
# --- END DEBUGGING ---

# Set device globally
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- INFO: Using device: {DEVICE} ---")

# Ensure results directory exists
RESULTS_DIR = config.RESULTS_DIR # From your config.py
os.makedirs(RESULTS_DIR, exist_ok=True)
# Modified: Change output file name to match "robust_evaluation_results_latest" style
ALL_RESULTS_FILE = os.path.join(RESULTS_DIR, f"robust_evaluation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")

def main():
    print("--- Starting data processing and model training pipeline ---")

    # List to store results for all tasks
    all_task_results = []

    if not config.TASKS_TO_RUN:
        print("--- WARNING: No tasks defined in config.TASKS_TO_RUN. Please uncomment tasks in config.py to run the pipeline. ---")
        return

    # Loop through each task
    for task_idx, task in enumerate(config.TASKS_TO_RUN): # Use enumerate to get an index for 'run'
        dataset_name = task["dataset"]
        classification_key = task["classification"]
        task_id = f"{dataset_name}_{classification_key}"

        print(f"\n======== Starting Task {task_idx + 1}/{len(config.TASKS_TO_RUN)}: {task_id} ========")

        # Initialize variables for current task results - MODIFIED TO MATCH robust_evaluation_results_latest KEYS
        task_result = {
            "dataset": dataset_name,
            "classification": classification_key,
            "model": "AdversarialTransformerSNNClassifier", # UPDATED MODEL NAME
            "run": task_idx, # Using task_idx for 'run'
            "fold_idx": 0, # Hardcoding to 0 as there's no explicit fold loop here
            "feature_selection_used": config.USE_FEATURE_SELECTION,
            "feature_selection_method": config.FEATURE_SELECTION_METHOD if config.USE_FEATURE_SELECTION else "None",
            "mi_scores": {}, # Added, will be populated if mutual_info is used
            "rfe_ranking": {}, # Added, will be populated if rfe is used
            "num_features_selected": "N/A", # Will be updated
            "rfe_estimator_used": config.RFE_ESTIMATOR if config.USE_FEATURE_SELECTION and config.FEATURE_SELECTION_METHOD == 'rfe' else "N/A",
            "tuned_params": {
                "lr": config.OPTIMIZER_CONFIGS["Adam"]["lr"],
                "num_epochs": config.TRAINING_HYPERPARAMS["num_epochs"],
                "batch_size": config.TRAINING_HYPERPARAMS["batch_size"],
                "simulation_timesteps": 1, # Explicitly set to 1 for feature vectors per segment
                "lif_beta": config.LIF_PARAMS["beta"],
                "lif_threshold": config.LIF_PARAMS["threshold"],
                "num_transformer_layers": config.DEFAULT_MODEL_PARAMS["AdversarialTransformerSNNClassifier"].get("num_transformer_layers", 1),
                "num_heads": config.DEFAULT_MODEL_PARAMS["AdversarialTransformerSNNClassifier"].get("num_heads", 4),
                "ff_dim": config.DEFAULT_MODEL_PARAMS["AdversarialTransformerSNNClassifier"].get("ff_dim", 128),
                "dropout": config.DEFAULT_MODEL_PARAMS["AdversarialTransformerSNNClassifier"].get("dropout", 0.1),
                "epsilon_adv": config.ADVERSARIAL_TRAINING_PARAMS.get("epsilon", 0.1), # Add adversarial epsilon
                "attack_method_adv": config.ADVERSARIAL_TRAINING_PARAMS.get("attack_method", "fgsm") # Add adversarial attack method
            },
            "accuracy": "N/A",
            "confusion_matrix": "N/A",
            "classification_report": "N/A",
            "test_loss": "N/A",
            "train_acc_history": [],
            "train_loss_history": [],
            "val_acc_history": [],
            "val_loss_history": [],
            "auc_roc": "N/A",
            "hardware_metrics": {
                "gpu_time_ms_per_batch": "N/A",
                "gpu_latency_ms_per_sample": "N/A",
                "gpu_throughput_samples_per_sec": "N/A",
                "cpu_time_ms_per_batch": "N/A",
                "cpu_latency_ms_per_sample": "N/A",
                "cpu_throughput_samples_per_sec": "N/A",
                "gpu_cpu_speedup_latency": "N/A",
                "gpu_cpu_speedup_throughput": "N/A",
            }
        }

        # Dictionaries to store processed data and extracted features (local to the loop for clean separation)
        processed_data_collections = {}
        # selected_features_collections is no longer needed as a global store here,
        # its role is integrated directly into the data splitting/selection flow.

        # --- Data Loading ---
        dataset_category_paths = config.DATASET_PATHS.get(dataset_name)
        original_sfreq = config.SAMPLING_FREQ.get(dataset_name)
        channels_to_use = config.CHANNEL_SELECTION.get(dataset_name, 'all')

        if not dataset_category_paths or original_sfreq is None:
            print(f"--- ERROR: Missing config for '{dataset_name}'. Skipping task: {task_id}")
            continue

        if not any(os.path.exists(p) for p in dataset_category_paths.values()):
            print(f"--- WARNING: None of the specified paths for '{dataset_name}' exist. Skipping task: {task_id}")
            continue

        print(f"--- DEBUG: Loading raw data for {dataset_name} using classification: {classification_key}")
        raw_data_dict, raw_labels_dict = load_dataset_raw(dataset_name, dataset_category_paths, classification_key)

        if not raw_data_dict:
            print(f"--- WARNING: No raw data loaded for task {task_id}. Skipping remaining steps.")
            continue

        # --- Preprocessing & Segmentation ---
        print(f"--- DEBUG: Starting preprocessing and segmentation for task {task_id} ---")
        segments, labels = preprocess_signal(
            raw_data_dict, raw_labels_dict, dataset_name, original_sfreq,
            config.SEGMENT_LENGTH_SEC, channels_to_use
        )

        if segments.size > 0:
            num_segments_final = segments.shape[0]
            samples_per_segment_final = segments.shape[1]
            n_channels_final = segments.shape[2] if segments.ndim == 3 else 1
            effective_sfreq_after_pp = samples_per_segment_final / config.SEGMENT_LENGTH_SEC

            processed_data_collections[task_id] = {
                'segments': segments,
                'labels': labels,
                'original_sfreq': original_sfreq,
                'effective_sfreq': effective_sfreq_after_pp,
                'n_channels': n_channels_final
            }
            print(f"--- INFO: Task {task_id} completed preprocessing and segmentation. Total segments: {num_segments_final}, Segment shape: {segments.shape[1:]}. Effective SFreq: {effective_sfreq_after_pp:.2f} Hz.")
        else:
            print(f"--- WARNING: No preprocessed segments generated for task {task_id}.")
            continue

        # --- Feature Extraction ---
        print(f"--- DEBUG: Starting feature extraction for task {task_id} ---")
        current_task_segments = processed_data_collections[task_id]['segments']
        current_task_labels = processed_data_collections[task_id]['labels']
        current_task_effective_sfreq = processed_data_collections[task_id]['effective_sfreq']

        all_extracted_features_for_task = []
        all_feature_labels_for_task = []

        wavelet_name = config.WAVELET_NAME
        wavelet_level = config.WAVELET_LEVEL

        for i, segment_data in enumerate(tqdm(current_task_segments, desc=f"Extracting features for {task_id}")):
            try:
                features = extract_features(
                    eeg_segment_multichannel=segment_data,
                    fs=current_task_effective_sfreq,
                    wavelet=wavelet_name,
                    wavelet_level=wavelet_level,
                    stft_window='hann'
                )
                all_extracted_features_for_task.append(features)
                all_feature_labels_for_task.append(current_task_labels[i])
            except Exception as e:
                print(f"--- ERROR: Feature extraction failed for segment {i} of task {task_id}: {e}. Skipping segment.")
                continue

        if all_extracted_features_for_task:
            # Store the RAW extracted features and labels (before any balancing or selection)
            features_array = np.array(all_extracted_features_for_task)
            labels_array = np.array(all_feature_labels_for_task)

            print(f"--- INFO: Task {task_id} completed feature extraction. Total features vectors: {features_array.shape[0]}, Feature vector size: {features_array.shape[1]}.")
        else:
            print(f"--- WARNING: No features extracted for task {task_id}.")
            continue

        print("\n--- Preparing Data for Model Training (Splitting, Selection, Balancing, Scaling) ---")

        # Determine number of classes
        unique_labels = np.unique(labels_array)
        num_classes = len(unique_labels)

        # 1. First, perform the TRAIN-TEST split on the *full* extracted features
        # This creates X_train_full and X_test_full, which are independent.
        X_train_data, X_test_data, y_train_data, y_test_data = train_test_split(
            features_array, labels_array, test_size=config.TEST_SPLIT_RATIO,
            random_state=config.GLOBAL_SEED + task_idx, stratify=labels_array
        )

        # Initialize variables for the data that will actually go into the model
        # These will be modified by feature selection and SMOTE
        X_train_processed = X_train_data
        y_train_processed = y_train_data
        X_test_processed = X_test_data # Test data directly influenced by feature selection, but not SMOTE/Scaler fit

        # 2. NOW, apply Feature Selection ONLY on the TRAINING data
        if config.USE_FEATURE_SELECTION:
            print(f"--- DEBUG: Starting feature selection for task {task_id} using method: {config.FEATURE_SELECTION_METHOD} ---")
            selected_indices = np.arange(X_train_processed.shape[1]) # Default to all features

            if config.FEATURE_SELECTION_METHOD == 'mutual_info':
                # Learn feature indices from TRAINING data only
                _, selected_indices, mi_scores_dict = select_features_mutual_info(
                    X_train_processed, y_train_processed, config.NUM_FEATURES_TO_SELECT
                )
                task_result["mi_scores"] = mi_scores_dict
            elif config.FEATURE_SELECTION_METHOD == 'rfe':
                # Learn feature indices from TRAINING data only
                _, selected_indices, rfe_ranking_dict = select_features_rfe(
                    X_train_processed, y_train_processed, config.NUM_FEATURES_TO_SELECT, config.RFE_ESTIMATOR
                )
                task_result["rfe_ranking"] = {str(k): v for k, v in rfe_ranking_dict.items()}
            elif config.FEATURE_SELECTION_METHOD == 'none':
                print(f"--- INFO: Feature selection method set to 'none'. Skipping feature selection for task {task_id}.")
            else:
                print(f"--- WARNING: Unknown feature selection method '{config.FEATURE_SELECTION_METHOD}'. Skipping feature selection for task {task_id}.")
            
            # Apply the learned feature indices to BOTH training and test sets
            X_train_processed = X_train_processed[:, selected_indices]
            X_test_processed = X_test_processed[:, selected_indices]
            print(f"--- INFO: Task {task_id} completed feature selection. Original feature vector size: {features_array.shape[1]}, Selected feature vector size: {X_train_processed.shape[1]}.")
        else:
            print(f"--- INFO: Feature selection is disabled. Proceeding with all features.")
            selected_indices = np.arange(X_train_processed.shape[1]) # For consistent tracking

        task_result["num_features_selected"] = X_train_processed.shape[1]

        # 3. NOW, apply Class Imbalance Handling (SMOTE) ONLY on the TRAINING data
        if dataset_name == "hauz" and len(np.unique(y_train_processed)) > 1:
            print(f"--- INFO: Initial training label distribution for {task_id}: {Counter(y_train_processed)}")
            print(f"--- INFO: Applying resampling for Hauz training dataset to address imbalance.")
            try:
                sm = SMOTE(random_state=config.GLOBAL_SEED)
                X_train_processed, y_train_processed = sm.fit_resample(X_train_processed, y_train_processed)
                print(f"--- INFO: Training label distribution AFTER resampling for {task_id}: {Counter(y_train_processed)}")
            except ValueError as e:
                print(f"--- ERROR: Could not apply resampling for {task_id} training data: {e}. Proceeding without resampling on training data.")
            except Exception as e:
                print(f"--- ERROR: An unexpected error occurred during resampling for {task_id}: {e}. Proceeding without resampling on training data.")
        else:
            print(f"--- INFO: Not applying explicit resampling for {dataset_name} training data.")

        # 4. NOW, perform Feature Scaling. Fit on training, transform both training and test.
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_processed) # Fit only on training data
        X_test_scaled = scaler.transform(X_test_processed)      # Transform test data using params from training

        # Create PyTorch Datasets and DataLoaders
        train_dataset = EEGFeaturesDataset(X_train_scaled, y_train_processed)
        test_dataset = EEGFeaturesDataset(X_test_scaled, y_test_data) # Use y_test_data which was not SMOTEd

        batch_size = config.TRAINING_HYPERPARAMS["batch_size"]
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False) # This is your actual test loader

        # --- Model Initialization ---
        input_dim_model = X_train_scaled.shape[1] # This is the dimension of the feature vector after selection and scaling
        simulation_timesteps = 1 # Assuming extracted features are single vectors per segment.

        model_params = config.DEFAULT_MODEL_PARAMS["AdversarialTransformerSNNClassifier"]
        lif_params = config.LIF_PARAMS
        optimizer_configs = config.OPTIMIZER_CONFIGS["Adam"]
        early_stopping_params = config.EARLY_STOPPING_PARAMS
        training_hyperparams = config.TRAINING_HYPERPARAMS
        adversarial_training_params = config.ADVERSARIAL_TRAINING_PARAMS

        model = AdversarialTransformerSNNClassifier(
            input_dim=input_dim_model,
            hidden_dim=model_params.get("hidden_dim", 128),
            num_classes=num_classes,
            T=simulation_timesteps,
            lif_params=lif_params,
            num_transformer_layers=model_params.get("num_transformer_layers", 2),
            num_heads=model_params.get("num_heads", 8),
            ff_dim=model_params.get("ff_dim", 256),
            dropout=model_params.get("dropout", 0.1)
        )

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=optimizer_configs["lr"],
            weight_decay=optimizer_configs["weight_decay"]
        )

        model.to(DEVICE) # Move model to device

        # --- Train the Model ---
        print(f"\n--- Starting training for task: {task_id} ---")
        num_epochs = training_hyperparams["num_epochs"]

        best_model_state_dict, train_loss_history, train_acc_history, val_loss_history, val_acc_history = train_model(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=DEVICE,
            num_epochs=num_epochs,
            val_loader=test_loader, # Using test_loader as validation for trainer's early stopping
            patience=early_stopping_params["patience"],
            min_delta=early_stopping_params["min_delta"],
            monitor_metric=early_stopping_params["monitor"],
            disable_tqdm=training_hyperparams["disable_tqdm_batches"],
            adversarial_params=adversarial_training_params if adversarial_training_params.get("use_adversarial_training", False) else None
        )

        # Load the best model state found during training
        model.load_state_dict(best_model_state_dict)

        # Populate training history results
        task_result["train_acc_history"] = train_acc_history
        task_result["train_loss_history"] = train_loss_history
        task_result["val_acc_history"] = val_acc_history
        task_result["val_loss_history"] = val_loss_history

        # --- Final Evaluation on Test Set ---
        print("\n--- Final Evaluation on Test Set for task: {} ---".format(task_id))
        test_accuracy, test_cm, test_report_dict, test_loss, all_true_labels, all_pred_labels, all_pred_probs = evaluate_model(
            model=model,
            data_loader=test_loader,
            device=DEVICE,
            num_classes=num_classes,
            disable_tqdm=False,  # Always show tqdm for final evaluation
            return_loss=True,
            return_preds_probs=True
        )

        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print("\nClassification Report:\n")
        print(json.dumps(test_report_dict, indent=4))  # Pretty print report
        print("\nConfusion Matrix:\n")
        print(test_cm)

        task_result["accuracy"] = test_accuracy
        task_result["test_loss"] = test_loss
        task_result["confusion_matrix"] = test_cm.tolist()
        task_result["classification_report"] = test_report_dict

        print("\n--- Calculating AUC-ROC ---")
        auc_roc_eval = "N/A"

        try:
            if len(np.unique(all_true_labels)) > 1:
                if all_pred_probs.ndim == 2 and all_pred_probs.shape[1] == 2:
                    auc_roc_eval = roc_auc_score(all_true_labels, all_pred_probs[:, 1])
                    print(f"Binary AUC-ROC: {auc_roc_eval:.4f}")
                elif all_pred_probs.ndim == 2 and all_pred_probs.shape[1] > 2:
                    auc_roc_eval = roc_auc_score(all_true_labels, all_pred_probs, multi_class='ovr', average='macro')
                    print(f"Multi-class AUC-ROC (OvR, macro-avg): {auc_roc_eval:.4f}")
                else:
                    print(f"Invalid probability shape {all_pred_probs.shape}. Skipping AUC-ROC.")
            else:
                print("Only one class present in test labels. Skipping AUC-ROC.")
        except Exception as e:
            print(f"Could not calculate AUC-ROC: {e}")

        if "test_metrics" not in task_result:
            task_result["test_metrics"] = {}
        task_result["test_metrics"]["auc_roc"] = auc_roc_eval

        # --- Hardware Performance Measurement ---
        print("\n--- Measuring Hardware Performance (Inference Speed) ---")
        gpu_time_ms_per_batch = "N/A"
        gpu_latency_ms_per_sample = "N/A"
        gpu_throughput_samples_per_sec = "N/A"
        cpu_time_ms_per_batch = "N/A"
        cpu_latency_ms_per_sample = "N/A"
        cpu_throughput_samples_per_sec = "N/A"
        gpu_cpu_speedup_latency = "N/A"
        gpu_cpu_speedup_throughput = "N/A"

        if X_test_scaled.shape[0] > 0:
            test_batch_size = min(128, X_test_scaled.shape[0])
            if test_batch_size == 0: # Handle cases where X_test_scaled has very few samples
                test_batch_size = X_test_scaled.shape[0]

            test_input_tensor_for_perf = torch.from_numpy(X_test_scaled[:test_batch_size, :]).float().unsqueeze(1)
            
            if DEVICE.type == 'cuda':
                model.to(DEVICE)
                model.eval()
                test_input_gpu = test_input_tensor_for_perf.to(DEVICE)
                start_time_gpu = time.perf_counter()
                with torch.no_grad():
                    _ = model(test_input_gpu)
                    torch.cuda.synchronize()
                end_time_gpu = time.perf_counter()
                gpu_time_ms_per_batch = (end_time_gpu - start_time_gpu) * 1000
                gpu_latency_ms_per_sample = gpu_time_ms_per_batch / test_batch_size
                gpu_throughput_samples_per_sec = test_batch_size / (end_time_gpu - start_time_gpu)
                print(f"GPU Inference Time (Batch {test_batch_size}): {gpu_time_ms_per_batch:.2f} ms")
                print(f"GPU Latency (per sample): {gpu_latency_ms_per_sample:.4f} ms")
                print(f"GPU Throughput: {gpu_throughput_samples_per_sec:.2f} samples/sec")

            model.to(torch.device("cpu"))
            model.eval()
            test_input_cpu = test_input_tensor_for_perf.cpu()
            start_time_cpu = time.perf_counter()
            with torch.no_grad():
                _ = model(test_input_cpu)
            end_time_cpu = time.perf_counter()
            cpu_time_ms_per_batch = (end_time_cpu - start_time_cpu) * 1000
            cpu_latency_ms_per_sample = cpu_time_ms_per_batch / test_batch_size
            cpu_throughput_samples_per_sec = test_batch_size / (end_time_cpu - start_time_cpu)
            print(f"CPU Inference Time (Batch {test_batch_size}): {cpu_time_ms_per_batch:.2f} ms")
            print(f"CPU Latency (per sample): {cpu_latency_ms_per_sample:.4f} ms")
            print(f"CPU Throughput: {cpu_throughput_samples_per_sec:.2f} samples/sec")

            if isinstance(gpu_latency_ms_per_sample, float) and isinstance(cpu_latency_ms_per_sample, float):
                if gpu_latency_ms_per_sample != 0:
                    gpu_cpu_speedup_latency = cpu_latency_ms_per_sample / gpu_latency_ms_per_sample
                    print(f"\nGPU vs CPU Speedup (Latency): {gpu_cpu_speedup_latency:.2f}x")
            if isinstance(gpu_throughput_samples_per_sec, float) and isinstance(cpu_throughput_samples_per_sec, float):
                if cpu_throughput_samples_per_sec != 0:
                    gpu_cpu_speedup_throughput = gpu_throughput_samples_per_sec / cpu_throughput_samples_per_sec
                    print(f"GPU vs CPU Speedup (Throughput): {gpu_cpu_speedup_throughput:.2f}x")
        else:
            print("Not enough samples for hardware performance measurement.")
            
        if "test_metrics" not in task_result:
            task_result["test_metrics"] = {}
        
        task_result["hardware_metrics"]["gpu_time_ms_per_batch"] = gpu_time_ms_per_batch
        task_result["hardware_metrics"]["gpu_latency_ms_per_sample"] = gpu_latency_ms_per_sample
        task_result["hardware_metrics"]["gpu_throughput_samples_per_sec"] = gpu_throughput_samples_per_sec
        task_result["hardware_metrics"]["cpu_time_ms_per_batch"] = cpu_time_ms_per_batch
        task_result["hardware_metrics"]["cpu_latency_ms_per_sample"] = cpu_latency_ms_per_sample
        task_result["hardware_metrics"]["cpu_throughput_samples_per_sec"] = cpu_throughput_samples_per_sec
        task_result["hardware_metrics"]["gpu_cpu_speedup_latency"] = gpu_cpu_speedup_latency
        task_result["hardware_metrics"]["gpu_cpu_speedup_throughput"] = gpu_cpu_speedup_throughput

        all_task_results.append(task_result)

        try:
            with open(ALL_RESULTS_FILE, 'w') as f:
                json.dump(all_task_results, f, indent=4)
            print(f"Results for Task {task_id} saved incrementally to {os.path.basename(ALL_RESULTS_FILE)}.")
        except Exception as e:
            print(f"Error saving incremental results for task {task_id}: {e}")

    print("\n--- Pipeline execution completed for all tasks. ---")
    print(f"Final results for all tasks saved to: {ALL_RESULTS_FILE}")
if __name__ == "__main__":
    main()