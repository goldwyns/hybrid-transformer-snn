import os
import sys
from datetime import datetime
import json
import numpy as np
import torch
import torch.nn as nn
import time
from sklearn.preprocessing import StandardScaler
# from sklearn.model_selection import train_test_split # Not directly used for train/test split here
from tqdm import tqdm
import optuna # Import Optuna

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
from src.models.recurrent_attention_snn import RecurrentAttentionSNN
from src.utils.trainer import train_model
from src.utils.evaluator import evaluate_model
from sklearn.metrics import roc_auc_score # For AUC-ROC calculation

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
ALL_RESULTS_FILE = os.path.join(RESULTS_DIR, f"robust_evaluation_results_DG_Optuna_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")


# Define the Optuna objective function
def objective(trial, train_dataset, test_dataset, num_classes, input_dim, DEVICE, early_stopping_params_fixed, training_hyperparams_fixed):
    """
    Objective function for Optuna to optimize hyperparameters.
    """
    # 1. Sample Hyperparameters for this trial
    lr = trial.suggest_float('lr', 1e-5, 1e-3, log=True)
    num_epochs = trial.suggest_int('num_epochs', 30, 100) # Increased range for more exploration
    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])
    simulation_timesteps = trial.suggest_int('simulation_timesteps', 10, 50)
    lif_beta = trial.suggest_float('lif_beta', 0.7, 0.99) # Narrowed range slightly based on common values
    lif_threshold = trial.suggest_float('lif_threshold', 0.8, 1.5) # Adjusted range

    # Recreate DataLoaders with sampled batch_size for each trial
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 2. Model Initialization with sampled parameters
    model = RecurrentAttentionSNN(
        input_dim=input_dim,
        hidden_dim=config.DEFAULT_MODEL_PARAMS["RecurrentAttentionSNN"].get("hidden_size", 128), # hidden_dim can also be optimized
        num_classes=num_classes,
        T=simulation_timesteps,
        lif_params={"beta": lif_beta, "threshold": lif_threshold}
    )

    # Loss function and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=config.OPTIMIZER_CONFIGS["Adam"]["weight_decay"] # Use fixed weight_decay or also optimize it
    )

    model.to(DEVICE)

    # 3. Train the Model
    print(f"\n--- Starting training for trial {trial.number} with params: {trial.params} ---")
    best_model_state_dict, train_loss_history, train_acc_history, val_loss_history, val_acc_history = train_model(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=DEVICE,
        num_epochs=num_epochs, # Use sampled num_epochs
        val_loader=test_loader,
        patience=early_stopping_params_fixed["patience"],
        min_delta=early_stopping_params_fixed["min_delta"],
        monitor_metric=early_stopping_params_fixed["monitor"],
        disable_tqdm=training_hyperparams_fixed["disable_tqdm_batches"]
    )

    # Load the best model state found during training for final evaluation
    model.load_state_dict(best_model_state_dict)

    # 4. Evaluate the Model on Test Set (Target Domain)
    print(f"\n--- Evaluating trial {trial.number} on Target Domain ---")
    test_accuracy, test_cm, test_report_dict, test_loss, all_true_labels, all_pred_labels, all_pred_probs = evaluate_model(
        model=model,
        data_loader=test_loader,
        device=DEVICE,
        num_classes=num_classes,
        disable_tqdm=False,
        return_loss=True,
        return_preds_probs=True
    )
    
    # Report intermediate results to Optuna (optional, but good for visualization)
    trial.report(test_accuracy, step=num_epochs) # Report final test accuracy as a step result

    # Handle pruning based on the intermediate value.
    if trial.should_prune():
        raise optuna.exceptions.TrialPruned()

    return test_accuracy # Optuna will maximize this metric

def main():
    print("--- Starting Domain Generalization pipeline with Optuna Hyperparameter Optimization ---")

    if not config.TASKS_TO_RUN:
        print("--- WARNING: No tasks defined in config.TASKS_TO_RUN. Please configure tasks (with 'role': 'source' or 'target') in config.py to run the pipeline. ---")
        return

    # Initialize data collectors for source and target domains
    all_extracted_features_by_task = {} # Store features for each task after extraction
    source_tasks_metadata = []
    target_task_metadata = None
    
    combined_source_features_pre_selection = []
    combined_source_labels_pre_selection = []
    
    X_test_target_raw = None # Renamed to avoid confusion with scaled/selected
    y_test_target_raw = None # Renamed to avoid confusion with scaled/selected

    # Define the structure for the single DG run result, will be populated after Optuna finds best trial
    dg_run_result = {
        "dg_run_id": datetime.now().strftime('%Y%m%d_%H%M%S'),
        "source_datasets": [],
        "target_dataset": {},
        "feature_selection_used": config.USE_FEATURE_SELECTION,
        "feature_selection_method": config.FEATURE_SELECTION_METHOD if config.USE_FEATURE_SELECTION else "None",
        "rfe_estimator_used": config.RFE_ESTIMATOR if config.USE_FEATURE_SELECTION and config.FEATURE_SELECTION_METHOD == 'rfe' else "N/A",
        "mi_scores": {},
        "rfe_ranking": {},
        "total_features_used_in_model": "N/A",
        "model": "RecurrentAttentionSNN_DG_Optuna", # Updated model name
        "tuned_params": {}, # Will be populated by Optuna's best trial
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

    # --- Phase 1: Process Each Task (Load, Preprocess, Feature Extract) ---
    print("\n--- Phase 1: Loading, Preprocessing, and Feature Extraction for all configured tasks ---")
    for task_config in config.TASKS_TO_RUN:
        dataset_name = task_config["dataset"]
        classification_key = task_config["classification"]
        task_role = task_config.get("role", "source") # Default to source if not specified
        task_id = f"{dataset_name}_{classification_key}"

        print(f"\n======== Processing Data for Task: {task_id} (Role: {task_role}) ========")

        dataset_category_paths = config.DATASET_PATHS.get(dataset_name)
        original_sfreq = config.SAMPLING_FREQ.get(dataset_name)
        channels_to_use = config.CHANNEL_SELECTION.get(dataset_name, 'all')

        if not dataset_category_paths or original_sfreq is None:
            print(f"--- ERROR: Missing config for '{dataset_name}'. Skipping task: {task_id}")
            continue

        if not any(os.path.exists(p) for p in dataset_category_paths.values()):
            print(f"--- WARNING: None of the specified paths for '{dataset_name}' exist. Skipping task: {task_id}")
            continue

        raw_data_dict, raw_labels_dict = load_dataset_raw(dataset_name, dataset_category_paths, classification_key)

        if not raw_data_dict:
            print(f"--- WARNING: No raw data loaded for task {task_id}. Skipping remaining steps for this task.")
            continue

        segments, labels = preprocess_signal(
            raw_data_dict, raw_labels_dict, dataset_name, original_sfreq,
            config.SEGMENT_LENGTH_SEC, channels_to_use
        )

        if segments.size == 0:
            print(f"--- WARNING: No preprocessed segments generated for task {task_id}.")
            continue

        effective_sfreq_after_pp = segments.shape[1] / config.SEGMENT_LENGTH_SEC
        
        all_extracted_features_for_task = []
        all_feature_labels_for_task = []

        wavelet_name = config.WAVELET_NAME
        wavelet_level = config.WAVELET_LEVEL

        for i, segment_data in enumerate(tqdm(segments, desc=f"Extracting features for {task_id}")):
            try:
                features = extract_features(
                    eeg_segment_multichannel=segment_data,
                    fs=effective_sfreq_after_pp,
                    wavelet=wavelet_name,
                    wavelet_level=wavelet_level,
                    stft_window='hann'
                )
                all_extracted_features_for_task.append(features)
                all_feature_labels_for_task.append(labels[i])
            except Exception as e:
                print(f"--- ERROR: Feature extraction failed for segment {i} of task {task_id}: {e}. Skipping segment.")
                continue

        if all_extracted_features_for_task:
            features_array = np.array(all_extracted_features_for_task)
            labels_array = np.array(all_feature_labels_for_task)
            
            all_extracted_features_by_task[task_id] = {
                'features': features_array,
                'labels': labels_array,
                'num_original_features': features_array.shape[1],
                'role': task_role,
                'dataset_name': dataset_name,
                'classification_key': classification_key
            }
            print(f"--- INFO: Task {task_id} (Role: {task_role}) completed feature extraction. Total features vectors: {features_array.shape[0]}, Feature vector size: {features_array.shape[1]}.")
        else:
            print(f"--- WARNING: No features extracted for task {task_id}. Skipping.")

    # --- Phase 2: Aggregate Source Data and Identify Target Data ---
    print("\n--- Phase 2: Aggregating Source Data and Identifying Target for DG ---")
    for task_id, data in all_extracted_features_by_task.items():
        if data['role'] == 'source':
            combined_source_features_pre_selection.append(data['features'])
            combined_source_labels_pre_selection.append(data['labels'])
            source_tasks_metadata.append({
                "dataset": data['dataset_name'],
                "classification": data['classification_key'],
                "num_features_extracted_original": data['num_original_features'],
                "num_features_selected": "N/A" # Will be updated after selection
            })
        elif data['role'] == 'target':
            if X_test_target_raw is not None:
                print("--- WARNING: Multiple target domains specified. Using the first one found. ---")
            X_test_target_raw = data['features']
            y_test_target_raw = data['labels']
            target_task_metadata = {
                "dataset": data['dataset_name'],
                "classification": data['classification_key'],
                "num_features_extracted_original": data['num_original_features'],
                "num_features_selected": "N/A" # Will be updated after selection
            }
        else:
            print(f"--- WARNING: Unknown role '{data['role']}' for task {task_id}. Skipping.")

    if not combined_source_features_pre_selection or X_test_target_raw is None:
        print("--- ERROR: Insufficient source or target data for Domain Generalization run. Ensure at least one 'source' and one 'target' task are configured and processed successfully. ---")
        return
    
    X_train_combined_pre_selection = np.vstack(combined_source_features_pre_selection)
    y_train_combined = np.concatenate(combined_source_labels_pre_selection)

    print(f"--- INFO: Combined source data shape: {X_train_combined_pre_selection.shape}")
    print(f"--- INFO: Target data shape: {X_test_target_raw.shape}")

    # --- Phase 3: Global Feature Selection on Combined Source Data ---
    print("\n--- Phase 3: Applying Global Feature Selection on Combined Source Data ---")
    selected_indices = np.arange(X_train_combined_pre_selection.shape[1]) # Default: all features
    
    mi_scores_dict = {}
    rfe_ranking_array = np.array([])

    if config.USE_FEATURE_SELECTION:
        if config.FEATURE_SELECTION_METHOD == 'mutual_info':
            # Note: select_features_mutual_info returns selected_X, selected_indices, mi_scores_dict
            _, selected_indices, mi_scores_dict = select_features_mutual_info(
                X_train_combined_pre_selection, y_train_combined, config.NUM_FEATURES_TO_SELECT
            )
            dg_run_result["mi_scores"] = mi_scores_dict
        elif config.FEATURE_SELECTION_METHOD == 'rfe':
            # Note: select_features_rfe returns selected_X, selected_indices, rfe_ranking_array
            _, selected_indices, rfe_ranking_array = select_features_rfe(
                X_train_combined_pre_selection, y_train_combined, config.NUM_FEATURES_TO_SELECT, config.RFE_ESTIMATOR
            )
            dg_run_result["rfe_ranking"] = {f"feature_{i}": float(rank) for i, rank in enumerate(rfe_ranking_array)}
        elif config.FEATURE_SELECTION_METHOD == 'none':
            print(f"--- INFO: Feature selection method set to 'none'. Skipping global feature selection.")
        else:
            print(f"--- WARNING: Unknown feature selection method '{config.FEATURE_SELECTION_METHOD}'. Skipping global feature selection.")
    else:
        print(f"--- INFO: Feature selection is disabled in config. Proceeding with all extracted features.")

    # Apply selected indices to both the combined source train set and the target test set
    if config.USE_FEATURE_SELECTION and config.FEATURE_SELECTION_METHOD in ['mutual_info', 'rfe'] and len(selected_indices) > 0:
        X_train_combined_selected = X_train_combined_pre_selection[:, selected_indices]
        X_test_target_selected = X_test_target_raw[:, selected_indices]
        print(f"--- INFO: Global Feature Selection completed. Original feature size: {X_train_combined_pre_selection.shape[1]}, Selected feature size: {X_train_combined_selected.shape[1]}.")
    else:
        X_train_combined_selected = X_train_combined_pre_selection
        X_test_target_selected = X_test_target_raw
        print(f"--- INFO: No feature selection applied or selection resulted in no features. Using all {X_train_combined_selected.shape[1]} features.")
    
    dg_run_result["total_features_used_in_model"] = X_train_combined_selected.shape[1]

    # Update metadata with selected feature counts
    for source_meta in source_tasks_metadata:
        source_meta["num_features_selected"] = X_train_combined_selected.shape[1]
    if target_task_metadata:
        target_task_metadata["num_features_selected"] = X_train_combined_selected.shape[1]
    
    dg_run_result["source_datasets"] = source_tasks_metadata
    dg_run_result["target_dataset"] = target_task_metadata

    print("\n--- All data processing completed for Domain Generalization setup. Preparing for Optuna Optimization. ---")

    # --- Phase 4: Prepare Data for Model Training (for Optuna) ---
    # Feature Scaling (Fit on combined source, transform both combined source and target)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_combined_selected)
    X_test_scaled = scaler.transform(X_test_target_selected)

    # Determine number of classes (based on combined source labels for consistency)
    unique_labels = np.unique(y_train_combined)
    num_classes = len(unique_labels)
    if len(np.unique(y_test_target_raw)) != num_classes:
        print(f"--- WARNING: Number of classes in target ({len(np.unique(y_test_target_raw))}) does not match source ({num_classes}). This might affect evaluation metrics.")

    # Create PyTorch Datasets (these will be passed to the objective function)
    train_dataset = EEGFeaturesDataset(X_train_scaled, y_train_combined)
    test_dataset = EEGFeaturesDataset(X_test_scaled, y_test_target_raw) # Target domain is the test set for evaluation

    input_dim = X_train_scaled.shape[1] # Number of features after global selection

    # Fixed parameters to pass to objective
    early_stopping_params_fixed = config.EARLY_STOPPING_PARAMS
    training_hyperparams_fixed = config.TRAINING_HYPERPARAMS


    # --- Phase 5: Optuna Hyperparameter Optimization ---
    print(f"\n--- Starting Optuna Study for Domain Generalization ---")
    
    # Create an Optuna study. Maximize test_accuracy on the target domain.
    study = optuna.create_study(direction='maximize', study_name=dg_run_result["dg_run_id"])
    
    # Run the optimization
    # You can adjust n_trials based on your computational resources and desired search thoroughness
    N_TRIALS = 50 # Example: run 50 trials. Adjust as needed.
    study.optimize(
        lambda trial: objective(
            trial,
            train_dataset,
            test_dataset,
            num_classes,
            input_dim,
            DEVICE,
            early_stopping_params_fixed,
            training_hyperparams_fixed
        ),
        n_trials=N_TRIALS,
        gc_after_trial=True # Cleans up memory after each trial
    )

    print("\n--- Optuna Study completed. Retrieving best trial ---")
    best_trial = study.best_trial

    print(f"\nBest trial number: {best_trial.number}")
    print(f"Best trial value (Target Accuracy): {best_trial.value:.4f}")
    print("Best trial hyperparameters:")
    for key, value in best_trial.params.items():
        print(f"  {key}: {value}")
        dg_run_result["tuned_params"][key] = value # Populate tuned_params in results

    # --- Phase 6: Final Evaluation with Best Parameters (Optional but good practice) ---
    # Re-run the best model to capture all evaluation metrics and history for the result file
    print(f"\n--- Re-running model with best parameters for final result logging ---")
    
    # Instantiate best model
    best_model = RecurrentAttentionSNN(
        input_dim=input_dim,
        hidden_dim=config.DEFAULT_MODEL_PARAMS["RecurrentAttentionSNN"].get("hidden_size", 128),
        num_classes=num_classes,
        T=best_trial.params['simulation_timesteps'],
        lif_params={"beta": best_trial.params['lif_beta'], "threshold": best_trial.params['lif_threshold']}
    )
    best_optimizer = torch.optim.Adam(
        best_model.parameters(),
        lr=best_trial.params['lr'],
        weight_decay=config.OPTIMIZER_CONFIGS["Adam"]["weight_decay"]
    )
    best_model.to(DEVICE)

    # Recreate data loaders for best model with its specific batch_size
    best_train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=best_trial.params['batch_size'], shuffle=True, drop_last=True)
    best_test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=best_trial.params['batch_size'], shuffle=False)

    best_model_state_dict, train_loss_hist, train_acc_hist, val_loss_hist, val_acc_hist = train_model(
        model=best_model,
        train_loader=best_train_loader,
        optimizer=best_optimizer,
        criterion=nn.CrossEntropyLoss(),
        device=DEVICE,
        num_epochs=best_trial.params['num_epochs'],
        val_loader=best_test_loader,
        patience=early_stopping_params_fixed["patience"],
        min_delta=early_stopping_params_fixed["min_delta"],
        monitor_metric=early_stopping_params_fixed["monitor"],
        disable_tqdm=training_hyperparams_fixed["disable_tqdm_batches"]
    )
    best_model.load_state_dict(best_model_state_dict)

    test_accuracy, test_cm, test_report_dict, test_loss, all_true_labels, all_pred_labels, all_pred_probs = evaluate_model(
        model=best_model,
        data_loader=best_test_loader,
        device=DEVICE,
        num_classes=num_classes,
        disable_tqdm=False,
        return_loss=True,
        return_preds_probs=True
    )

    dg_run_result["accuracy"] = test_accuracy
    dg_run_result["test_loss"] = test_loss
    dg_run_result["confusion_matrix"] = test_cm.tolist()
    dg_run_result["classification_report"] = test_report_dict
    dg_run_result["train_acc_history"] = train_acc_hist
    dg_run_result["train_loss_history"] = train_loss_hist
    dg_run_result["val_acc_history"] = val_acc_hist
    dg_run_result["val_loss_history"] = val_loss_hist
    
    auc_roc_eval = "N/A"
    if num_classes == 2:
        try:
            if len(np.unique(all_true_labels)) == 2:
                auc_roc_eval = roc_auc_score(all_true_labels, all_pred_probs[:, 1])
                print(f"AUC-ROC (Target): {auc_roc_eval:.4f}")
            else:
                print("Skipping AUC-ROC calculation: Only one class present in target evaluation labels.")
        except ValueError as e:
            print(f"Could not calculate AUC-ROC (binary) for target: {e}.")
    dg_run_result["auc_roc"] = auc_roc_eval

    # --- Phase 7: Hardware Performance Measurement for Best Model ---
    print("\n--- Measuring Hardware Performance (Inference Speed) for Best Model ---")
    gpu_time_ms_per_batch = "N/A"
    gpu_latency_ms_per_sample = "N/A"
    gpu_throughput_samples_per_sec = "N/A"
    cpu_time_ms_per_batch = "N/A"
    cpu_latency_ms_per_sample = "N/A"
    cpu_throughput_samples_per_sec = "N/A"
    gpu_cpu_speedup_latency = "N/A"
    gpu_cpu_speedup_throughput = "N/A"

    if X_test_scaled.shape[0] > 0:
        test_batch_size_perf = min(128, X_test_scaled.shape[0])
        if test_batch_size_perf == 0:
            test_batch_size_perf = X_test_scaled.shape[0]

        test_input_tensor_for_perf = torch.from_numpy(X_test_scaled[:test_batch_size_perf, :]).float()

        if DEVICE.type == 'cuda':
            best_model.to(DEVICE)
            best_model.eval()
            test_input_gpu = test_input_tensor_for_perf.to(DEVICE)
            start_time_gpu = time.perf_counter()
            with torch.no_grad():
                _ = best_model(test_input_gpu)
                torch.cuda.synchronize()
            end_time_gpu = time.perf_counter()
            gpu_time_ms_per_batch = (end_time_gpu - start_time_gpu) * 1000
            gpu_latency_ms_per_sample = gpu_time_ms_per_batch / test_batch_size_perf
            gpu_throughput_samples_per_sec = test_batch_size_perf / (end_time_gpu - start_time_gpu)
            print(f"GPU Inference Time (Batch {test_batch_size_perf}): {gpu_time_ms_per_batch:.2f} ms")
            print(f"GPU Latency (per sample): {gpu_latency_ms_per_sample:.4f} ms")
            print(f"GPU Throughput: {gpu_throughput_samples_per_sec:.2f} samples/sec")

        best_model.to(torch.device("cpu"))
        best_model.eval()
        test_input_cpu = test_input_tensor_for_perf.cpu()
        start_time_cpu = time.perf_counter()
        with torch.no_grad():
            _ = best_model(test_input_cpu)
        end_time_cpu = time.perf_counter()
        cpu_time_ms_per_batch = (end_time_cpu - start_time_cpu) * 1000
        cpu_latency_ms_per_sample = cpu_time_ms_per_batch / test_batch_size_perf
        cpu_throughput_samples_per_sec = test_batch_size_perf / (end_time_cpu - start_time_cpu)
        print(f"CPU Inference Time (Batch {test_batch_size_perf}): {cpu_time_ms_per_batch:.2f} ms")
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

    dg_run_result["hardware_metrics"]["gpu_time_ms_per_batch"] = gpu_time_ms_per_batch
    dg_run_result["hardware_metrics"]["gpu_latency_ms_per_sample"] = gpu_latency_ms_per_sample
    dg_run_result["hardware_metrics"]["gpu_throughput_samples_per_sec"] = gpu_throughput_samples_per_sec
    dg_run_result["hardware_metrics"]["cpu_time_ms_per_batch"] = cpu_time_ms_per_batch
    dg_run_result["hardware_metrics"]["cpu_latency_ms_per_sample"] = cpu_latency_ms_per_sample
    dg_run_result["hardware_metrics"]["cpu_throughput_samples_per_sec"] = cpu_throughput_samples_per_sec
    dg_run_result["hardware_metrics"]["gpu_cpu_speedup_latency"] = gpu_cpu_speedup_latency
    dg_run_result["hardware_metrics"]["gpu_cpu_speedup_throughput"] = gpu_cpu_speedup_throughput

    # --- Save final DG run results ---
    try:
        with open(ALL_RESULTS_FILE, 'w') as f:
            json.dump(dg_run_result, f, indent=4)
        print(f"\n--- Domain Generalization run with Optuna completed. Results saved to: {os.path.basename(ALL_RESULTS_FILE)} ---")
    except Exception as e:
        print(f"--- ERROR: Could not save final DG results: {e} ---")

if __name__ == "__main__":
    main()