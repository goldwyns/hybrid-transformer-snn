# enhanced_training_pipeline.py

import os
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from datetime import datetime
from collections import Counter
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.metrics import classification_report
import time
from configs import config
from src.utils.data_loader import load_dataset_raw
from src.utils.data_preprocessing import preprocess_signal
from src.utils.features import extract_features
from src.utils.feature_selection import select_features_mutual_info, select_features_rfe
from src.utils.custom_dataset import EEGFeaturesDataset
from src.utils.trainer import train_model
from src.utils.evaluator import evaluate_model
from src.models.temporal_snn import AdversarialTransformerSNNClassifier

from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

import warnings
warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- Using device: {DEVICE} ---")
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
JSON_PATH = os.path.join(RESULTS_DIR, f"robust_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
CSV_PATH = os.path.join(RESULTS_DIR, "summary_metrics.csv")
CM_DIR = os.path.join(RESULTS_DIR, "confusion_matrices")
PLOT_DIR = os.path.join(RESULTS_DIR, "training_curves")
FEATURE_DIR = os.path.join(RESULTS_DIR, "feature_importance")

os.makedirs(CM_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(FEATURE_DIR, exist_ok=True) # Ensure this directory exists if you plan to save feature importance plots

all_fold_results = []

def plot_confusion_matrix(cm, labels, title, file_path):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt=".2f", xticklabels=labels, yticklabels=labels, cmap="Blues")
    plt.title(title)
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(file_path)
    plt.close()

def plot_training_curves(train_acc, val_acc, train_loss, val_loss, task_id, fold):
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_acc, label='Train Acc')
    plt.plot(val_acc, label='Val Acc')
    plt.title('Accuracy Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_loss, label='Train Loss')
    plt.plot(val_loss, label='Val Loss')
    plt.title('Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.suptitle(f"Training Curves: {task_id} (Fold {fold})")
    plot_path = os.path.join(PLOT_DIR, f"{task_id}_fold{fold}_curves.png")
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()

def evaluate_model_with_timing(model, data_loader, device, num_classes, disable_tqdm=True):
    model.eval()
    total_loss = 0
    correct_predictions = 0
    all_preds = []
    all_true = []
    all_probs = [] # Store raw probabilities (softmax output)

    total_time_ms = 0
    total_samples = 0

    if device.type == 'cuda':
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

    criterion = torch.nn.CrossEntropyLoss(reduction='sum') # Use reduction='sum' for correct total loss accumulation

    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            if device.type == 'cuda':
                start_event.record()
            else:
                start_time = time.perf_counter()

            outputs = model(inputs) # These are usually logits

            if device.type == 'cuda':
                end_event.record()
                torch.cuda.synchronize() # Wait for GPU to finish
                total_time_ms += start_event.elapsed_time(end_event) # milliseconds
            else:
                end_time = time.perf_counter()
                total_time_ms += (end_time - start_time) * 1000 # convert to milliseconds

            total_samples += inputs.size(0)

            # Calculate loss using raw logits and integer labels
            loss = criterion(outputs, labels) # Use the defined criterion here
            total_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            correct_predictions += (predicted == labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_true.extend(labels.cpu().numpy())
            
            # For AUC-ROC, we need probabilities (after softmax)
            if outputs.ndim == 2:
                probs = torch.softmax(outputs, dim=1)
                if num_classes == 2: # Binary classification, get probability of positive class
                    all_probs.extend(probs[:, 1].cpu().numpy())
                else: # Multi-class classification, append all class probabilities
                    all_probs.extend(probs.cpu().numpy())
            else: # Handle cases where output might not be directly logits (e.g., single output for binary)
                # This case is less common with CrossEntropyLoss, but keep for robustness
                all_probs.extend(outputs.cpu().numpy())


    avg_loss = total_loss / total_samples if total_samples > 0 else 0
    accuracy = correct_predictions / total_samples if total_samples > 0 else 0

    # Calculate confusion matrix
    cm = confusion_matrix(all_true, all_preds)

    # Generate classification report using sklearn.metrics
    # Create labels for the report
    target_names = [f"Class {i}" for i in range(num_classes)]
    # Use zero_division=0 to prevent warnings for classes with no true samples
    report_dict = classification_report(all_true, all_preds, target_names=target_names, output_dict=True, zero_division=0)


    # Recalculate AUC-ROC carefully based on num_classes and y_probs shape
    auc_roc = None
    if len(np.unique(all_true)) > 1: # AUC-ROC requires at least two unique true classes
        if num_classes == 2 and np.array(all_probs).ndim == 1:
            auc_roc = roc_auc_score(all_true, all_probs)
        elif num_classes > 2 and np.array(all_probs).ndim == 2 and np.array(all_probs).shape[1] == num_classes:
            auc_roc = roc_auc_score(all_true, all_probs, multi_class='ovr', average='macro')
    
    # Calculate metrics for the return
    precision = precision_score(all_true, all_preds, average='macro', zero_division=0)
    recall = recall_score(all_true, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_true, all_preds, average='macro', zero_division=0)
    
    # Specificity for binary classification (Class 0 sensitivity)
    specificity = None
    if cm.shape == (2,2):
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) != 0 else 0


    # Calculate hardware metrics
    num_batches = len(data_loader)
    
    # Avoid division by zero
    time_ms_per_batch = total_time_ms / num_batches if num_batches > 0 else 0

    latency_ms_per_sample = total_time_ms / total_samples if total_samples > 0 else 0
    throughput_samples_per_sec = (total_samples / total_time_ms) * 1000 if total_time_ms > 0 else 0


    metrics = {
        "accuracy": accuracy,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict, # Now it's the actual dict from sklearn
        "test_loss": avg_loss,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "specificity": specificity,
        "auc_roc": auc_roc,
        "total_time_ms": total_time_ms,
        "total_samples": total_samples,
        "num_batches": num_batches,
        "time_ms_per_batch": time_ms_per_batch,
        "latency_ms_per_sample": latency_ms_per_sample,
        "throughput_samples_per_sec": throughput_samples_per_sec,
        "y_true": all_true,
        "y_pred": all_preds,
        "y_probs": np.array(all_probs).tolist() # Convert back to list for JSON serialization
    }
    return metrics


def run_pipeline():
    for task_idx, task in enumerate(config.TASKS_TO_RUN): # Use task_idx for the 'run' field
        dataset = task["dataset"]
        classification = task["classification"]
        task_id = f"{dataset}_{classification}"

        paths = config.DATASET_PATHS[dataset]
        sfreq = config.SAMPLING_FREQ[dataset]
        channels = config.CHANNEL_SELECTION.get(dataset, 'all')

        raw_data, raw_labels = load_dataset_raw(dataset, paths, classification)
        segments, labels = preprocess_signal(raw_data, raw_labels, dataset, sfreq, config.SEGMENT_LENGTH_SEC, channels)

        features, label_vec = [], []
        for i, seg in enumerate(segments):
            try:
                feats = extract_features(seg, fs=sfreq, wavelet=config.WAVELET_NAME,
                                         wavelet_level=config.WAVELET_LEVEL, stft_window='hann')
                features.append(feats)
                label_vec.append(labels[i])
            except:
                continue

        X = np.array(features)
        y = np.array(label_vec)

        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.GLOBAL_SEED)

        for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X, y)):
            result = {
                "dataset": dataset,
                "classification": classification,
                "model": "AdversarialTransformerSNNClassifier",
                "run": task_idx,
                "fold_idx": fold_idx, # Now correctly populated by fold_idx
                "feature_selection_used": config.USE_FEATURE_SELECTION,
                "feature_selection_method": config.FEATURE_SELECTION_METHOD if config.USE_FEATURE_SELECTION else "None",
                "mi_scores": {},
                "rfe_ranking": {},
                "num_features_selected": "N/A",
                "rfe_estimator_used": config.RFE_ESTIMATOR if config.USE_FEATURE_SELECTION and config.FEATURE_SELECTION_METHOD == 'rfe' else "N/A",
                "tuned_params": {
                    "lr": config.OPTIMIZER_CONFIGS["Adam"]["lr"],
                    "num_epochs": config.TRAINING_HYPERPARAMS["num_epochs"],
                    "batch_size": config.TRAINING_HYPERPARAMS["batch_size"],
                    "simulation_timesteps": 1,
                    "lif_beta": config.LIF_PARAMS["beta"],
                    "lif_threshold": config.LIF_PARAMS["threshold"],
                    "num_transformer_layers": config.DEFAULT_MODEL_PARAMS["AdversarialTransformerSNNClassifier"].get("num_transformer_layers", 1),
                    "num_heads": config.DEFAULT_MODEL_PARAMS["AdversarialTransformerSNNClassifier"].get("num_heads", 4),
                    "ff_dim": config.DEFAULT_MODEL_PARAMS["AdversarialTransformerSNNClassifier"].get("ff_dim", 128),
                    "dropout": config.DEFAULT_MODEL_PARAMS["AdversarialTransformerSNNClassifier"].get("dropout", 0.1),
                    "epsilon_adv": config.ADVERSARIAL_TRAINING_PARAMS.get("epsilon", 0.1),
                    "attack_method_adv": config.ADVERSARIAL_TRAINING_PARAMS.get("attack_method", "fgsm")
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

            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            if config.USE_FEATURE_SELECTION:
                if config.FEATURE_SELECTION_METHOD == 'mutual_info':
                    _, selected_idx, mi_scores = select_features_mutual_info(X_train, y_train, config.NUM_FEATURES_TO_SELECT)
                    result["mi_scores"] = {f"feature_{i}": score for i, score in enumerate(mi_scores.tolist())}
                elif config.FEATURE_SELECTION_METHOD == 'rfe':
                    _, selected_idx, rfe_ranks = select_features_rfe(X_train, y_train, config.NUM_FEATURES_TO_SELECT, config.RFE_ESTIMATOR)
                    # --- MODIFICATION START ---
                    if isinstance(rfe_ranks, np.ndarray):
                        result["rfe_ranking"] = {f"feature_{i}": rank for i, rank in enumerate(rfe_ranks.tolist())}
                    elif isinstance(rfe_ranks, list):
                        result["rfe_ranking"] = {f"feature_{i}": rank for i, rank in enumerate(rfe_ranks)}
                    else:
                        # Fallback if rfe_ranks is unexpectedly a dict or other type
                        print(f"Warning: rfe_ranks is of unexpected type {type(rfe_ranks)}. Storing as is or empty dict.")
                        result["rfe_ranking"] = rfe_ranks if isinstance(rfe_ranks, dict) else {}
                
                X_train = X_train[:, selected_idx]
                X_test = X_test[:, selected_idx]
                result["num_features_selected"] = X_train.shape[1]
            else:
                result["num_features_selected"] = X_train.shape[1] # All features used

            if dataset == "hauz":
                sm = SMOTE(random_state=42)
                X_train, y_train = sm.fit_resample(X_train, y_train)

            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

            train_dataset = EEGFeaturesDataset(X_train, y_train)
            test_dataset = EEGFeaturesDataset(X_test, y_test)

            train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=config.TRAINING_HYPERPARAMS["batch_size"], shuffle=True)
            test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=128) # Test batch size can be larger

            # --- Initialize model for the primary device (GPU if available, else CPU) ---
            model = AdversarialTransformerSNNClassifier(
                input_dim=X_train.shape[1],
                hidden_dim=128,
                num_classes=len(np.unique(y)),
                T=1,
                lif_params=config.LIF_PARAMS,
                num_transformer_layers=config.DEFAULT_MODEL_PARAMS["AdversarialTransformerSNNClassifier"].get("num_transformer_layers", 1),
                num_heads=config.DEFAULT_MODEL_PARAMS["AdversarialTransformerSNNClassifier"].get("num_heads", 4),
                ff_dim=config.DEFAULT_MODEL_PARAMS["AdversarialTransformerSNNClassifier"].get("ff_dim", 128),
                dropout=config.DEFAULT_MODEL_PARAMS["AdversarialTransformerSNNClassifier"].get("dropout", 0.1)
            ).to(DEVICE)

            optimizer = torch.optim.Adam(model.parameters(), lr=config.OPTIMIZER_CONFIGS["Adam"]["lr"])
            criterion = torch.nn.CrossEntropyLoss()

            # --- Training ---
            best_model_state_dict, train_loss_history, train_acc_history, val_loss_history, val_acc_history = train_model(
                model, train_loader, optimizer, criterion, DEVICE,
                num_epochs=config.TRAINING_HYPERPARAMS["num_epochs"],
                val_loader=test_loader,
                patience=config.EARLY_STOPPING_PARAMS["patience"],
                min_delta=config.EARLY_STOPPING_PARAMS["min_delta"]
            )

            model.load_state_dict(best_model_state_dict)

            # --- Evaluation on primary DEVICE (GPU/CPU as configured) ---
            print(f"--- Evaluating on {DEVICE} for {task_id} Fold {fold_idx} ---")
            device_eval_metrics = evaluate_model_with_timing(
                model, test_loader, DEVICE, num_classes=len(np.unique(y))
            )
            
            # Populate primary device metrics
            if DEVICE.type == 'cuda':
                result["hardware_metrics"]["gpu_time_ms_per_batch"] = device_eval_metrics["time_ms_per_batch"]
                result["hardware_metrics"]["gpu_latency_ms_per_sample"] = device_eval_metrics["latency_ms_per_sample"]
                result["hardware_metrics"]["gpu_throughput_samples_per_sec"] = device_eval_metrics["throughput_samples_per_sec"]
            else: # If DEVICE is CPU, these will be the CPU metrics
                result["hardware_metrics"]["cpu_time_ms_per_batch"] = device_eval_metrics["time_ms_per_batch"]
                result["hardware_metrics"]["cpu_latency_ms_per_sample"] = device_eval_metrics["latency_ms_per_sample"]
                result["hardware_metrics"]["cpu_throughput_samples_per_sec"] = device_eval_metrics["throughput_samples_per_sec"]


            # --- Separate Evaluation on CPU for comparison if primary device is GPU ---
            if DEVICE.type == 'cuda':
                print(f"--- Also evaluating on CPU for {task_id} Fold {fold_idx} for comparison ---")
                cpu_model = AdversarialTransformerSNNClassifier(
                    input_dim=X_train.shape[1],
                    hidden_dim=128,
                    num_classes=len(np.unique(y)),
                    T=1,
                    lif_params=config.LIF_PARAMS,
                    num_transformer_layers=config.DEFAULT_MODEL_PARAMS["AdversarialTransformerSNNClassifier"].get("num_transformer_layers", 1),
                    num_heads=config.DEFAULT_MODEL_PARAMS["AdversarialTransformerSNNClassifier"].get("num_heads", 4),
                    ff_dim=config.DEFAULT_MODEL_PARAMS["AdversarialTransformerSNNClassifier"].get("ff_dim", 128),
                    dropout=config.DEFAULT_MODEL_PARAMS["AdversarialTransformerSNNClassifier"].get("dropout", 0.1)
                )
                cpu_model.load_state_dict(best_model_state_dict) # Load the same trained weights
                cpu_model.to("cpu")

                cpu_test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=128) # Use same test loader
                cpu_eval_metrics = evaluate_model_with_timing(
                    cpu_model, cpu_test_loader, torch.device("cpu"), num_classes=len(np.unique(y))
                )

                result["hardware_metrics"]["cpu_time_ms_per_batch"] = cpu_eval_metrics["time_ms_per_batch"]
                result["hardware_metrics"]["cpu_latency_ms_per_sample"] = cpu_eval_metrics["latency_ms_per_sample"]
                result["hardware_metrics"]["cpu_throughput_samples_per_sec"] = cpu_eval_metrics["throughput_samples_per_sec"]
                
                # Calculate speedups
                gpu_lat = result["hardware_metrics"]["gpu_latency_ms_per_sample"]
                cpu_lat = result["hardware_metrics"]["cpu_latency_ms_per_sample"]
                gpu_th = result["hardware_metrics"]["gpu_throughput_samples_per_sec"]
                cpu_th = result["hardware_metrics"]["cpu_throughput_samples_per_sec"]

                result["hardware_metrics"]["gpu_cpu_speedup_latency"] = cpu_lat / gpu_lat if gpu_lat > 0 else "N/A"
                result["hardware_metrics"]["gpu_cpu_speedup_throughput"] = gpu_th / cpu_th if cpu_th > 0 else "N/A"
            elif DEVICE.type == 'cpu':
                 # If the primary device is CPU, no speedup calculation is relevant
                 result["hardware_metrics"]["gpu_cpu_speedup_latency"] = "N/A"
                 result["hardware_metrics"]["gpu_cpu_speedup_throughput"] = "N/A"

            # --- Update result with primary evaluation metrics ---
            # --- Update result with primary evaluation metrics ---
            acc = device_eval_metrics["accuracy"]
            cm_list = device_eval_metrics["confusion_matrix"] # Renamed to cm_list to avoid confusion
            report = device_eval_metrics["classification_report"]
            loss = device_eval_metrics["test_loss"]
            y_true = device_eval_metrics["y_true"]
            y_pred = device_eval_metrics["y_pred"]
            y_probs = device_eval_metrics["y_probs"] # Keep as numpy array if already converted

            # Convert cm_list back to numpy array for calculations
            cm_np = np.array(cm_list) # <--- ADDED THIS LINE

            result.update({
                "accuracy": acc,
                "loss": loss, # This is the test loss
                "f1_score": f1_score(y_true, y_pred, average='macro', zero_division=0),
                "precision": precision_score(y_true, y_pred, average='macro', zero_division=0),
                "recall": recall_score(y_true, y_pred, average='macro', zero_division=0),
                # Use cm_np here for shape and indexing
                "specificity": float(cm_np[0][0]) / (cm_np[0][0] + cm_np[0][1]) if cm_np.shape == (2,2) and (cm_np[0][0] + cm_np[0][1]) != 0 else None,
                "auc_roc": (roc_auc_score(y_true, y_probs) if (isinstance(y_probs, list) and np.array(y_probs).ndim == 1 and len(np.unique(y_true)) == 2)
                            else (roc_auc_score(y_true, y_probs, multi_class='ovr', average='macro') if (isinstance(y_probs, list) and np.array(y_probs).ndim == 2 and np.array(y_probs).shape[1] > 2 and len(np.unique(y_true)) > 1) else None)),
                "confusion_matrix": cm_list, # Store as list for JSON serialization
                "classification_report": report,
                "train_acc_history": train_acc_history,
                "train_loss_history": train_loss_history,
                "val_acc_history": val_acc_history,
                "val_loss_history": val_loss_history,
            })

            labels_unique = np.unique(y)
            labels_str = [f"Class {i}" for i in labels_unique]
            # Already have cm_np here, use it for plotting
            cm_norm = cm_np.astype('float') / cm_np.sum(axis=1)[:, np.newaxis] if cm_np.sum(axis=1).all() else cm_np # Handle division by zero
            plot_confusion_matrix(cm_norm, labels_str, f"{task_id} Fold {fold_idx}", os.path.join(CM_DIR, f"{task_id}_fold{fold_idx}_cm.png"))
            plot_training_curves(train_acc_history, val_acc_history, train_loss_history, val_loss_history, task_id, fold_idx)

            all_fold_results.append(result)

    with open(JSON_PATH, 'w') as f:
        json.dump(all_fold_results, f, indent=4)

    df = pd.DataFrame(all_fold_results)
    df.to_csv(CSV_PATH, index=False)

if __name__ == "__main__":
    run_pipeline()