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

def run_pipeline():
    for task in config.TASKS_TO_RUN:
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
            result = {"task_id": task_id, "fold": fold_idx}

            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            if config.USE_FEATURE_SELECTION:
                if config.FEATURE_SELECTION_METHOD == 'mutual_info':
                    _, selected_idx, mi_scores = select_features_mutual_info(X_train, y_train, config.NUM_FEATURES_TO_SELECT)
                    result["mi_scores"] = mi_scores
                elif config.FEATURE_SELECTION_METHOD == 'rfe':
                    _, selected_idx, rfe_ranks = select_features_rfe(X_train, y_train, config.NUM_FEATURES_TO_SELECT, config.RFE_ESTIMATOR)
                    result["rfe_ranking"] = rfe_ranks
                else:
                    selected_idx = np.arange(X_train.shape[1])
                X_train = X_train[:, selected_idx]
                X_test = X_test[:, selected_idx]

            if dataset == "hauz":
                sm = SMOTE(random_state=42)
                X_train, y_train = sm.fit_resample(X_train, y_train)

            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

            train_dataset = EEGFeaturesDataset(X_train, y_train)
            test_dataset = EEGFeaturesDataset(X_test, y_test)

            train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=config.TRAINING_HYPERPARAMS["batch_size"], shuffle=True)
            test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=128)

            model = AdversarialTransformerSNNClassifier(
                input_dim=X_train.shape[1],
                hidden_dim=128,
                num_classes=len(np.unique(y)),
                T=1,
                lif_params=config.LIF_PARAMS,
                num_transformer_layers=2,
                num_heads=8,
                ff_dim=256,
                dropout=0.1
            ).to(DEVICE)

            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            criterion = torch.nn.CrossEntropyLoss()

            best_model, train_loss, train_acc, val_loss, val_acc = train_model(
                model, train_loader, optimizer, criterion, DEVICE,
                num_epochs=config.TRAINING_HYPERPARAMS["num_epochs"],
                val_loader=test_loader,
                patience=config.EARLY_STOPPING_PARAMS["patience"],
                min_delta=config.EARLY_STOPPING_PARAMS["min_delta"]
            )

            model.load_state_dict(best_model)

            acc, cm, report, loss, y_true, y_pred, y_probs = evaluate_model(
                model, test_loader, DEVICE, num_classes=len(np.unique(y)),
                disable_tqdm=True, return_loss=True, return_preds_probs=True
            )

            result.update({
                "accuracy": acc,
                "loss": loss,
                "f1_score": f1_score(y_true, y_pred, average='macro'),
                "precision": precision_score(y_true, y_pred, average='macro'),
                "recall": recall_score(y_true, y_pred, average='macro'),
                "specificity": float(cm[0][0]) / (cm[0][0] + cm[0][1]) if cm.shape == (2,2) else None,
                "auc_roc": (roc_auc_score(y_true, y_probs[:, 1]) if y_probs.ndim == 2 and y_probs.shape[1] == 2
    else roc_auc_score(y_true, y_probs, multi_class='ovr', average='macro') if y_probs.ndim == 2 and y_probs.shape[1] > 2
    else None
) if len(np.unique(y_true)) > 1 else None,
                "confusion_matrix": cm.tolist(),
                "classification_report": report
            })

            labels = [f"Class {i}" for i in range(len(np.unique(y)))]
            cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            plot_confusion_matrix(cm_norm, labels, f"{task_id} Fold {fold_idx}", os.path.join(CM_DIR, f"{task_id}_fold{fold_idx}_cm.png"))
            plot_training_curves(train_acc, val_acc, train_loss, val_loss, task_id, fold_idx)

            all_fold_results.append(result)

    with open(JSON_PATH, 'w') as f:
        json.dump(all_fold_results, f, indent=4)

    df = pd.DataFrame(all_fold_results)
    df.to_csv(CSV_PATH, index=False)

if __name__ == "__main__":
    run_pipeline()
