# src/utils/evaluator.py (FINAL CORRECTION)

import torch
import torch.nn.functional as F # Import F for softmax
from sklearn.metrics import classification_report, confusion_matrix # Import roc_auc_score is used in dg_journal.py not here
import numpy as np
from tqdm import tqdm

def evaluate_model(model, data_loader, device, num_classes, disable_tqdm=False, return_loss=False, return_preds_probs=False):
    """
    Evaluates the given model on a dataset.

    Args:
        model (torch.nn.Module): The model to evaluate.
        data_loader (torch.utils.data.DataLoader): DataLoader for the evaluation dataset.
        device (torch.device): The device (CPU or GPU) to run the evaluation on.
        num_classes (int): The number of output classes.
        disable_tqdm (bool): If True, disables the tqdm progress bar for batches.
        return_loss (bool): If True, also returns the average loss.
        return_preds_probs (bool): If True, returns all true labels, predicted labels,
                                    and predicted probabilities for further analysis (e.g., AUC-ROC).

    Returns:
        tuple: (accuracy, confusion_matrix, classification_report_dict, avg_loss, all_true_labels, all_pred_labels, all_pred_probs)
               avg_loss, all_true_labels, all_pred_labels, and all_pred_probs will be None if their
               respective `return_` flags are False.
    """
    model.eval()
    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    all_true_labels = []
    all_pred_labels = []
    all_pred_probs = []

    criterion = torch.nn.CrossEntropyLoss(reduction='sum')

    with torch.no_grad():
        for features, labels in tqdm(data_loader, desc="Evaluating", disable=disable_tqdm):
            features = features.to(device)
            labels = labels.to(device)

            outputs = model(features) # Model outputs (logits)

            # Calculate loss
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            # Convert logits to probabilities using softmax
            probs = F.softmax(outputs, dim=1)

            # Get predicted class (index of max probability/logit)
            _, predicted = torch.max(outputs.data, 1)

            total_samples += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()

            # Collect data for metrics (always collect, then decide what to return)
            all_true_labels.extend(labels.cpu().numpy())
            all_pred_labels.extend(predicted.cpu().numpy())
            all_pred_probs.extend(probs.cpu().numpy()) # Collect probabilities

    accuracy = correct_predictions / total_samples
    avg_loss = total_loss / total_samples

    # Convert lists to numpy arrays for sklearn metrics
    all_true_labels_np = np.array(all_true_labels)
    all_pred_labels_np = np.array(all_pred_labels)
    all_pred_probs_np = np.array(all_pred_probs)

    # Generate confusion matrix and classification report
    cm = confusion_matrix(all_true_labels_np, all_pred_labels_np)
    target_names = [f'Class {i}' for i in range(num_classes)]
    report_dict = classification_report(all_true_labels_np, all_pred_labels_np, output_dict=True, zero_division=0, target_names=target_names)

    # Prepare return values to ALWAYS be 7 elements, using None for non-requested ones
    final_avg_loss = avg_loss if return_loss else None
    final_true_labels = all_true_labels_np if return_preds_probs else None
    final_pred_labels = all_pred_labels_np if return_preds_probs else None
    final_pred_probs = all_pred_probs_np if return_preds_probs else None

    return (accuracy, cm, report_dict, final_avg_loss,
            final_true_labels, final_pred_labels, final_pred_probs)