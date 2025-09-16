# src/utils/trainer.py

import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import accuracy_score
import numpy as np
import copy
import snntorch.utils as snn_utils
from src.utils.evaluator import evaluate_model # Keep this line, it's correct

# --- Helper for adversarial examples ---
def create_adversarial_example(model, X, y, criterion, epsilon, attack_method="fgsm", pgd_iterations=10, pgd_alpha=0.01, device='cpu'):
    model.eval() # Set model to eval mode for attack generation
    
    X_adv = X.clone().detach().to(device)
    X_adv.requires_grad = True

    if attack_method == "fgsm":
        output = model(X_adv)
        loss = criterion(output, y)
        
        model.zero_grad() 
        loss.backward()
        
        data_grad = X_adv.grad.data
        X_adv = X_adv + epsilon * data_grad.sign()
        
        X_adv = torch.clamp(X_adv, X.min(), X.max())
        
    # --- CHANGE THIS LINE BACK TO 'pgd' ---
    elif attack_method == "pgd": 
    # --- END CHANGE ---
        rand_noise = (2 * torch.rand_like(X) - 1) * epsilon
        X_adv = X.clone().detach() + rand_noise.to(device)
        X_adv = torch.clamp(X_adv, X.min(), X.max()).requires_grad_(True)
        
        for _ in range(pgd_iterations):
            output = model(X_adv)
            loss = criterion(output, y)
            
            model.zero_grad()
            loss.backward()
            
            data_grad = X_adv.grad.data
            X_adv = X_adv + pgd_alpha * data_grad.sign()
            
            X_adv = torch.clamp(X_adv, X.min(), X.max())
            X_adv = (X + (X_adv - X).clamp(-epsilon, epsilon)).detach().requires_grad_(True)
            
    else:
        # --- CHANGE THIS LINE BACK TO 'pgd' ---
        raise ValueError(f"Unsupported attack method: {attack_method}. Choose 'fgsm' or 'pgd'.")
        # --- END CHANGE ---

    model.train() # Set model back to train mode after attack generation
    return X_adv.detach()


def train_model(model, train_loader, optimizer, criterion, device, num_epochs,
                val_loader=None, patience=None, min_delta=0.001, monitor_metric="val_accuracy",
                disable_tqdm=False, adversarial_params=None):
    # ... (rest of your train_model function code) ...
    model.train()

    train_loss_history = []
    train_acc_history = []
    val_loss_history = []
    val_acc_history = []
    
    best_val_metric = -float('inf') if "accuracy" in monitor_metric else float('inf')
    
    best_model_state_dict = copy.deepcopy(model.state_dict())
    
    epochs_no_improve = 0
    early_stop_triggered = False

    use_adversarial_training = adversarial_params and adversarial_params.get("use_adversarial_training", False)
    if use_adversarial_training:
        print("--- INFO: Adversarial Training is ENABLED. ---")
        epsilon = adversarial_params.get("epsilon", 0.1)
        attack_method = adversarial_params.get("attack_method", "fgsm")
        pgd_iterations = adversarial_params.get("pgd_iterations", 10)
        pgd_alpha = adversarial_params.get("pgd_alpha", 0.01)
        adversarial_loss_weight = adversarial_params.get("adversarial_loss_weight", 0.5)
        
        # This check is still correct as it uses the `attack_method` variable correctly
        if attack_method == 'pgd' and pgd_alpha > epsilon: 
            print(f"--- WARNING: PGD alpha ({pgd_alpha}) is greater than epsilon ({epsilon}). This might lead to unstable attacks. Setting alpha to epsilon/pgd_iterations.")
            pgd_alpha = epsilon / pgd_iterations


    for epoch in tqdm(range(num_epochs), desc="Training Epochs", disable=disable_tqdm):
        model.train()
        running_loss = 0.0
        all_train_preds = []
        all_train_targets = []
        
        batch_loop = tqdm(train_loader, leave=False, disable=disable_tqdm, desc=f"Epoch {epoch+1}/{num_epochs} Batch")
        for data, targets in batch_loop:
            data = data.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            
            snn_utils.reset(model)

            if use_adversarial_training:
                X_adv = create_adversarial_example(
                    model, data, targets, criterion, epsilon, 
                    attack_method, pgd_iterations, pgd_alpha, device
                )
                
                optimizer.zero_grad()

                outputs_clean = model(data)
                loss_clean = criterion(outputs_clean, targets)

                snn_utils.reset(model) 
                
                outputs_adv = model(X_adv)
                loss_adv = criterion(outputs_adv, targets)

                loss = (1 - adversarial_loss_weight) * loss_clean + adversarial_loss_weight * loss_adv
                
                outputs_for_accuracy = outputs_clean 

            else:
                outputs = model(data)
                loss = criterion(outputs, targets)
                outputs_for_accuracy = outputs

            loss.backward()
            optimizer.step()
            running_loss += loss.item()

            predicted_labels = torch.argmax(outputs_for_accuracy, dim=1)
            all_train_preds.extend(predicted_labels.cpu().numpy())
            all_train_targets.extend(targets.cpu().numpy())

            batch_loop.set_postfix(batch_loss=loss.item())

        avg_train_loss = running_loss / len(train_loader)
        train_accuracy = accuracy_score(all_train_targets, all_train_preds)
        
        train_loss_history.append(avg_train_loss)
        train_acc_history.append(train_accuracy)
        
        if val_loader is not None and patience is not None:
            model.eval()
            
            val_accuracy, _, _, val_loss, _, _, _ = evaluate_model( model, val_loader, device, num_classes=model.num_classes,
                                                                    disable_tqdm=True, return_loss=True, return_preds_probs=False )
            
            val_loss_history.append(val_loss)
            val_acc_history.append(val_accuracy)
            
            current_monitor_score = val_accuracy if "accuracy" in monitor_metric else val_loss
            
            improved = False
            if "accuracy" in monitor_metric:
                if current_monitor_score > best_val_metric + min_delta:
                    best_val_metric = current_monitor_score
                    best_model_state_dict = copy.deepcopy(model.state_dict())
                    epochs_no_improve = 0
                    improved = True
            elif "loss" in monitor_metric:
                if current_monitor_score < best_val_metric - min_delta:
                    best_val_metric = current_monitor_score
                    best_model_state_dict = copy.deepcopy(model.state_dict())
                    epochs_no_improve = 0
                    improved = True
                
            if not improved:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"Early stopping triggered at epoch {epoch+1}. No improvement in {monitor_metric} for {patience} epochs.")
                    early_stop_triggered = True
                    break

            model.train()

        val_info_str = ""
        if val_loader is not None and patience is not None:
            val_info_str = f", Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}"
            print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {avg_train_loss:.4f}, Train Acc: {train_accuracy:.4f}{val_info_str}, No Improve Epochs: {epochs_no_improve}/{patience}")
        else:
            print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {avg_train_loss:.4f}, Train Acc: {train_accuracy:.4f}")

    print("Training complete.")
    return best_model_state_dict, train_loss_history, train_acc_history, val_loss_history, val_acc_history