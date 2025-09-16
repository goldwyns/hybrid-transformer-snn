# src/utils/feature_selection.py

import numpy as np
from sklearn.feature_selection import mutual_info_classif, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
import torch

def select_features_mutual_info(X, y, num_features_to_select):
    """
    Selects top features based on Mutual Information (MI) scores.

    Args:
        X (np.ndarray or torch.Tensor): The feature matrix (samples x features).
        y (np.ndarray or torch.Tensor): The target labels (samples).
        num_features_to_select (int): The number of top features to select.

    Returns:
        tuple: (X_selected, selected_feature_indices, mi_scores_dict)
    """
    if isinstance(X, torch.Tensor):
        X_np = X.cpu().numpy()
    else:
        X_np = X

    if isinstance(y, torch.Tensor):
        y_np = y.cpu().numpy()
    else:
        y_np = y

    mi_scores = mutual_info_classif(X_np, y_np, random_state=42)

    n_features_actual = min(num_features_to_select, X_np.shape[1])
    
    sorted_indices = np.argsort(mi_scores)[::-1]
    selected_feature_indices = sorted_indices[:n_features_actual]

    X_selected = X_np[:, selected_feature_indices]
    
    print(f"Mutual Information: Selected {X_selected.shape[1]} features out of {X_np.shape[1]}.")
    # For printing, you might want to show the original feature indices and their scores
    # Create a dictionary to store MI scores with original feature indices as keys
    mi_scores_dict = {str(idx): float(score) for idx, score in enumerate(mi_scores)}
    print(f"Top MI scores (max {n_features_actual}): {mi_scores[selected_feature_indices]}") # Still print top actual scores

    return X_selected, selected_feature_indices, mi_scores_dict # Return the dictionary here


def select_features_rfe(X, y, num_features_to_select, estimator_name='LogisticRegression'):
    """
    Selects features using Recursive Feature Elimination (RFE).

    Args:
        X (np.ndarray or torch.Tensor): The feature matrix (samples x features).
        y (np.ndarray or torch.Tensor): The target labels (samples).
        num_features_to_select (int): The number of features to select.
        estimator_name (str): The base estimator for RFE ('LogisticRegression', 'SVC', 'RandomForestClassifier').

    Returns:
        tuple: (X_selected, selected_feature_indices, rfe_ranking_dict)
    """
    if isinstance(X, torch.Tensor):
        X_np = X.cpu().numpy()
    else:
        X_np = X

    if isinstance(y, torch.Tensor):
        y_np = y.cpu().numpy()
    else:
        y_np = y

    # Choose the base estimator
    if estimator_name == 'LogisticRegression':
        estimator = LogisticRegression(solver='liblinear', random_state=42, max_iter=1000)
    elif estimator_name == 'SVC':
        estimator = SVC(kernel='linear', random_state=42, C=1.0)
    elif estimator_name == 'RandomForestClassifier':
        estimator = RandomForestClassifier(n_estimators=100, random_state=42)
    else:
        raise ValueError(f"Unknown estimator: {estimator_name}. Choose from 'LogisticRegression', 'SVC', 'RandomForestClassifier'.")

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X_np)

    n_features_actual = min(num_features_to_select, X_scaled.shape[1])
    if n_features_actual == 0:
        print("RFE: num_features_to_select is 0 or less, returning all features.")
        # Return all features if selection is 0 or less
        # For consistency, return an empty dict for ranking if no selection was made
        return X_np, np.arange(X_np.shape[1]), {} 

    # Handle cases where n_features_actual is greater than or equal to total features
    if n_features_actual >= X_scaled.shape[1]:
        print(f"RFE: num_features_to_select ({n_features_actual}) is >= total features ({X_scaled.shape[1]}). Skipping RFE, returning all features.")
        # For consistency, return a dict with all features having rank 1 if no RFE was performed
        all_features_ranking = {str(i): 1 for i in range(X_np.shape[1])}
        return X_np, np.arange(X_np.shape[1]), all_features_ranking


    rfe = RFE(estimator=estimator, n_features_to_select=n_features_actual, step=1)
    rfe.fit(X_scaled, y_np)

    selected_feature_indices = np.where(rfe.support_)[0]
    X_selected = X_np[:, selected_feature_indices]

    # --- MODIFICATION START ---
    # Convert rfe.ranking_ (numpy array) to a dictionary
    # The key will be the original feature index (as a string) and the value will be its rank.
    # rfe.ranking_ has shape (num_original_features,)
    rfe_ranking_dict = {str(i): int(rank) for i, rank in enumerate(rfe.ranking_)}
    # --- MODIFICATION END ---
    
    print(f"RFE ({estimator_name}): Selected {X_selected.shape[1]} features out of {X_np.shape[1]}.")
    # For displaying the ranks of selected features in a readable format (optional, for debug)
    selected_feature_ranks_for_print = {str(idx): rfe_ranking_dict[str(idx)] for idx in selected_feature_indices}
    print(f"Selected feature ranks (lower is better): {selected_feature_ranks_for_print}")

    return X_selected, selected_feature_indices, rfe_ranking_dict # Return the dictionary