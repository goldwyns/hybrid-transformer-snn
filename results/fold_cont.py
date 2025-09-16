import pandas as pd
import json
import os

# --- Configuration ---
# IMPORTANT: Update this path to your actual JSON results file
json_file_path = "D:\\Research_Experiments\\epilepsy_project2\\results\\robust_results_20250803_123716.json"

# Directory to save the best run summary CSV
output_dir = "D:\\Research_Experiments\\epilepsy_project2\\results\\analysis_summary"
os.makedirs(output_dir, exist_ok=True)

# Define core performance metrics to extract for the best run
# This will include all metrics for that specific best fold
metrics_to_extract = [
    "accuracy", "f1_score", "precision", "recall", "specificity", "auc_roc", "loss",
    "train_acc_history", "train_loss_history", "val_acc_history", "val_loss_history",
    "confusion_matrix", "classification_report", "y_true", "y_pred", "y_probs",
    "hardware_metrics" # Include nested dict for hardware details of that best run
]

# --- 1. Load Data ---
try:
    with open(json_file_path, 'r') as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    print(f"Successfully loaded data from: {json_file_path}")
    print(f"Total entries: {len(df)}")

except FileNotFoundError:
    print(f"Error: JSON file not found at {json_file_path}. Please check the path.")
    exit()
except json.JSONDecodeError:
    print(f"Error: Could not decode JSON from {json_file_path}. The file might be corrupted or malformed.")
    exit()
except Exception as e:
    print(f"An unexpected error occurred while loading data: {e}")
    exit()

# --- Reconstruct 'task_id' ---
if 'dataset' in df.columns and 'classification' in df.columns:
    df['task_id'] = df['dataset'] + '_' + df['classification']
    print(f"Unique tasks: {df['task_id'].nunique()}")
    print(f"Example task_ids: {df['task_id'].unique()}")
else:
    print("Error: 'dataset' or 'classification' columns not found in DataFrame. Cannot reconstruct 'task_id'.")
    exit()

# Ensure accuracy is numeric for comparison
df['accuracy'] = pd.to_numeric(df['accuracy'], errors='coerce')


# --- 2. Find the Best Performance Run (Fold) for Each Task ---
print("\n--- Identifying Best Performance Run (by Accuracy) for Each Task ---")

best_runs_list = []
for task_id, group in df.groupby("task_id"):
    # Find the row index of the maximum accuracy within this task's group
    # .idxmax() returns the index of the first occurrence in case of ties
    best_run_idx = group['accuracy'].idxmax()

    # Get the full row (series) for this best run
    best_run_data = df.loc[best_run_idx]

    # Create a dictionary for this best run, extracting relevant info
    best_run_info = {
        "task_id": task_id,
        "best_fold_idx": best_run_data['fold_idx'],
        "best_accuracy": best_run_data['accuracy'],
        "best_f1_score": best_run_data['f1_score'],
        "best_precision": best_run_data['precision'],
        "best_recall": best_run_data['recall'],
        "best_specificity": best_run_data['specificity'],
        "best_auc_roc": best_run_data['auc_roc'],
        "best_loss": best_run_data['loss'],
        # Store paths to generated plots for this best fold
        "cm_plot_path": os.path.join("results", "confusion_matrices", f"{task_id}_fold{best_run_data['fold_idx']}_cm.png"),
        "curves_plot_path": os.path.join("results", "training_curves", f"{task_id}_fold{best_run_data['fold_idx']}_curves.png")
    }
    
    # Optionally, include the raw history data (loss/acc curves) and other detailed reports
    # This might make the CSV very wide or the JSON hard to read directly,
    # but provides all data for that best run.
    for metric in metrics_to_extract:
        if metric in best_run_data:
            # Handle list/dict types for direct storage in JSON-like structure
            if isinstance(best_run_data[metric], (list, dict)):
                best_run_info[f"raw_{metric}"] = best_run_data[metric]
            else: # For simple values, just store
                best_run_info[f"raw_{metric}"] = best_run_data[metric]


    best_runs_list.append(best_run_info)

# Create a DataFrame from the list of best runs
best_runs_df = pd.DataFrame(best_runs_list)

# You might want to reorder columns for better readability
ordered_cols = ["task_id", "best_fold_idx", "best_accuracy", "best_f1_score", "best_precision",
                "best_recall", "best_specificity", "best_auc_roc", "best_loss",
                "cm_plot_path", "curves_plot_path"]
# Add any other 'raw_' metrics if they are desired in the main summary DF
# Filter out columns that might not exist for all tasks (e.g., specificity for multi-class)
actual_ordered_cols = [col for col in ordered_cols if col in best_runs_df.columns]
best_runs_df = best_runs_df[actual_ordered_cols]


# --- 3. Display and Save Results ---
print("\n--- Summary of Best Run for Each Task ---")
# Print the best runs summary to console (limited columns for readability)
print(best_runs_df[[
    "task_id", "best_fold_idx", "best_accuracy", "best_f1_score", "best_auc_roc", "best_loss"
]].to_string())

# Save the comprehensive best runs data to a JSON file (better for nested data)
best_runs_json_path = os.path.join(output_dir, "best_performance_runs.json")
# Using records format for easier loading back into list of dicts if needed
best_runs_df.to_json(best_runs_json_path, orient="records", indent=4)
print(f"\nComprehensive best performance run data saved to: {best_runs_json_path}")

# Optionally, save a simplified CSV (nested lists/dicts will be stringified)
best_runs_csv_path = os.path.join(output_dir, "best_performance_runs_summary.csv")
best_runs_df[[
    "task_id", "best_fold_idx", "best_accuracy", "best_f1_score", "best_precision",
    "best_recall", "best_specificity", "best_auc_roc", "best_loss",
    "cm_plot_path", "curves_plot_path"
]].to_csv(best_runs_csv_path, index=False)
print(f"Simplified best performance runs summary saved to: {best_runs_csv_path}")

print("\nAnalysis complete.")
print("Remember to use the mean \u00b1 standard deviation for your main results tables in the paper.")
print("The 'best_performance_runs.json' (and simplified CSV) are useful for identifying specific plots for figures.")