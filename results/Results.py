import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- Configuration ---
# IMPORTANT: Update this path to your actual JSON results file
json_file_path = "D:\\Research_Experiments\\epilepsy_project2\\results\\robust_results_20250803_123716.json"

# Directory to save summary CSVs and (optionally) new plots
output_dir = "D:\\Research_Experiments\\epilepsy_project2\\results\\analysis_summary"
os.makedirs(output_dir, exist_ok=True)

# Define core performance metrics to analyze
performance_metrics = [
    "accuracy", "f1_score", "precision", "recall", "specificity", "auc_roc", "loss"
]

# Define hardware metrics to analyze
hardware_metrics = [
    "gpu_time_ms_per_batch", "gpu_latency_ms_per_sample", "gpu_throughput_samples_per_sec",
    "cpu_time_ms_per_batch", "cpu_latency_ms_per_sample", "cpu_throughput_samples_per_sec",
    "gpu_cpu_speedup_latency", "gpu_cpu_speedup_throughput"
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
# This is the crucial fix: create the 'task_id' column from existing 'dataset' and 'classification'
if 'dataset' in df.columns and 'classification' in df.columns:
    df['task_id'] = df['dataset'] + '_' + df['classification']
    print(f"Unique tasks: {df['task_id'].nunique()}")
    print(f"Example task_ids: {df['task_id'].unique()}")
else:
    print("Error: 'dataset' or 'classification' columns not found in DataFrame. Cannot reconstruct 'task_id'.")
    exit()

# --- 2. Analyze Performance Metrics ---
print("\n--- Performance Metrics Summary (Mean \u00b1 Std Dev) ---") # Using unicode for ±

# Ensure numeric types, coerce errors for 'N/A' or None values
for metric in performance_metrics:
    # Use pd.to_numeric for metrics that might have 'N/A' from initialization
    df[metric] = pd.to_numeric(df[metric], errors='coerce')

# Group by task_id and aggregate mean and standard deviation
summary_performance = df.groupby("task_id")[performance_metrics].agg(['mean', 'std'])

# Format as string for paper-style table
formatted_performance_summary = summary_performance.copy()
for col in performance_metrics:
    mean_val = summary_performance[(col, 'mean')]
    std_val = summary_performance[(col, 'std')]
    
    # Handle cases where std might be NaN (e.g., if only one data point or no variability)
    # Also handle cases where mean_val itself might be NaN (e.g., all 'N/A' for a metric)
    formatted_performance_summary[(col, 'formatted')] = mean_val.round(4).astype(str) + " \u00b1 " + \
                                                      std_val.fillna(0).round(4).astype(str)
    # If mean is NaN, set to 'N/A'
    formatted_performance_summary.loc[mean_val.isna(), (col, 'formatted')] = "N/A"

# Extract only formatted columns and flatten multi-index for display/CSV
table_performance_df = formatted_performance_summary.loc[:, pd.IndexSlice[:, 'formatted']]
table_performance_df.columns = [col[0] for col in table_performance_df.columns]

# Sort by accuracy
table_performance_df = table_performance_df.sort_values("accuracy", ascending=False)

# Print to console
print(table_performance_df.to_string())

# Save to CSV
performance_csv_path = os.path.join(output_dir, "performance_metrics_summary.csv")
table_performance_df.to_csv(performance_csv_path)
print(f"\nPerformance metrics summary saved to: {performance_csv_path}")


# --- 3. Analyze Hardware Metrics ---
print("\n--- Hardware Metrics Summary (Mean \u00b1 Std Dev) ---")

# Extract hardware metrics, they are nested in the JSON/DataFrame
# This requires json_normalize to flatten the 'hardware_metrics' dictionary column
# Need to copy to avoid SettingWithCopyWarning if df['hardware_metrics'] points to original data
df_hardware_extracted = df.copy() # Start with a copy of the main DataFrame
df_hardware_extracted = pd.json_normalize(df_hardware_extracted['hardware_metrics'])
df_hardware_extracted = pd.concat([df['task_id'], df_hardware_extracted], axis=1) # Add task_id back for grouping

# Ensure numeric types for hardware metrics
for col in hardware_metrics:
    df_hardware_extracted[col] = pd.to_numeric(df_hardware_extracted[col], errors='coerce')

# Group by task and calculate mean ± std for hardware metrics
summary_hardware = df_hardware_extracted.groupby("task_id")[hardware_metrics].agg(['mean', 'std'])

formatted_hardware_summary = summary_hardware.copy()
for col in hardware_metrics:
    mean_val = summary_hardware[(col, 'mean')]
    std_val = summary_hardware[(col, 'std')]

    formatted_hardware_summary[(col, 'formatted')] = mean_val.round(4).astype(str) + " \u00b1 " + \
                                                    std_val.fillna(0).round(4).astype(str)
    formatted_hardware_summary.loc[mean_val.isna(), (col, 'formatted')] = "N/A"

# Extract only formatted columns and flatten multi-index
table_hardware_df = formatted_hardware_summary.loc[:, pd.IndexSlice[:, 'formatted']]
table_hardware_df.columns = [col[0] for col in table_hardware_df.columns]

# Print to console
print(table_hardware_df.to_string())

# Save to CSV
hardware_csv_path = os.path.join(output_dir, "hardware_metrics_summary.csv")
table_hardware_df.to_csv(hardware_csv_path)
print(f"\nHardware metrics summary saved to: {hardware_csv_path}")

# --- 4. Optional: Visualize specific training curves and confusion matrices ---
# This part assumes you've already generated the plots during your main pipeline run
# and they are saved in your CM_DIR and PLOT_DIR.
# This section is for *viewing* them, not regenerating them from raw data within this script.

print("\n--- Visualization Guidance ---")
print("Confusion matrices and training curves are generated by your main pipeline script.")
print("You can find them in your 'results/confusion_matrices' and 'results/training_curves' folders.")

# Example of how you might pick one to show (adjust task_id and fold_idx as needed)
# Pick a task to inspect
example_task_id = 'bonn_bonn_s_z' # Example: change this to any task_id from your output
if example_task_id in df['task_id'].unique():
    # Find the fold with the highest accuracy for this task
    # Note: .idxmax() might return the first occurrence if there are ties
    best_fold_row_idx = df[df['task_id'] == example_task_id]['accuracy'].idxmax()
    example_fold_idx = df.loc[best_fold_row_idx, 'fold_idx']

    print(f"\nExample Visualization for: Task '{example_task_id}', Best Fold '{example_fold_idx}' (based on accuracy)")

    # Assuming your main script saved plots in these directories
    cm_dir = "D:\\Research_Experiments\\epilepsy_project2\\results\\confusion_matrices" # Update path
    plot_dir = "D:\\Research_Experiments\\epilepsy_project2\\results\\training_curves" # Update path

    cm_file = os.path.join(cm_dir, f"{example_task_id}_fold{example_fold_idx}_cm.png")
    curve_file = os.path.join(plot_dir, f"{example_task_id}_fold{example_fold_idx}_curves.png")

    if os.path.exists(cm_file):
        print(f"Confusion Matrix: {cm_file}")
        # To display the image if running in an interactive environment (e.g., Jupyter Notebook)
        # from IPython.display import Image, display
        # display(Image(filename=cm_file))
    else:
        print(f"Confusion Matrix file not found: {cm_file}")

    if os.path.exists(curve_file):
        print(f"Training Curves: {curve_file}")
        # To display the image if running in an interactive environment
        # display(Image(filename=curve_file))
    else:
        print(f"Training Curves file not found: {curve_file}")
else:
    print(f"\nTask ID '{example_task_id}' not found in results. Cannot provide visualization guidance.")

print("\nAnalysis complete. Check the generated CSV files in the 'analysis_summary' directory.")
print("These CSVs can be easily copied and pasted into LaTeX tables or used for further visualization.")