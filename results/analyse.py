import pandas as pd

# Load JSON as DataFrame
df = pd.read_json("C:\\Users\\RnR\\Experiments\\epilepsy_project\\results\\robust_results_20250722_092302.json")

# Select key metrics
metrics = ["accuracy", "f1_score", "precision", "recall", "specificity", "auc_roc", "loss"]

# Group by task and calculate mean ± std
summary = df.groupby("task_id")[metrics].agg(['mean', 'std'])

# Format as string for paper-style table
formatted_summary = summary.copy()
for col in metrics:
    formatted_summary[(col, 'formatted')] = summary[(col, 'mean')].round(4).astype(str) + " ± " + summary[(col, 'std')].round(4).astype(str)

# Extract only formatted columns
table_df = formatted_summary.loc[:, pd.IndexSlice[:, 'formatted']]
table_df.columns = [col[0] for col in table_df.columns]  # Flatten multi-index

# Sort by accuracy or any other metric
table_df = table_df.sort_values("accuracy", ascending=False)

# Save for LaTeX or CSV usage
table_df.to_csv("C:\\Users\\RnR\\Experiments\\epilepsy_project\\results\\final_results_summary.csv")

# Display
table_df
