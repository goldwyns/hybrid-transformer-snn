import pandas as pd
import json
import os

# Define the path to your results file
RESULTS_DIR = "results" # Assuming this is where your results are saved
ALL_RESULTS_FILE = os.path.join(RESULTS_DIR, "all_experiment_results.json")

# Load the JSON data
try:
    with open(ALL_RESULTS_FILE, 'r') as f:
        all_task_results = json.load(f)
except FileNotFoundError:
    print(f"Error: Results file not found at {ALL_RESULTS_FILE}")
    all_task_results = []
except json.JSONDecodeError:
    print(f"Error: Could not decode JSON from {ALL_RESULTS_FILE}. File might be corrupted.")
    all_task_results = []

if not all_task_results:
    print("No results to display. Run your experiment script first.")