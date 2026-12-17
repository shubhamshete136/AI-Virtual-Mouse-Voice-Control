import os
import glob
import pandas as pd
import numpy as np

def load_csvs_from_dir(data_dir):
    """Load all CSVs in a directory and return X (np.array) and y (np.array).
       Assumes last column is 'label' or the label column name is 'label'."""
    csvs = glob.glob(os.path.join(data_dir, "*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")
    dfs = []
    for f in csvs:
        dfs.append(pd.read_csv(f))
    df = pd.concat(dfs, ignore_index=True)
    if 'label' not in df.columns:
        # assume last column
        df = df.copy()
        df.columns = list(df.columns[:-1]) + ['label']
    y = df['label'].values
    X = df.drop(columns=['label']).values.astype(float)
    return X, y

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
