"""
========================================================
  DATA CLEANER — Modified for 25k Row Limit
  Handles: Large Dataset (accepted_2007_to_2018Q4.csv)
========================================================
"""

import pandas as pd
import numpy as np
import os
import logging
from datetime import datetime

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────

INPUT_FILE       = "accepted_2007_to_2018Q4.csv"   # Huge 1.6GB file
OUTPUT_FILE      = "loan_data_25k.csv"             # Final subset
CHUNK_SIZE       = 10_000                          # Smaller chunks for easier control
MAX_ROWS_LIMIT   = 25_000                          # STOP after reaching this count

# Config for your specific dataset columns
NUMERIC_COLS     = ["loan_amnt", "funded_amnt", "int_rate", "installment", "annual_inc", "dti", "fico_range_high"]
REQUIRED_COLS    = ["id", "loan_status"]           # Must exist to be valid
FILL_STRATEGY    = "median"
OUTLIER_METHOD   = "iqr"
IQR_MULTIPLIER   = 1.5
REMOVE_DUPLICATES = True

LOG_FILE = f"cleaning_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

# ─────────────────────────────────────────────
#  LOGGING SETUP
# ─────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()]
)
log = logging.getLogger()

# ─────────────────────────────────────────────
#  CLEANING FUNCTIONS (Same logic as yours)
# ─────────────────────────────────────────────

def standardize_text(df):
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()
    return df

def remove_missing(df, required_cols, fill_strategy, numeric_cols):
    if required_cols:
        df = df.dropna(subset=[c for c in required_cols if c in df.columns])
    for col in numeric_cols:
        if col in df.columns:
            if fill_strategy == "median":
                df[col] = df[col].fillna(df[col].median())
    return df

def remove_outliers_iqr(df, numeric_cols, multiplier=1.5):
    for col in numeric_cols:
        if col in df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            df = df[(df[col] >= (Q1 - multiplier * IQR)) & (df[col] <= (Q3 + multiplier * IQR))]
    return df

# ─────────────────────────────────────────────
#  MAIN PIPELINE
# ─────────────────────────────────────────────

def main():
    log.info(f"PIPELINE START -> Target: {MAX_ROWS_LIMIT} rows")
    
    if not os.path.exists(INPUT_FILE):
        log.error(f"File not found: {INPUT_FILE}")
        return

    total_rows_out = 0
    first_chunk = True

    # Use iterator to handle huge file memory-efficiently
    reader = pd.read_csv(INPUT_FILE, chunksize=CHUNK_SIZE, low_memory=False)

    for chunk in reader:
        # Step 1: Standardize & Basic Cleaning
        chunk = standardize_text(chunk)
        
        # Step 2: Handle Missing
        chunk = remove_missing(chunk, REQUIRED_COLS, FILL_STRATEGY, NUMERIC_COLS)

        # Step 3: Remove Outliers
        chunk = remove_outliers_iqr(chunk, NUMERIC_COLS, IQR_MULTIPLIER)

        # Step 4: Duplicates
        if REMOVE_DUPLICATES:
            chunk = chunk.drop_duplicates()

        # Check if we need more rows to reach the limit
        remaining_needed = MAX_ROWS_LIMIT - total_rows_out
        
        if remaining_needed <= 0:
            break

        # If chunk has more than we need, trim it
        if len(chunk) > remaining_needed:
            chunk = chunk.iloc[:remaining_needed]

        # Save to output
        mode = "w" if first_chunk else "a"
        chunk.to_csv(OUTPUT_FILE, mode=mode, header=first_chunk, index=False)
        
        total_rows_out += len(chunk)
        first_chunk = False
        
        log.info(f"Processed chunk. Total cleaned rows saved: {total_rows_out}")

        if total_rows_out >= MAX_ROWS_LIMIT:
            log.info(f"Reached limit of {MAX_ROWS_LIMIT} rows. Stopping.")
            break

    log.info(f"SUCCESS: Saved {total_rows_out} cleaned rows to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
