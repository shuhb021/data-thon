import pandas as pd
import os
import logging

# CONFIG - UPGRADED TO 50k
INPUT_FILE = "accepted_2007_to_2018Q4.csv"
OUTPUT_FILE = "loan_data_balanced.csv"
CHUNK_SIZE = 100_000
TARGET_PER_CLASS = 25_000  # Total 50,000 rows

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger()

def main():
    log.info("Generating Large Balanced Dataset (50,000 rows)...")
    
    paid_rows = []
    rejected_rows = []
    current_paid = 0
    current_rejected = 0
    
    # We only need these columns for the dashboard
    cols = ['loan_amnt', 'int_rate', 'installment', 'annual_inc', 'dti', 'fico_range_high', 
            'loan_status', 'home_ownership', 'addr_state', 'fico_range_low']
    
    reader = pd.read_csv(INPUT_FILE, chunksize=CHUNK_SIZE, usecols=cols, low_memory=False)
    
    for chunk in reader:
        paid = chunk[chunk['loan_status'] == 'Fully Paid']
        rejected = chunk[chunk['loan_status'] == 'Charged Off']
        
        if current_paid < TARGET_PER_CLASS:
            take = min(len(paid), TARGET_PER_CLASS - current_paid)
            paid_rows.append(paid.iloc[:take])
            current_paid += take
            
        if current_rejected < TARGET_PER_CLASS:
            take = min(len(rejected), TARGET_PER_CLASS - current_rejected)
            rejected_rows.append(rejected.iloc[:take])
            current_rejected += take
            
        if current_paid >= TARGET_PER_CLASS and current_rejected >= TARGET_PER_CLASS:
            break

    df_balanced = pd.concat(paid_rows + rejected_rows).sample(frac=1).reset_index(drop=True)
    df_balanced.to_csv(OUTPUT_FILE, index=False)
    log.info(f"SUCCESS: Saved 50,000 rows to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
