import pandas as pd
import numpy as np
from pytorch_tabnet.tab_model import TabNetClassifier
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

# ─────────────────────────────────────────────
#  1. FEATURE ENGINEERING LOGIC
# ─────────────────────────────────────────────

def add_all_features(df):
    # Credit Score Features
    df['credit_score'] = (df['fico_range_low'] + df['fico_range_high']) / 2
    df['credit_score_category'] = pd.cut(df['credit_score'], 
                                        bins=[0, 650, 700, 750, 900], 
                                        labels=["Poor", "Fair", "Good", "Excellent"])
    
    # Income & Installment Features
    df['annual_inc'] = df['annual_inc'].replace(0, 1)
    df['installment_to_income_ratio'] = df['installment'] / df['annual_inc']
    
    df['income_category'] = pd.cut(df['annual_inc'], 
                                   bins=[0, 50000, 100000, 1e10], 
                                   labels=["Low Income", "Medium Income", "High Income"])
    
    df['installment_category'] = pd.cut(df['installment_to_income_ratio'], 
                                        bins=[0, 0.01, 0.02, 1.0], 
                                        labels=["Low Burden", "Medium Burden", "High Burden"])
    
    df['risk_heatmap'] = df['income_category'].astype(str) + " | " + df['installment_category'].astype(str)
    
    # High Risk Flag
    df['high_risk_flag'] = ((df['income_category'].isin(["Low Income", "Medium Income"])) & 
                           (df['installment_category'] == "High Burden")).astype(int)
    
    return df

# ─────────────────────────────────────────────
#  2. DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────

print("Loading Balanced Data...")
df = pd.read_csv("loan_data_balanced.csv")
target = 'target'
df[target] = df['loan_status'].map({'Fully Paid': 1, 'Charged Off': 0})

# Apply Feature Engineering
print("Applying Feature Engineering...")
df = add_all_features(df)

# Define Features
num_features = ["loan_amnt", "int_rate", "installment", "annual_inc", "dti", "fico_range_high", 
                "credit_score", "installment_to_income_ratio", "high_risk_flag"]
cat_features = ["credit_score_category", "income_category", "installment_category", "risk_heatmap"]

features = num_features + cat_features

# Clean NaNs
df = df.dropna(subset=features + [target])

# Label Encode Categorical Features
cat_idxs = []
cat_dims = []
for i, col in enumerate(features):
    if col in cat_features:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        cat_idxs.append(i)
        cat_dims.append(len(le.classes_))

X = df[features].values
y = df[target].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ─────────────────────────────────────────────
#  3. TRAIN TABNET
# ─────────────────────────────────────────────

device = "cuda" if torch.cuda.is_available() else "cpu"
clf = TabNetClassifier(
    cat_idxs=cat_idxs,
    cat_dims=cat_dims,
    cat_emb_dim=2, # Small embeddings for categories
    device_name=device
)

print("\nStarting Training with Enhanced Features...")
clf.fit(
    X_train=X_train, y_train=y_train,
    eval_set=[(X_test, y_test)],
    max_epochs=20, # More epochs for complex features
    batch_size=1024,
    virtual_batch_size=128
)

clf.save_model('best_tabnet_loan_model')
print("Model saved as best_tabnet_loan_model.zip")
