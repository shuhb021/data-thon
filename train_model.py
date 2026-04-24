import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, mixed_precision
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

# ─────────────────────────────────────────────
#  GPU OPTIMIZATION (Blackwell RTX 5050)
# ─────────────────────────────────────────────

# Enable Mixed Precision for Blackwell Arch
policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_global_policy(policy)

# Verify GPU
print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))
print(f"Using Mixed Precision: {policy.name}")

# ─────────────────────────────────────────────
#  DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────

# Load the cleaned 25k dataset
df = pd.read_csv("loan_data_25k.csv")

# 1. Map Target Variable (loan_status)
# Fully Paid -> 1, Charged Off -> 0
df = df[df['loan_status'].isin(['Fully Paid', 'Charged Off'])]
df['target'] = df['loan_status'].map({'Fully Paid': 1, 'Charged Off': 0})

# 2. Select High-Impact Features
features = ["loan_amnt", "int_rate", "installment", "annual_inc", "dti", "fico_range_high"]
X = df[features]
y = df['target']

# 3. Handle Missing Values (Safety check)
X = X.fillna(X.median())

# 4. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Standard Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 6. Save the Processed Training Data
print("Saving processed training data...")
pd.DataFrame(X_train, columns=features).to_csv("X_train_processed.csv", index=False)
pd.DataFrame(X_test, columns=features).to_csv("X_test_processed.csv", index=False)
y_train.to_csv("y_train.csv", index=False)
y_test.to_csv("y_test.csv", index=False)
print("Data saved: X_train_processed.csv, y_train.csv, etc.")

# ─────────────────────────────────────────────
#  MODEL BUILDING (Optimized ANN)
# ─────────────────────────────────────────────

model = keras.Sequential([
    layers.Dense(1024, activation='relu', input_shape=(X_train.shape[1],)),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    
    layers.Dense(512, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.2),
    
    # Final layer uses float32 for stability
    layers.Dense(1, activation='sigmoid', dtype='float32') 
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

# ─────────────────────────────────────────────
#  TRAINING (10 Epochs)
# ─────────────────────────────────────────────

print("\nStarting Training for 10 Epochs...")
history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=128, # Larger batch size for GPU efficiency
    validation_split=0.1,
    verbose=1
)

# ─────────────────────────────────────────────
#  EVALUATION
# ─────────────────────────────────────────────

print("\n--- Final Evaluation ---")
y_pred = (model.predict(X_test) > 0.5).astype("int32")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save the trained model
model.save('blackwell_loan_model.h5')
log_msg = "Model trained and saved as blackwell_loan_model.h5"
print(log_msg)
