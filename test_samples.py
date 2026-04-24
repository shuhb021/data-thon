import numpy as np
from pytorch_tabnet.tab_model import TabNetClassifier

# Load model
clf = TabNetClassifier()
clf.load_model('best_tabnet_loan_model.zip')

# Sample test cases [loan_amnt, int_rate, installment, annual_inc, dti, fico]
samples = [
    [10000, 7.5, 311, 80000, 10, 750], # Likely Approved
    [40000, 18.0, 1200, 30000, 45, 620], # Likely Rejected
    [15000, 11.5, 450, 65000, 20, 700]  # Borderline
]

print("\n--- Model Test Samples ---")
for i, sample in enumerate(samples):
    input_data = np.array([sample])
    prediction = clf.predict(input_data)
    prob = clf.predict_proba(input_data)
    
    status = "APPROVED" if prediction[0] == 1 else "REJECTED"
    confidence = prob[0][1] if prediction[0] == 1 else prob[0][0]
    
    print(f"Sample {i+1}: {sample}")
    print(f"Prediction: {status} ({confidence*100:.2f}% confidence)")
    print("-" * 30)
