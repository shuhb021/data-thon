import numpy as np
from pytorch_tabnet.tab_model import TabNetClassifier
import torch

# ─────────────────────────────────────────────
#  LOAD MODEL
# ─────────────────────────────────────────────
print("Loading model...")
clf = TabNetClassifier()
clf.load_model('best_tabnet_loan_model.zip')

def predict_loan():
    print("\n" + "="*30)
    print(" LOAN APPROVAL PREDICTOR ")
    print("="*30)
    
    try:
        # Ask user for inputs
        loan_amnt = float(input("Loan Amount (e.g. 15000): "))
        int_rate = float(input("Interest Rate % (e.g. 11.5): "))
        installment = float(input("Monthly Installment (e.g. 450): "))
        annual_inc = float(input("Annual Income (e.g. 65000): "))
        dti = float(input("Debt-to-Income Ratio (e.g. 20): "))
        fico = float(input("FICO Score (e.g. 700): "))

        # Prepare data for model
        input_data = np.array([[loan_amnt, int_rate, installment, annual_inc, dti, fico]])
        
        # Prediction
        prediction = clf.predict(input_data)
        probabilities = clf.predict_proba(input_data)
        
        # Output results
        status = "APPROVED ✅" if prediction[0] == 1 else "REJECTED ❌"
        confidence = probabilities[0][1] if prediction[0] == 1 else probabilities[0][0]
        
        print("\n--- RESULT ---")
        print(f"Status: {status}")
        print(f"Confidence: {confidence*100:.2f}%")
        print("="*30)

    except ValueError:
        print("\nInvalid input! Please enter numbers only.")

if __name__ == "__main__":
    while True:
        predict_loan()
        cont = input("\nTest another? (y/n): ").lower()
        if cont != 'y':
            break
