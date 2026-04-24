from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
from pytorch_tabnet.tab_model import TabNetClassifier
from fastapi.responses import FileResponse
import uvicorn

app = FastAPI(title="Blackwell AI | Enterprise Dashboard")

# Load model
clf = TabNetClassifier()
clf.load_model('best_tabnet_loan_model.zip')

# Load dataset for real stats (50,000 rows)
# We load specific columns to keep it fast
df_stats = pd.read_csv("loan_data_balanced.csv")

class LoanRequest(BaseModel):
    loan_amnt: float
    int_rate: float
    installment: float
    annual_inc: float
    dti: float
    fico_range_high: float

# ─────────────────────────────────────────────
#  BANKING & AMORTIZATION LOGIC
# ─────────────────────────────────────────────
def calculate_banking_details(principal, annual_rate, term_months=36):
    r = (annual_rate / 100) / 12
    emi = (principal * r * (1 + r)**term_months) / ((1 + r)**term_months - 1)
    schedule = []
    balance = principal
    total_interest = 0
    for i in range(1, term_months + 1):
        interest_payment = balance * r
        principal_payment = emi - interest_payment
        balance = max(0, balance - principal_payment)
        total_interest += interest_payment
        schedule.append({"month": i, "principal": round(principal_payment, 2), "interest": round(interest_payment, 2)})
    return round(emi, 2), round(principal + total_interest, 2), round(total_interest, 2), schedule

# ─────────────────────────────────────────────
#  ENDPOINTS
# ─────────────────────────────────────────────

@app.get("/")
def home():
    return FileResponse("index.html")

@app.post("/predict")
def predict_loan(data: LoanRequest):
    # (Prediction Logic...)
    credit_score = data.fico_range_high
    annual_inc = data.annual_inc if data.annual_inc > 0 else 1
    inst_ratio = data.installment / annual_inc
    cs_cat = 0 if credit_score >= 750 else 2 if credit_score >= 700 else 1 if credit_score >= 650 else 3
    inc_cat = 0 if annual_inc >= 100000 else 2 if annual_inc >= 50000 else 1
    bur_cat = 0 if inst_ratio > 0.02 else 2 if inst_ratio > 0.01 else 1
    
    # Check guardrails
    if data.fico_range_high < 600:
        emi, total_repay, total_int, schedule = calculate_banking_details(data.loan_amnt, data.int_rate)
        return {"status": "Rejected", "probability": 5.0, "reasons": ["Critically Low FICO"], "suggestions": ["Improve credit score"], "emi": emi, "total_repayment": total_repay, "total_interest": total_int, "schedule": schedule}

    X_input = np.array([[data.loan_amnt, data.int_rate, data.installment, data.annual_inc, data.dti, data.fico_range_high,
                        credit_score, inst_ratio, 0, cs_cat, inc_cat, bur_cat, 0]]).astype(np.float32)
    
    prob = float(clf.predict_proba(X_input)[0][1])
    pred = 1 if prob > 0.5 else 0
    
    emi, total_repay, total_int, schedule = calculate_banking_details(data.loan_amnt, data.int_rate)
    
    return {
        "status": "Approved" if pred == 1 else "Rejected",
        "probability": round(prob * 100, 2),
        "reasons": ["High Risk" if pred == 0 else "Strong Pattern Match"],
        "suggestions": ["Improve FICO" if pred == 0 else "Profile ready"],
        "emi": emi,
        "total_repayment": total_repay,
        "total_interest": total_int,
        "schedule": schedule
    }

@app.get("/stats")
def get_stats():
    # 1. Approval Rate by Home Ownership
    home_stats = df_stats.groupby('home_ownership')['loan_status'].apply(lambda x: (x == 'Fully Paid').mean() * 100).to_dict()
    
    # 2. State-wise Performance (Top 5)
    state_stats = df_stats.groupby('addr_state')['loan_status'].apply(lambda x: (x == 'Fully Paid').mean() * 100).sort_values(ascending=False).head(5).to_dict()
    
    # 3. Dynamic Insight
    avg_approval = (df_stats['loan_status'] == 'Fully Paid').mean() * 100
    top_state = list(state_stats.keys())[0]
    
    return {
        "home_labels": list(home_stats.keys()),
        "home_values": [round(v, 1) for v in home_stats.values()],
        "state_labels": list(state_stats.keys()),
        "state_values": [round(v, 1) for v in state_stats.values()],
        "insight": f"Overall Approval Rate is {round(avg_approval, 1)}%. Highest success seen in {top_state} state."
    }

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8002)
