import pandas as pd
import numpy as np
import os

os.makedirs('data', exist_ok=True)
np.random.seed(42)

n = 1000
income = np.random.randint(20000, 150000, n)         # Monthly Income in ₹
loan_amount = np.random.randint(50000, 1000000, n)   # Requested Loan in ₹
credit_score = np.random.randint(500, 850, n)        # CIBIL Score (500 to 850)
existing_loans = np.random.randint(0, 4, n)          # Active loans count
emp_type = np.random.choice(['Salaried', 'Self-Employed'], n)

approved = np.where(
    (credit_score >= 680) & (income * 12 >= loan_amount * 0.4) & (existing_loans <= 2),
    1, 0
)

df = pd.DataFrame({
    'Monthly_Income': income,
    'Loan_Amount': loan_amount,
    'Credit_Score': credit_score,
    'Existing_Loans': existing_loans,
    'Employment_Type': emp_type,
    'Loan_Approved': approved
})

df.drop_duplicates(inplace=True)
df.to_csv('data/loan_applications.csv', index=False)

print(f"Step 1 Complete: Saved {len(df)} clean records to data/loan_applications.csv")