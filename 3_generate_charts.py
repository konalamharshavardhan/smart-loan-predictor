import pandas as pd
import joblib
import matplotlib.pyplot as plt

df = pd.read_csv('data/loan_applications.csv')
saved = joblib.load('models/loan_model.pkl')
model = saved['model']

# Chart 1: Feature Importance
features = ['Monthly Income', 'Loan Amount', 'Credit Score', 'Existing Loans', 'Employment Type']
importance = model.feature_importances_

plt.figure(figsize=(7, 4))
plt.barh(features, importance, color='#1b5e20')
plt.xlabel('Importance Score')
plt.title('Key Factors Influencing Loan Approval')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)
plt.close()

# Chart 2: Algorithm Accuracy Comparison
algos = ['Logistic Regression', 'Decision Tree', 'Random Forest']
scores = [saved['lr_acc'], saved['dt_acc'], saved['rf_acc']]

plt.figure(figsize=(6, 4))
plt.bar(algos, scores, color=['#78909c', '#0288d1', '#2e7d32'])
plt.ylim(0, 105)
plt.ylabel('Accuracy (%)')
plt.title('Model Accuracy Comparison')
for i, v in enumerate(scores):
    plt.text(i, v + 1.5, f"{v}%", ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150)
plt.close()

# Chart 3: Approval vs Rejection Distribution (EDA Chart)
counts = df['Loan_Approved'].value_counts()
plt.figure(figsize=(5, 4))
plt.bar(['Rejected (0)', 'Approved (1)'], [counts.get(0, 0), counts.get(1, 0)], color=['#c62828', '#2e7d32'])
plt.ylabel('Number of Applicants')
plt.title('Dataset Distribution: Approved vs. Rejected')
plt.tight_layout()
plt.savefig('approval_distribution.png', dpi=150)
plt.close()

print("Step 3 Complete: Saved 3 PNG charts for your PPT & Report!")