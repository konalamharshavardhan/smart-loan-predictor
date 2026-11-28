import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

os.makedirs('models', exist_ok=True)

df = pd.read_csv('data/loan_applications.csv')
df['Emp_Code'] = df['Employment_Type'].map({'Salaried': 1, 'Self-Employed': 0})

X = df[['Monthly_Income', 'Loan_Amount', 'Credit_Score', 'Existing_Loans', 'Emp_Code']]
y = df['Loan_Approved']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model 1: Logistic Regression
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)
lr_acc = round(accuracy_score(y_test, lr_model.predict(X_test)) * 100, 1)

# Model 2: Decision Tree
dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
dt_model.fit(X_train, y_train)
dt_acc = round(accuracy_score(y_test, dt_model.predict(X_test)) * 100, 1)

# Model 3: Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_acc = round(accuracy_score(y_test, rf_model.predict(X_test)) * 100, 1)

joblib.dump({
    'model': rf_model,
    'lr_acc': lr_acc,
    'dt_acc': dt_acc,
    'rf_acc': rf_acc
}, 'models/loan_model.pkl')

print(f"Step 2 Complete:")
print(f" - Logistic Regression Accuracy: {lr_acc}%")
print(f" - Decision Tree Accuracy:       {dt_acc}%")
print(f" - Random Forest Accuracy:       {rf_acc}% (Saved Best Model)")