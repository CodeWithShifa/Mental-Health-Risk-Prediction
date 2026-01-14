import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# --- 1. Data Loading ---
base_path = os.path.dirname(__file__)
file_path = os.path.join(base_path, "mental_ds", "survey.csv")
data = pd.read_csv(file_path)

# --- 2. Data Cleaning ---
data['Gender'] = data['Gender'].str.lower().str.strip()
male_terms = ['male', 'm', 'male-ish', 'maile', 'mal', 'male (cis)', 'make', 'male ', 'man', 'msle', 'mail', 'malr', 'cis man', 'cis male']
female_terms = ['female', 'f', 'woman', 'femake', 'female ', 'cis-female/femme', 'female (cis)', 'femail', 'cis female']

data['Gender'] = data['Gender'].apply(lambda x: 'Male' if x in male_terms else ('Female' if x in female_terms else 'Other'))

# Faltu columns drop karna aur missing values bharna
data = data.drop(columns=['comments', 'Timestamp', 'state'], errors='ignore')
data['self_employed'] = data['self_employed'].fillna('Unknown')
data['work_interfere'] = data['work_interfere'].fillna('Unknown')

# --- 3. Encoding (Text to Numbers) ---
le = LabelEncoder()
for column in data.columns:
    if data[column].dtype == 'object':
        data[column] = le.fit_transform(data[column])

# --- 4. Split Features & Target ---
X = data.drop('treatment', axis=1)
y = data['treatment']

# Data divide karna
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 5. Scaling (Yahan add ki hai) ---
# Is se Logistic Regression ki performance behtar hogi aur error khatam hoga
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --- 6. Model Training ---
# Logistic Regression
lr_model = LogisticRegression()
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)

# Random Forest
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

# --- 7. Final Results ---
print("\n" + "="*30)
print("   MENTAL HEALTH PROJECT RESULTS   ")
print("="*30)
print(f"Logistic Regression Accuracy: {accuracy_score(y_test, lr_pred)*100:.2f}%")
print(f"Random Forest Accuracy: {accuracy_score(y_test, rf_pred)*100:.2f}%")
print("="*30)
import matplotlib.pyplot as plt

# 1. Models ka data set karna
models = ['Logistic Regression', 'Random Forest']
accuracies = [71.83, 83.33] # Jo aapke terminal mein aaye hain

# 2. Bar Chart banana
plt.figure(figsize=(10, 6))
bars = plt.bar(models, accuracies, color=['#3498db', '#2ecc71'])

# 3. Labeling
plt.ylabel('Accuracy (%)')
plt.title('Comparison of Model Performance')
plt.ylim(0, 100)

# Bars ke upar percentage likhna
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 1, f'{yval}%', ha='center', va='bottom')

plt.show()