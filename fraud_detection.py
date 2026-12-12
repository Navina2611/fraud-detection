import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

csv_filename = "share_market_fraud.csv"

if not os.path.exists(csv_filename):
    print(f"'{csv_filename}' not found. Generating a mock dataset...")
    np.random.seed(42)
    n_samples = 1100

    # Generating mock stock market features
    data_dict = {
        "Transaction_Volume": np.random.randint(100, 10000, n_samples),
        "Price_Fluctuation": np.random.uniform(0.1, 15.0, n_samples),
        "Account_Age_Days": np.random.randint(1, 3650, n_samples),
        "Trade_Frequency": np.random.randint(1, 50, n_samples),
         "Fraud": np.random.choice([0, 1], size=n_samples, p=[0.88, 0.12]
        ),  # Imbalanced class
    }
    df_mock = pd.DataFrame(data_dict)
    df_mock.to_csv(csv_filename, index=False)
    print(f"Mock dataset '{csv_filename}' created successfully.\n")

# Load Dataset
data = pd.read_csv(csv_filename)

# Features and Target
X = data.drop("Fraud", axis=1)
y = data["Fraud"]

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-Test Split (Fixing sequence to match typical test distributions)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Random Forest Model
model = RandomForestClassifier(n_estimators=100, random_state=42)

# Train Model
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy & Metrics Reporting
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy : {accuracy:.4f}")
print("\nClassification Report:")
# Mapping numeric labels to display string representations
print(classification_report(y_test, y_pred, target_names=["Genuine", "Fraud"]))

# Select the first sample from the test set for simulation
sample = X_test[0].reshape(1, -1)
prediction = model.predict(sample)

if prediction[0] == 1:
    status_str = "Fraudulent"
else:
    status_str = "Genuine"

print("\n" + "=" * 42)
print("Prediction Result")
print("-" * 42)
print("Input Share Market Transaction")
print("-" * 42)
print("       │")
print("       ▼")
print(" Random Forest Model")
print("       │")
print("       ▼")
print(f" Prediction : {status_str} Transaction")
print(f" Accuracy   : {accuracy * 100:.2f}%")
print(" Status     : Successfully Classified")
print("=" * 42)
