import pandas as pd
import matplotlib.pyplot as plt # type: ignore
import seaborn as sns # type: ignore
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score
)
import joblib


# Load dataset
df = pd.read_csv("data/creditcard.csv")

# Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

print("Features shape:", X.shape)
print("Target shape:", y.shape)

print("\nFeature columns:")
print(X.columns)

print("\nTarget distribution:")
print(y.value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Feature scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Build Logistic Regression model
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

# Train model
model.fit(X_train_scaled, y_train)

# Save trained model
joblib.dump(model, "fraud_model.pkl")

# Save fitted scaler
joblib.dump(scaler, "fraud_scaler.pkl")

# Predictions
y_pred = model.predict(X_test_scaled)

# Evaluate model
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

# Predict fraud probabilities
y_probability = model.predict_proba(X_test_scaled)[:, 1]

# Calculate Precision-Recall curve
precision, recall, thresholds = precision_recall_curve(
    y_test,
    y_probability
)

# Calculate Average Precision
ap_score = average_precision_score(
    y_test,
    y_probability
)

print("Average Precision:", round(ap_score, 4))

# Plot Precision-Recall curve
plt.figure(figsize=(8, 6))

plt.plot(recall, precision)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")

plt.grid()
plt.show()