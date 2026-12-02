
import pandas as pd
import json
from sklearn.model_selection import train_test_split

# Load original dataset
df = pd.read_csv("data/creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

# Reproduce the same train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Select one actual fraud transaction from test data
fraud_sample = X_test[y_test == 1].iloc[0]

# Create API request
request_data = {
    "features": fraud_sample.tolist()
}

print("API request JSON:")
print(json.dumps(request_data, indent=2))

print("\nActual transaction class:", 1)
