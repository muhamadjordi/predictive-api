import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# Sample training data
data = pd.DataFrame({
    "temperature": [70, 75, 80, 90, 95, 60, 85],
    "pressure": [20, 22, 24, 35, 40, 18, 30],
    "failure": [0, 0, 0, 1, 1, 0, 1]
})

X = data[["temperature", "pressure"]]
y = data["failure"]

# Train model
model = RandomForestClassifier()

model.fit(X, y)

# Save model
joblib.dump(model, "model.pkl")

print("Model trained and saved!")