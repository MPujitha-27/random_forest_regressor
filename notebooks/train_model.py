import pickle
import pandas as pd

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

# Load dataset
data = load_diabetes()

df = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

df["target"] = data.target

# Features and target
x = df.drop("target", axis=1)
y = df["target"]

# Split
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

# Scale
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)

# Random Forest with hyperparameters
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features="sqrt",
    random_state=42
)

# Train
model.fit(x_train, y_train)

# Save model
with open("../models/rf_regressor.pkl", "wb") as f:
    pickle.dump(model, f)

# Save scaler
with open("../models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Model saved successfully")