import pandas as pd
import joblib

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load data
data = load_diabetes()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
pred = model.predict(X_test)

# Metrics
mae = mean_absolute_error(y_test, pred)
r2 = r2_score(y_test, pred)

# Cross-validation (خیلی مهم برای thesis style)
cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2")

print("MAE:", mae)
print("R2:", r2)
print("CV Mean R2:", cv_scores.mean())

# Save model
joblib.dump(model, "model.pkl")
print("Model saved.")