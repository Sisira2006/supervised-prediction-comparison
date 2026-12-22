
import numpy as np
from sklearn.linear_model import LinearRegression

# Training data
X = np.array([[1], [2], [3], [4]], dtype=float)
y = np.array([7, 9, 11, 13], dtype=float)

# Train the model
model = LinearRegression().fit(X, y)

# New input data
new_rows = np.array([[5], [6]], dtype=float)

# Make predictions
print("PREDICTION CONTRACT")
print("=" * 40)

print("Input shape:", new_rows.shape)
print("Predictions:", model.predict(new_rows))
print("Coefficient:", model.coef_)
print("Intercept:", model.intercept_)
