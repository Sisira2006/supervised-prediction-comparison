# Supervised Prediction Comparison
# Classification using Wine Dataset

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
wine = load_wine()
X = wine.data
y = wine.target

print("WINE CLASSIFICATION")
print("=" * 40)
print("Dataset shape:", X.shape)
print("Number of classes:", len(np.unique(y)))

# Split data into development and held-out test sets
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Split development data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, random_state=42, stratify=y_dev
)

# Create three classification models
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000)
    ),
    "KNN": make_pipeline(
        StandardScaler(), KNeighborsClassifier(n_neighbors=5)
    ),
    "SVM": make_pipeline(
        StandardScaler(), SVC()
    )
}

# Compare models using validation accuracy
results = {}

print("\nVALIDATION RESULTS")

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)
    results[name] = accuracy

    print(name, ":", round(accuracy, 4))

# Select the best model
best_name = max(results, key=results.get)
best_model = models[best_name]

print("\nSelected model:", best_name)

# Train selected model on complete development data
best_model.fit(X_dev, y_dev)

# Evaluate on held-out test data
test_predictions = best_model.predict(X_test)

print("\nHELD-OUT TEST RESULTS")
print("Test accuracy:", round(
    accuracy_score(y_test, test_predictions), 4
))

print("\nClassification Report:")
print(classification_report(
    y_test, test_predictions, target_names=wine.target_names
))

# Predict one held-out example
print("Actual category:", wine.target_names[y_test[0]])
print("Predicted category:",
      wine.target_names[best_model.predict(X_test[:1])[0]])
