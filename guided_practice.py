
# GUIDED PRACTICE 3.1 - CHOOSE THE RIGHT PREDICTION TARGET

print("GUIDED PRACTICE 3.1")
print("Bill total: Regression")
print("Shipment late or on-time: Classification")
print("Without late labels, supervised classification cannot be trained.")

# GUIDED PRACTICE 3.2 - DESIGN A DEVELOPMENT SPLIT

print("\nGUIDED PRACTICE 3.2")
total_customers = 30
rows_per_customer = 4
development_customers = 24
test_customers = 6

print("Total rows:", total_customers * rows_per_customer)
print("Development rows:", development_customers * rows_per_customer)
print("Test rows:", test_customers * rows_per_customer)

# GUIDED PRACTICE 3.3 - INTERPRET RESIDUALS

print("\nGUIDED PRACTICE 3.3")
actual = [100, 150, 200]
predicted = [110, 140, 205]

residuals = [a - p for a, p in zip(actual, predicted)]
mae = sum(abs(r) for r in residuals) / len(residuals)

print("Residuals:", residuals)
print("MAE:", round(mae, 2))

# GUIDED PRACTICE 3.4 - POLYNOMIAL BEHAVIOR

print("\nGUIDED PRACTICE 3.4")
def polynomial(x):
    return 1 + 2 * x + 0.5 * x ** 2

for x in [0, 2, 4, 20]:
    print("x =", x, "Prediction =", polynomial(x))

# GUIDED PRACTICE 3.5 - CLASSIFICATION THRESHOLD

print("\nGUIDED PRACTICE 3.5")
probabilities = [0.15, 0.45, 0.65, 0.95]
actual_labels = [0, 1, 0, 1]

for threshold in [0.5, 0.8, 0.4]:
    predictions = [1 if p >= threshold else 0 for p in probabilities]
    correct = sum(a == p for a, p in zip(actual_labels, predictions))
    print("Threshold:", threshold)
    print("Predictions:", predictions)
    print("Correct:", correct)

# GUIDED PRACTICE 3.6 - NEAREST NEIGHBOR VOTES

print("\nGUIDED PRACTICE 3.6")
points = [(0, "A"), (3, "B"), (5, "A"), (8, "B")]

for query in [4, 4.2]:
    distances = sorted(
        [(abs(x - query), x, label) for x, label in points]
    )
    print("Query:", query)
    print("Three nearest:", distances[:3])

# GUIDED PRACTICE 3.7 - SVM SCALING

print("\nGUIDED PRACTICE 3.7")
income = [20000, 100000]
age = [18, 65]

print("Income range:", min(income), "to", max(income))
print("Age range:", min(age), "to", max(age))
print("Scaling helps prevent large-range features from dominating distance calculations.")

# GUIDED PRACTICE 3.8 - VALIDATION EVIDENCE

print("\nGUIDED PRACTICE 3.8")
models = {
    "Model A": (0.70, 0.02),
    "Model B": (0.79, 0.03),
    "Model C": (0.80, 0.12)
}

for name, (mean_score, spread) in models.items():
    print(name, "Mean:", mean_score, "Spread:", spread)

print("\nModel B is more stable than Model C,")
print("although Model C has a slightly higher mean score.")
