# HANDS-ON CODE WALKTHROUGH
# Supervised Prediction Comparison

from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, mean_absolute_error

# --------------------------------
# IRIS CLASSIFICATION
# --------------------------------

print("IRIS CLASSIFICATION")
print("=" * 40)

X, y = load_iris(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

models = [
    LogisticRegression(max_iter=1000),
    KNeighborsClassifier(5),
    SVC()
]

for estimator in models:

    model = make_pipeline(
        StandardScaler(),
        estimator
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(type(estimator).__name__, accuracy)


# --------------------------------
# DIABETES REGRESSION
# --------------------------------

print("\nDIABETES REGRESSION")
print("=" * 40)

X, y = load_diabetes(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=42
)

regression_models = [
    LinearRegression(),
    make_pipeline(
        PolynomialFeatures(2),
        LinearRegression()
    )
]

for model in regression_models:

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    print("MAE:", mae)

print("\nWALKTHROUGH COMPLETED")
