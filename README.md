# Supervised Prediction Comparison

## 1. Project Overview

This project demonstrates supervised machine learning using regression and classification algorithms.

It compares different machine learning models, evaluates their performance using suitable metrics, and explores how predictions are generated from labelled datasets.

The project includes a hands-on walkthrough, independent classification and regression tasks, guided exercises, prediction demonstrations, and boundary testing.

## 2. Objectives

- Understand the fundamentals of supervised machine learning.
- Differentiate between regression and classification.
- Train and evaluate machine learning models.
- Understand training, validation, and testing datasets.
- Compare algorithms using appropriate evaluation metrics.
- Understand prediction inputs and outputs.
- Perform boundary and input validation testing.
- Interpret model results and identify limitations.

## 3. Technologies Used

- Python 3.12 and 3.13
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab
- Visual Studio Code
- Git and GitHub

## 4. Datasets Used

### 4.1 Wine Dataset – Classification

**Dataset:** Built-in Wine dataset from Scikit-learn.

- Total samples: 178
- Features: 13 numerical chemical measurements
- Target: Three wine categories
- Number of classes: 3

The dataset is used in `classification.py` for the independent classification task.

### 4.2 Iris Dataset – Classification Walkthrough

**Dataset:** Built-in Iris dataset from Scikit-learn.

- Features: Four flower measurements
- Target: Three iris flower categories

This dataset is used in the Sheet 3 walkthrough and model comparison exercise.

### 4.3 Diabetes Dataset – Regression

**Dataset:** Built-in Diabetes dataset from Scikit-learn.

- Features: Numerical patient-related measurements
- Target: A quantitative disease-progression measure

This dataset is used to demonstrate regression algorithms.

**Note:** The Diabetes dataset is used only as a machine learning teaching example and is not intended for medical decisions.

## 5. Algorithms Used

### Classification

- Logistic Regression
- K-Nearest Neighbours (KNN)
- Support Vector Machine (SVM)
- Dummy Classifier

### Regression

- Linear Regression
- Polynomial Regression
- Dummy Regressor

StandardScaler is used inside pipelines for the scaled classification models.

## 6. Project Files and Folder Structure

```text
supervised-prediction-comparison/
│
├── outputs/
│   ├── boundary_tests_output.txt
│   ├── classification_output.txt
│   ├── guided_practice_output.txt
│   ├── lesson_output.txt
│   ├── prediction_contract_output.txt
│   ├── regression_output.txt
│   ├── supervised_comparison_output.txt
│   └── walkthrough_output.txt
│
├── screenshots/
│   ├── boundary_tests_output.png
│   ├── classification_output.png
│   ├── guided_practice_part1.png
│   ├── guided_practice_part2.png
│   ├── lesson_output.png
│   ├── prediction_contract_output.png
│   └── supervised_comparison_output.png
│
├── .gitignore
├── README.md
├── boundary_tests.py
├── classification.py
├── guided_practice.py
├── lesson.py
├── prediction_contract.py
├── regression.py
├── supervised_comparison.py
├── walkthrough.py
└── requirements.txt
```

### File Descriptions

| File | Description |
|---|---|
| `lesson.py` | Sheet 3 hands-on code walkthrough |
| `walkthrough.py` | Runnable walkthrough reproduction |
| `classification.py` | Wine dataset classification and model evaluation |
| `regression.py` | Regression model comparison |
| `supervised_comparison.py` | Regression and classification model comparison using cross-validation |
| `prediction_contract.py` | Prediction input and output demonstration |
| `guided_practice.py` | Guided exercises 3.1 to 3.8 |
| `boundary_tests.py` | Boundary and input validation tests |
| `requirements.txt` | Required Python packages |
| `outputs/` | Saved program outputs |
| `screenshots/` | Execution screenshots |

## 7. Installation and Execution Instructions

### Step 1: Install Python

Install a compatible Python 3 environment.

### Step 2: Create and activate a virtual environment

On Windows:

```powershell
python -m venv myenv
myenv\Scripts\activate
```

### Step 3: Install dependencies

```powershell
pip install -r requirements.txt
```

### Step 4: Run the Python programs

Execute the following commands from the project directory:

```powershell
python lesson.py
python walkthrough.py
python classification.py
python regression.py
python supervised_comparison.py
python prediction_contract.py
python guided_practice.py
python boundary_tests.py
```

Google Colab can also be used to execute the programs.

## 8. Model Comparison Results

### 8.1 Regression – Diabetes Dataset

The following results were obtained using five-fold cross-validation on the development dataset.

| Model | Validation MAE |
|---|---:|
| Dummy Regressor | 66.58 |
| Linear Regression | 45.59 |
| Polynomial Regression | 50.07 |

**Observation:** Linear Regression achieved the lowest validation Mean Absolute Error (MAE), indicating better performance than the other two models on this comparison.

### 8.2 Classification – Iris Dataset

The following results were obtained using five-fold cross-validation on the development dataset.

| Model | Validation Macro F1 |
|---|---:|
| Dummy Classifier | 0.169 |
| Logistic Regression | 0.963 |
| KNN | 0.945 |
| SVM | 0.954 |

**Observation:** Logistic Regression achieved the highest validation macro F1-score.

### 8.3 Classification – Wine Dataset

The Wine dataset was used for the independent classification task.

**Dataset details:**

- Total samples: 178
- Features: 13
- Classes: 3
- Development data: 80%
- Held-out test data: 20%

**Validation Results**

| Model | Validation Accuracy |
|---|---:|
| Logistic Regression | 1.0000 |
| KNN | 0.9722 |
| SVM | 0.9722 |

**Selected Model:** Logistic Regression

**Held-out Test Results**

| Metric | Result |
|---|---:|
| Test Accuracy | 97.22% |
| Correct Predictions | 35 out of 36 |
| Macro F1-score | 0.97 |

**Observation:** Logistic Regression achieved the highest validation accuracy and was selected for final testing. It achieved 97.22% accuracy on the held-out test dataset.

## 9. Prediction Contract

A simple Linear Regression model was trained using a small numerical dataset.

**Learned relationship:**

`y = 2x + 5`

**Prediction results:**

| Input | Predicted Output |
|---:|---:|
| 5 | 15 |
| 6 | 17 |

This demonstrates how a trained regression model accepts numerical inputs and produces numerical predictions.

## 10. Guided Practice Exercises

The project includes Guided Practice exercises 3.1 to 3.8.

Topics covered:

- Identifying regression and classification problems.
- Understanding development and test data splits.
- Calculating residuals and Mean Absolute Error.
- Understanding polynomial predictions.
- Applying classification probability thresholds.
- Understanding KNN distance calculations and ties.
- Understanding feature scaling.
- Comparing model performance and stability.

## 11. Boundary Testing

Eight boundary tests were successfully executed.

**Test cases:**

1. Empty input.
2. Single numerical value.
3. Zero value.
4. Negative values.
5. Duplicate values.
6. Invalid text input.
7. Infinity input.
8. NaN input.

**Result:** All 8 tests passed.

These tests validate the numerical input helper function and do not represent exhaustive testing of every machine learning model.

## 12. Observations

- Regression predicts numerical values.
- Classification predicts categories or class labels.
- Linear Regression achieved a lower validation MAE than Polynomial Regression in the selected comparison.
- Logistic Regression achieved the highest macro F1-score in the Iris comparison.
- Logistic Regression achieved the highest validation accuracy in the Wine classification task.
- Feature scaling is important for distance-based and margin-based algorithms.
- Validation results may vary depending on the dataset split and configuration.

## 13. Limitations

- Results depend on the selected datasets and split configuration.
- Validation scores do not guarantee performance on unseen real-world data.
- The project uses built-in educational datasets.
- The Diabetes dataset is not intended for medical decision-making.
- Boundary tests validate the numerical input helper rather than every machine learning model.
- The reported comparison results are specific to the selected experimental configuration.

## 14. Data Provenance

The Wine, Iris, and Diabetes datasets are obtained through Scikit-learn's built-in dataset loaders.

No external dataset download is required.

## 15. Conclusion

This project provided practical experience with supervised machine learning using regression and classification algorithms.

Different models were implemented and compared using suitable evaluation metrics. The project also demonstrated dataset splitting, feature scaling, prediction inputs and outputs, validation methods, and boundary testing.

The practical exercises helped develop an understanding of machine learning workflows and model evaluation.

## 16. Author

**Name:** Anche Sisira

**Project Title:** Supervised Prediction Comparison

**Programming Language:** Python

**Repository:** https://github.com/Sisira2006/supervised-prediction-comparison
