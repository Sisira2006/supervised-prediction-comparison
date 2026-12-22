
# Supervised Prediction Comparison

## 1. Project Overview

This project demonstrates supervised machine learning using regression and classification algorithms.

It compares different models, evaluates their performance and explores how predictions are made using labelled datasets.

## 2. Objectives

- Understand supervised learning.
- Compare regression and classification.
- Train and evaluate machine learning models.
- Understand training, validation and testing.
- Calculate prediction errors and accuracy scores.
- Perform boundary testing.

## 3. Technologies Used

- Python 3.13
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab
- Visual Studio Code
- Git and GitHub

## 4. Datasets Used

### Classification

Dataset: Built-in Iris dataset from Scikit-learn.

Features: Four flower measurements.

Target: Iris flower category.

### Regression

Dataset: Built-in Diabetes dataset from Scikit-learn.

Features: Numerical patient-related measurements.

Target: A quantitative disease-progression measure.

Note: The dataset is used only as a machine learning teaching example, not for medical decisions.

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

## 6. Project Files

- lesson.py - Sheet 3 walkthrough.
- supervised_comparison.py - Model comparison.
- prediction_contract.py - Prediction input and output demonstration.
- guided_practice.py - Guided exercises 3.1 to 3.8.
- boundary_tests.py - Boundary and input validation tests.
- requirements.txt - Required Python packages.
- outputs/ - Saved program outputs.
- screenshots/ - Execution screenshots.
- classification.py - Wine dataset classification and model evaluation.
- classification_output.txt - Saved Wine classification results in outputs/.

## 7. Execution Instructions

### Step 1: Install Python

Install a compatible Python version.
python classification.py

### Step 2: Install dependencies

Run:

```bash
pip install -r requirements.txt
```

### Step 3: Execute Python files

Run the following commands:

```bash
python lesson.py
python supervised_comparison.py
python prediction_contract.py
python guided_practice.py
python boundary_tests.py
```

Google Colab can also be used to execute the programs.

## 8. Model Comparison Results

### Regression

| Model | Validation MAE |
|---|---:|
| Dummy Regressor | 66.58 |
| Linear Regression | 45.59 |
| Polynomial Regression | 50.07 |

Linear Regression achieved the lowest validation MAE.

### Classification

| Model | Validation Macro F1 |
|---|---:|
| Dummy Classifier | 0.169 |
| Logistic Regression | 0.963 |
| KNN | 0.945 |
| SVM | 0.954 |

Logistic Regression achieved the highest validation macro F1.

### Wine Classification – Independent Task

**Dataset:** Built-in Wine dataset from Scikit-learn.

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
| Correct predictions | 35 out of 36 |
| Macro F1-score | 0.97 |

**Observation:** Logistic Regression achieved the highest validation accuracy and was selected for final testing. It achieved 97.22% accuracy on the held-out test dataset.

## 9. Prediction Contract

A simple linear regression model was trained using numerical data.

Learned relationship:

y = 2x + 5

Predictions:

- Input 5 gives output 15.
- Input 6 gives output 17.

## 10. Boundary Testing

Eight boundary tests were successfully executed.

Test cases include:

1. Empty input.
2. Single numerical value.
3. Zero value.
4. Negative values.
5. Duplicate values.
6. Invalid text input.
7. Infinity input.
8. NaN input.

Result: All 8 tests passed.

## 11. Observations

- Regression predicts numerical values.
- Classification predicts categories.
- Linear Regression performed better than Polynomial Regression on the selected validation split.
- Logistic Regression achieved the highest macro F1 in the classification comparison.
- Feature scaling is important for distance-based and margin-based algorithms.
- Validation results may vary with different data splits.

## 12. Limitations

- Results depend on the selected datasets and split configuration.
- Validation scores do not guarantee performance on new real-world data.
- The project uses educational datasets.
- Boundary tests validate the numerical input helper and do not test every machine learning model.

## 13. Data Provenance

The Iris and Diabetes datasets are obtained through Scikit-learn's built-in dataset loaders.

No external dataset download is required.

## 14. Conclusion

This project provided practical experience with supervised machine learning.

Different regression and classification algorithms were implemented and compared using suitable evaluation metrics.

The project also demonstrated prediction inputs, model outputs, validation methods and boundary testing.

## 15. Author

Name: Anche Sisira

Project: Supervised Prediction Comparison

Language: Python
