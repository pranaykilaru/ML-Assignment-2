# Dry Bean Classification – Machine Learning Assignment 2

## 1. Problem Statement

The objective of this project is to develop machine learning classification models for identifying different varieties of dry beans based on their measured physical characteristics.

The project compares multiple classification algorithms and deploys the trained models through a Streamlit web application.

## 2. Dataset

The project uses the Dry Bean dataset containing physical measurements of dry bean samples.

The dataset contains 16 input features:

- Area
- Perimeter
- MajorAxisLength
- MinorAxisLength
- AspectRatio
- Eccentricity
- ConvexArea
- EquivDiameter
- Extent
- Solidity
- roundness
- Compactness
- ShapeFactor1
- ShapeFactor2
- ShapeFactor3
- ShapeFactor4

The target variable is `Class`.

The classification task contains 7 bean classes:

- BARBUNYA
- BOMBAY
- CALI
- DERMASON
- HOROZ
- SEKER
- SIRA

## 3. Machine Learning Models

The following five classification models were implemented and compared:

1. Logistic Regression
2. Decision Tree
3. K-Nearest Neighbors (KNN)
4. Naive Bayes
5. Random Forest

Feature scaling was performed using StandardScaler where required.

## 4. Model Performance

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.9214 | 0.9222 | 0.9214 | 0.9216 |
| Decision Tree | 0.8920 | 0.8917 | 0.8920 | 0.8916 |
| KNN | 0.9166 | 0.9174 | 0.9166 | 0.9168 |
| Naive Bayes | 0.8979 | 0.9007 | 0.8979 | 0.8981 |
| Random Forest | 0.9199 | 0.9199 | 0.9199 | 0.9198 |

## 5. AUC and MCC

| Model | AUC | MCC |
|---|---:|---:|
| Logistic Regression | 0.9948 | 0.9050 |
| Decision Tree | 0.9450 | 0.8696 |
| KNN | 0.9833 | 0.8992 |
| Naive Bayes | 0.9916 | 0.8773 |
| Random Forest | 0.9932 | 0.9032 |

## 6. Results and Observations

Logistic Regression achieved the highest accuracy among the evaluated models with an accuracy of 0.9214.

It also achieved the highest AUC of 0.9948 and the highest MCC of 0.9050.

Random Forest achieved a very competitive accuracy of 0.9199 and an AUC of 0.9932.

KNN also performed well, achieving an accuracy of 0.9166.

Decision Tree and Naive Bayes produced lower accuracy compared with the other models.

Based on the evaluated metrics, Logistic Regression provided the strongest overall performance for this dataset.

## 7. Confusion Matrix

A confusion matrix was generated for the classification models to evaluate the relationship between the actual and predicted bean classes.

The confusion matrix helps identify which bean varieties are classified correctly and which classes are confused with one another.

## 8. Streamlit Application

A Streamlit application was developed to demonstrate the trained machine learning models.

The application allows the user to:

- Select a machine learning model.
- Enter dry bean measurements.
- Generate a predicted bean class.
- View prediction probabilities.

The application uses the trained model files stored in the `model` directory.

## 9. Project Structure

```text
dry_bean_ml_assignment_2/
│
├── app/
│   └── app.py
│
├── model/
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   ├── knn.pkl
│   ├── naive_bayes.pkl
│   ├── random_forest.pkl
│   └── scaler.pkl
│
├── results/
│
├── test_data.csv
├── requirements.txt
└── README.md