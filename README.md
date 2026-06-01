# 🌸 Iris Flower Classification

A beginner-friendly machine learning project that classifies Iris flowers into three species using a **Random Forest Classifier** built with Scikit-learn.

---

## 📌 Project Objective

The goal of this project is to build a supervised machine learning model that can accurately predict the species of an Iris flower based on four physical measurements:

- Sepal Length (cm)
- Sepal Width (cm)
- Petal Length (cm)
- Petal Width (cm)

The model is trained on the well-known **Iris dataset** and evaluated using standard classification metrics.

---

## 📂 Project Structure

```
iris-classification/
│
├── main.py                   # Complete ML pipeline source code
├── requirements.txt          # Python package dependencies
├── README.md                 # Project documentation (this file)
├── iris_model.pkl            # Saved trained model (generated on run)
│
└── outputs/                  # Generated visualizations (created on run)
    ├── pair_plot.png
    ├── feature_importance.png
    ├── confusion_matrix.png
    └── feature_distributions.png
```

---

## 📊 Dataset Description

| Property         | Details                                         |
|------------------|-------------------------------------------------|
| **Source**       | `sklearn.datasets.load_iris` (built-in)         |
| **Samples**      | 150 (50 per class)                              |
| **Features**     | 4 numeric features                              |
| **Classes**      | 3 (Setosa, Versicolor, Virginica)               |
| **Missing Values** | None                                          |

### Features

| Feature           | Description                        |
|-------------------|------------------------------------|
| sepal length (cm) | Length of the sepal in centimeters |
| sepal width (cm)  | Width of the sepal in centimeters  |
| petal length (cm) | Length of the petal in centimeters |
| petal width (cm)  | Width of the petal in centimeters  |

### Target Classes

| Label | Species           |
|-------|-------------------|
| 0     | Iris Setosa       |
| 1     | Iris Versicolor   |
| 2     | Iris Virginica    |

---

## ⚙️ Algorithm Used

### Random Forest Classifier

A **Random Forest** is an ensemble learning method that builds multiple decision trees during training and outputs the class that is the **mode of the classes** predicted by individual trees.

**Key Parameters Used:**

| Parameter       | Value  | Description                            |
|----------------|--------|----------------------------------------|
| `n_estimators`  | 100    | Number of decision trees in the forest |
| `max_depth`     | None   | Trees grow until all leaves are pure   |
| `random_state`  | 42     | Ensures reproducible results           |
| `n_jobs`        | -1     | Use all available CPU cores            |

**Why Random Forest?**
- Handles both linear and non-linear relationships
- Robust to overfitting (due to averaging across trees)
- Provides feature importance scores
- Works well on small datasets
- Requires minimal hyperparameter tuning for good performance

---

## 🔁 ML Pipeline

```
Load Dataset
    ↓
Data Exploration (shape, classes, statistics)
    ↓
Preprocessing (StandardScaler normalization)
    ↓
Train-Test Split (80% train / 20% test, stratified)
    ↓
Model Training (RandomForestClassifier)
    ↓
Prediction (on test set)
    ↓
Evaluation (Accuracy, Confusion Matrix, Classification Report)
    ↓
Visualization (Pair Plot, Feature Importance, etc.)
    ↓
Save Model (iris_model.pkl)
```

---

## 📈 Results and Accuracy

> Results are generated fresh each time `main.py` is run. Below are **typical expected results**.

| Metric              | Score     |
|---------------------|-----------|
| **Model Accuracy**  | ~96–100%  |
| Precision (avg)     | ~97%      |
| Recall (avg)        | ~97%      |
| F1-Score (avg)      | ~97%      |

### Sample Classification Report

```
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        10
  versicolor       1.00      1.00      1.00        10
   virginica       1.00      1.00      1.00        10

    accuracy                           1.00        30
   macro avg       1.00      1.00      1.00        30
weighted avg       1.00      1.00      1.00        30
```

### Confusion Matrix

The confusion matrix shows the number of correct and incorrect predictions for each class. Diagonal values represent correct predictions.

---

## 📊 Visualizations

All plots are saved to the `outputs/` folder automatically when `main.py` runs.

| File                         | Description                                      |
|------------------------------|--------------------------------------------------|
| `pair_plot.png`              | Scatter matrix of all feature pairs, by species  |
| `feature_importance.png`     | Bar chart of each feature's importance score     |
| `confusion_matrix.png`       | Heatmap of predicted vs actual class labels      |
| `feature_distributions.png`  | Histogram of each feature grouped by species     |

---

## 🚀 How to Run

### Prerequisites

- Python 3.8 or higher
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/your-username/iris-classification.git
cd iris-classification

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the project
python main.py
```

### Expected Output

```
============================================================
   IRIS FLOWER CLASSIFICATION - Random Forest Classifier
============================================================

[SECTION 2] Loading Dataset...
[SECTION 3] Data Exploration
...
[SECTION 7] Model Evaluation
Model Accuracy : 100.00%
...
============================================================
   FINAL RESULTS SUMMARY
============================================================
  Algorithm        : Random Forest Classifier
  Training Samples : 120
  Testing Samples  : 30
  Final Accuracy   : 100.00%
  Saved Model      : iris_model.pkl
  Saved Plots      : outputs/
============================================================
```

---

## 🔍 Code Sections Overview

| Section | Description |
|---------|-------------|
| **Section 1** | Import all required libraries |
| **Section 2** | Load the Iris dataset using Scikit-learn |
| **Section 3** | Explore the dataset (shape, classes, statistics) |
| **Section 4** | Preprocess data & perform 80/20 train-test split |
| **Section 5** | Train the Random Forest Classifier |
| **Section 6** | Make predictions & display actual vs predicted |
| **Section 7** | Evaluate using accuracy, confusion matrix, classification report |
| **Section 8** | Generate and save all visualizations |

---

## 📦 Dependencies

| Package        | Purpose                             |
|----------------|-------------------------------------|
| `scikit-learn` | ML model, dataset, metrics, split   |
| `pandas`       | DataFrame handling and display      |
| `numpy`        | Numerical operations                |
| `matplotlib`   | Base plotting library               |
| `seaborn`      | Statistical data visualization      |
| `joblib`       | Save and load trained model         |

---

## 🧾 Conclusion

This project demonstrates a complete end-to-end machine learning workflow on the classic Iris dataset:

- **The Random Forest Classifier achieves ~96–100% accuracy**, showing that the four physical measurements (sepal/petal length and width) are highly discriminative features for identifying iris species.
- **Petal length and petal width** are the most important features, contributing the most to classification decisions.
- **Iris Setosa** is the easiest species to classify (linearly separable), while **Versicolor** and **Virginica** occasionally overlap.
- The model is saved as `iris_model.pkl` and can be reloaded for future inference without retraining.

This project is suitable as a foundational machine learning assignment covering data loading, preprocessing, model training, evaluation, and visualization in a clean and organized pipeline.

---

## 👤 Author

**Your Name**
College / University Name
Course: Machine Learning / Data Science
Year: 2024

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
