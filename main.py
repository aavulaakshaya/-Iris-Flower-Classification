# =============================================================================
# IRIS FLOWER CLASSIFICATION - Machine Learning Project
# Algorithm: Random Forest Classifier
# Libraries: Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn
# =============================================================================

# =============================================================================
# SECTION 1: IMPORT LIBRARIES
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend (works without a display)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
from sklearn.preprocessing import StandardScaler
import joblib

warnings.filterwarnings('ignore')

# Create output directory for saved plots
os.makedirs('outputs', exist_ok=True)

print("=" * 60)
print("   IRIS FLOWER CLASSIFICATION - Random Forest Classifier")
print("=" * 60)

# =============================================================================
# SECTION 2: LOAD DATASET
# =============================================================================

print("\n[SECTION 2] Loading Dataset...")

# Load the built-in Iris dataset from Scikit-learn
iris = load_iris()

# Convert to a Pandas DataFrame for easier handling
df = pd.DataFrame(
    data=iris.data,
    columns=iris.feature_names
)

# Add the target (species label) column
df['species'] = iris.target

# Map numeric labels to flower names for readability
df['species_name'] = df['species'].map(
    {0: 'setosa', 1: 'versicolor', 2: 'virginica'}
)

print("Dataset loaded successfully!")

# =============================================================================
# SECTION 3: DATA EXPLORATION
# =============================================================================

print("\n[SECTION 3] Data Exploration")
print("-" * 40)

# Display number of samples (rows) and features (columns)
print(f"Number of Samples  : {iris.data.shape[0]}")
print(f"Number of Features : {iris.data.shape[1]}")

# Display feature names
print(f"\nFeature Names:")
for i, name in enumerate(iris.feature_names, 1):
    print(f"  {i}. {name}")

# Display target class names
print(f"\nTarget Classes:")
for i, cls in enumerate(iris.target_names):
    print(f"  {i}. {cls}")

# Display class distribution
print(f"\nClass Distribution:")
print(df['species_name'].value_counts().to_string())

# Display first 5 rows
print(f"\nFirst 5 Rows of Dataset:")
print(df.head().to_string(index=False))

# Display basic statistics
print(f"\nBasic Statistical Summary:")
print(df.drop(columns=['species', 'species_name']).describe().round(2).to_string())

# Check for missing values
missing = df.isnull().sum().sum()
print(f"\nMissing Values: {missing} (no preprocessing required)")

# =============================================================================
# SECTION 4: DATA PREPROCESSING & TRAIN-TEST SPLIT
# =============================================================================

print("\n[SECTION 4] Data Preprocessing & Train-Test Split")
print("-" * 40)

# Separate features (X) and labels (y)
X = iris.data   # shape: (150, 4)
y = iris.target  # shape: (150,)

# Feature Scaling: StandardScaler normalizes features to mean=0, std=1
# This helps some models converge faster (good practice even for Random Forest)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data: 80% training, 20% testing
# random_state=42 ensures reproducible results
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,
    random_state=42,
    stratify=y  # Maintain class balance in both splits
)

print(f"Total Samples       : {len(X)}")
print(f"Training Samples    : {len(X_train)} ({len(X_train)/len(X)*100:.0f}%)")
print(f"Testing Samples     : {len(X_test)}  ({len(X_test)/len(X)*100:.0f}%)")

# =============================================================================
# SECTION 5: MODEL TRAINING
# =============================================================================

print("\n[SECTION 5] Model Training - Random Forest Classifier")
print("-" * 40)

# Initialize the Random Forest Classifier
# n_estimators: number of decision trees in the forest
# max_depth: maximum depth of each tree (None = grow until pure)
# random_state: ensures reproducibility
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    random_state=42,
    n_jobs=-1  # Use all available CPU cores
)

# Train the model on the training set
model.fit(X_train, y_train)

print("Model trained successfully!")
print(f"Number of Trees     : {model.n_estimators}")
print(f"Number of Features  : {model.n_features_in_}")

# Save the trained model to disk using joblib
joblib.dump(model, 'iris_model.pkl')
print("\nModel saved as 'iris_model.pkl'")

# =============================================================================
# SECTION 6: PREDICTION
# =============================================================================

print("\n[SECTION 6] Making Predictions")
print("-" * 40)

# Generate predictions on the test set
y_pred = model.predict(X_test)

# Get prediction probabilities (confidence scores)
y_proba = model.predict_proba(X_test)

# Display sample predictions: Actual vs Predicted
print("Sample Predictions (Actual vs Predicted):")
print(f"{'#':<5} {'Actual':<15} {'Predicted':<15} {'Confidence':>10}")
print("-" * 48)

class_names = iris.target_names
for i in range(min(10, len(y_test))):
    actual    = class_names[y_test[i]]
    predicted = class_names[y_pred[i]]
    confidence = y_proba[i][y_pred[i]] * 100
    match = "✓" if y_test[i] == y_pred[i] else "✗"
    print(f"{i+1:<5} {actual:<15} {predicted:<15} {confidence:>9.1f}%  {match}")

# =============================================================================
# SECTION 7: EVALUATION
# =============================================================================

print("\n[SECTION 7] Model Evaluation")
print("-" * 40)

# --- Accuracy Score ---
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy : {accuracy * 100:.2f}%")

# --- Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred)
print(f"\nConfusion Matrix:")
print(f"{'':>12}", end="")
for name in class_names:
    print(f"{name:>12}", end="")
print()
for i, row in enumerate(cm):
    print(f"{class_names[i]:>12}", end="")
    for val in row:
        print(f"{val:>12}", end="")
    print()

# --- Classification Report ---
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=class_names))

# =============================================================================
# SECTION 8: VISUALIZATION
# =============================================================================

print("[SECTION 8] Generating Visualizations...")
print("-" * 40)

# Use the original (unscaled) DataFrame for plots so axis labels are meaningful
plot_df = df.copy()

# ---- Plot 1: Pair Plot ----
print("  Creating Pair Plot...")
sns.set_theme(style='whitegrid', palette='Set2')
pair_plot = sns.pairplot(
    plot_df.drop(columns=['species']),
    hue='species_name',
    diag_kind='kde',
    plot_kws={'alpha': 0.7, 'edgecolor': 'k', 'linewidth': 0.5},
    height=2.2
)
pair_plot.figure.suptitle('Iris Dataset — Pair Plot', y=1.02, fontsize=14, fontweight='bold')
pair_plot.savefig('outputs/pair_plot.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Pair Plot saved → outputs/pair_plot.png")

# ---- Plot 2: Feature Importance ----
print("  Creating Feature Importance Graph...")
importances = model.feature_importances_
feature_names = iris.feature_names
indices = np.argsort(importances)[::-1]  # Sort descending

fig, ax = plt.subplots(figsize=(8, 5))
colors = sns.color_palette('viridis', len(feature_names))
bars = ax.bar(
    range(len(feature_names)),
    importances[indices],
    color=[colors[i] for i in range(len(feature_names))],
    edgecolor='black',
    linewidth=0.8
)
ax.set_title('Feature Importance — Random Forest', fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Features', fontsize=12)
ax.set_ylabel('Importance Score', fontsize=12)
ax.set_xticks(range(len(feature_names)))
ax.set_xticklabels([feature_names[i] for i in indices], rotation=15, ha='right', fontsize=10)

# Annotate bars with importance values
for bar, importance in zip(bars, importances[indices]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.005,
        f'{importance:.3f}',
        ha='center', va='bottom', fontsize=9, fontweight='bold'
    )

ax.set_ylim(0, max(importances) * 1.2)
ax.grid(axis='y', alpha=0.4)
plt.tight_layout()
plt.savefig('outputs/feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Feature Importance saved → outputs/feature_importance.png")

# ---- Plot 3: Confusion Matrix Heatmap ----
print("  Creating Confusion Matrix Heatmap...")
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names,
    linewidths=0.5,
    ax=ax
)
ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Predicted Label', fontsize=12)
ax.set_ylabel('True Label', fontsize=12)
plt.tight_layout()
plt.savefig('outputs/confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Confusion Matrix saved → outputs/confusion_matrix.png")

# ---- Plot 4: Distribution of each feature per species ----
print("  Creating Feature Distribution Plot...")
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.flatten()
palette = sns.color_palette('Set2', 3)

for i, feature in enumerate(iris.feature_names):
    for j, species in enumerate(class_names):
        data = df[df['species_name'] == species][feature]
        axes[i].hist(data, bins=15, alpha=0.6, label=species, color=palette[j], edgecolor='black', linewidth=0.5)
    axes[i].set_title(feature, fontsize=11, fontweight='bold')
    axes[i].set_xlabel('Value (cm)', fontsize=9)
    axes[i].set_ylabel('Frequency', fontsize=9)
    axes[i].legend(fontsize=8)
    axes[i].grid(alpha=0.3)

fig.suptitle('Feature Distributions by Species', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('outputs/feature_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Feature Distributions saved → outputs/feature_distributions.png")

# =============================================================================
# FINAL SUMMARY
# =============================================================================

print("\n" + "=" * 60)
print("   FINAL RESULTS SUMMARY")
print("=" * 60)
print(f"  Algorithm        : Random Forest Classifier")
print(f"  Training Samples : {len(X_train)}")
print(f"  Testing Samples  : {len(X_test)}")
print(f"  Final Accuracy   : {accuracy * 100:.2f}%")
print(f"  Saved Model      : iris_model.pkl")
print(f"  Saved Plots      : outputs/")
print("=" * 60)
print("\nProject completed successfully!")
