# ============================================================
#  Heart Disease Detector
#  Built using: scikit-learn, pandas, matplotlib
#  Dataset: Cleveland Heart Disease (UCI ML Repository)
#  Author: Nethmi Illankoon
# ============================================================

# STEP 1: Import the libraries we need
# Think of these like toolkits — each one does a specific job

import pandas as pd          # for loading and handling data (like Excel in Python)
import numpy as np           # for math and numbers
import matplotlib.pyplot as plt  # for drawing charts
import seaborn as sns        # for prettier charts
from sklearn.model_selection import train_test_split  # to split data into train/test
from sklearn.preprocessing import StandardScaler      # to normalize our numbers
from sklearn.neural_network import MLPClassifier      # our neural network model
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)
import warnings
warnings.filterwarnings('ignore')  # hide unimportant warning messages


# ============================================================
# STEP 2: Load the dataset
# ============================================================

print("=" * 55)
print("  HEART DISEASE DETECTOR — by Nethmi Illankoon")
print("=" * 55)
print("\n📂 Loading dataset...")

# The Cleveland Heart Disease dataset (saved locally as heart.csv)
# Download from: https://archive.ics.uci.edu/ml/datasets/heart+Disease
df = pd.read_csv("heart.csv")
print(f"✅ Dataset loaded! Shape: {df.shape[0]} patients × {df.shape[1]} features")


# ============================================================
# STEP 3: Clean the data
# ============================================================

print("\n🧹 Cleaning data...")

# Replace any missing values (?) with the column average
df.fillna(df.mean(), inplace=True)

# Target is already binary: 0 = healthy, 1 = heart disease
print(f"   Healthy patients : {(df['target'] == 0).sum()}")
print(f"   Diseased patients: {(df['target'] == 1).sum()}")


# ============================================================
# STEP 4: Prepare features and labels
# ============================================================

print("\n⚙️  Preparing features...")

# X = the input features (everything except the answer)
# y = the labels (the answer: 0 or 1)
X = df.drop("target", axis=1)
y = df["target"]

# Split into training set (80%) and testing set (20%)
# The model learns from training data, we test it on unseen test data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,         # 20% goes to testing
    random_state=42,       # fixed seed so results are reproducible
    stratify=y             # keep same ratio of sick/healthy in both sets
)

# Normalize features: scale all numbers to a similar range
# Neural networks work much better when inputs are on a similar scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # learn scale from training data
X_test_scaled  = scaler.transform(X_test)       # apply same scale to test data

print(f"   Training samples : {X_train_scaled.shape[0]}")
print(f"   Testing samples  : {X_test_scaled.shape[0]}")


# ============================================================
# STEP 5: Build and train the Neural Network
# ============================================================

print("\n🧠 Training neural network...")

# MLPClassifier = Multi-Layer Perceptron (a type of neural network)
# hidden_layer_sizes = (64, 32) means:
#   - Layer 1: 64 neurons
#   - Layer 2: 32 neurons
model = MLPClassifier(
    hidden_layer_sizes=(64, 32),  # two hidden layers
    activation="relu",            # ReLU activation function
    max_iter=500,                 # train for up to 500 rounds
    random_state=42,
    early_stopping=True,          # stop if no improvement (prevents overfitting)
    validation_fraction=0.1       # use 10% of training data for validation
)

model.fit(X_train_scaled, y_train)
print("✅ Training complete!")


# ============================================================
# STEP 6: Evaluate the model
# ============================================================

print("\n📊 Evaluating model...")

y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n   Test Accuracy: {accuracy * 100:.1f}%")
print("\n   Detailed Report:")
print(classification_report(y_test, y_pred, target_names=["Healthy", "Disease"]))


# ============================================================
# STEP 7: Visualize results
# ============================================================

print("\n📈 Generating visualizations...")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Heart Disease Detector — Results", fontsize=16, fontweight="bold")

# --- Plot 1: Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Healthy", "Disease"])
disp.plot(ax=axes[0], colorbar=False, cmap="Blues")
axes[0].set_title("Confusion Matrix")

# --- Plot 2: Age Distribution by Disease ---
colors = {0: "#4CAF50", 1: "#F44336"}
for label, color in colors.items():
    subset = df[df["target"] == label]["age"]
    axes[1].hist(subset, bins=15, alpha=0.6, color=color,
                 label="Healthy" if label == 0 else "Disease")
axes[1].set_xlabel("Age")
axes[1].set_ylabel("Count")
axes[1].set_title("Age Distribution by Heart Disease")
axes[1].legend()

# --- Plot 3: Feature Importance (approximate via model weights) ---
feature_importance = np.abs(model.coefs_[0]).mean(axis=1)
feat_df = pd.Series(feature_importance, index=X.columns).sort_values(ascending=True)
feat_df.plot(kind="barh", ax=axes[2], color="#2196F3")
axes[2].set_title("Feature Importance (Neural Network Weights)")
axes[2].set_xlabel("Importance Score")

plt.tight_layout()
plt.savefig("results.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Results saved as 'results.png'")


# ============================================================
# STEP 8: Try it with a new patient
# ============================================================

print("\n" + "=" * 55)
print("  🏥 PREDICT FOR A NEW PATIENT")
print("=" * 55)

# Example patient data — you can change these values!
new_patient = pd.DataFrame([{
    "age": 55,
    "sex": 1,        # male
    "cp": 2,         # non-anginal chest pain
    "trestbps": 140,
    "chol": 250,
    "fbs": 0,
    "restecg": 1,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 1.2,
    "slope": 2,
    "ca": 0,
    "thal": 3
}])

new_patient_scaled = scaler.transform(new_patient)
prediction = model.predict(new_patient_scaled)[0]
probability = model.predict_proba(new_patient_scaled)[0][1]

print(f"\n   Patient age: 55 | Sex: Male | Cholesterol: 250 mg/dl")
print(f"\n   Prediction  : {'⚠️  Heart Disease Detected' if prediction == 1 else '✅ No Heart Disease'}")
print(f"   Confidence  : {probability * 100:.1f}% probability of disease")

print("\n" + "=" * 55)
print("  Done! Check 'results.png' for visualizations.")
print("=" * 55)
