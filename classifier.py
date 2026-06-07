# ============================================
# PROJECT 2: Data Classification Using AI
# DecodeLabs Industrial Training - Batch 2026
# Algorithm: K-Nearest Neighbors (KNN)
# Dataset: Iris Flowers
# ============================================

# ----------------------------
# IMPORTING TOOLS
# Think of these like importing
# special toolboxes we need
# ----------------------------
from sklearn.datasets import load_iris          # The flower dataset
from sklearn.model_selection import train_test_split  # To split data
from sklearn.preprocessing import StandardScaler      # To scale/normalize data
from sklearn.neighbors import KNeighborsClassifier    # The KNN algorithm
from sklearn.metrics import classification_report, confusion_matrix  # To check results
import numpy as np

# ----------------------------
# STEP 1: LOAD THE DATASET
# The Iris dataset has 150 flowers
# Each flower has 4 measurements:
# sepal length, sepal width,
# petal length, petal width
# And belongs to 1 of 3 types:
# Setosa, Versicolor, Virginica
# ----------------------------
print("=" * 50)
print("   🌸 PROJECT 2: Iris Flower Classifier")
print("=" * 50)

iris = load_iris()

# X = the measurements (features) — what we use to predict
# y = the flower type (label)    — what we want to predict
X = iris.data
y = iris.target

print(f"\n✅ Dataset Loaded!")
print(f"   Total flowers: {len(X)}")
print(f"   Features per flower: {X.shape[1]}")
print(f"   Flower types: {iris.target_names}")

# ----------------------------
# STEP 2: SPLIT THE DATA
# We split data into:
# 80% Training → AI learns from this
# 20% Testing  → We test AI on this
# (AI never sees test data during learning!)
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20% for testing
    random_state=42,    # fixed shuffle so results are same every time
    shuffle=True        # shuffle before splitting
)

print(f"\n✅ Data Split Complete!")
print(f"   Training flowers: {len(X_train)} (80%)")
print(f"   Testing flowers:  {len(X_test)} (20%)")

# ----------------------------
# STEP 3: FEATURE SCALING
# Some measurements are big (like 500)
# and some are small (like 0.5)
# This makes the AI confused!
# StandardScaler makes ALL values
# between -2 and +2 so they're equal
# ----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)  # learn scale from training data
X_test = scaler.transform(X_test)        # apply same scale to test data

print(f"\n✅ Feature Scaling Done!")
print(f"   All values normalized to same range")

# ----------------------------
# STEP 4: CREATE & TRAIN THE MODEL
# KNN = K-Nearest Neighbors
# How it works:
# "Look at the 5 closest flowers
#  in the training data.
#  Whatever most of them are,
#  that's what this new flower is!"
# ----------------------------
model = KNeighborsClassifier(n_neighbors=5)  # K=5 means look at 5 neighbors
model.fit(X_train, y_train)                   # TRAIN: show it all training flowers

print(f"\n✅ Model Trained!")
print(f"   Algorithm: K-Nearest Neighbors")
print(f"   K value: 5 neighbors")

# ----------------------------
# STEP 5: MAKE PREDICTIONS
# Now test the model on flowers
# it has NEVER seen before!
# ----------------------------
predictions = model.predict(X_test)

# ----------------------------
# STEP 6: CHECK THE RESULTS
# Accuracy = how many did it get right?
# ----------------------------
accuracy = model.score(X_test, y_test)

print(f"\n{'=' * 50}")
print(f"   📊 MODEL RESULTS")
print(f"{'=' * 50}")
print(f"\n🎯 Accuracy: {accuracy * 100:.2f}%")

# Confusion Matrix — shows what got right/wrong
print(f"\n📋 Confusion Matrix:")
print(f"   (Rows = Actual, Columns = Predicted)")
cm = confusion_matrix(y_test, predictions)
print(cm)

# Detailed Report — Precision, Recall, F1 Score
print(f"\n📈 Detailed Classification Report:")
print(classification_report(y_test, predictions,
                             target_names=iris.target_names))

# ----------------------------
# STEP 7: PREDICT A NEW FLOWER
# Let's test with a brand new flower
# that was never in our dataset!
# ----------------------------
print(f"{'=' * 50}")
print(f"   🔮 PREDICT A NEW FLOWER")
print(f"{'=' * 50}")

# A new flower's measurements:
# [sepal_length, sepal_width, petal_length, petal_width]
new_flower = [[5.1, 3.5, 1.4, 0.2]]   # These measurements look like Setosa

# Scale it the same way we scaled training data
new_flower_scaled = scaler.transform(new_flower)

# Ask the model what type it is
result = model.predict(new_flower_scaled)
flower_name = iris.target_names[result[0]]

print(f"\n   New flower measurements:")
print(f"   Sepal Length: {new_flower[0][0]} cm")
print(f"   Sepal Width:  {new_flower[0][1]} cm")
print(f"   Petal Length: {new_flower[0][2]} cm")
print(f"   Petal Width:  {new_flower[0][3]} cm")
print(f"\n   🌸 Predicted Flower Type: {flower_name.upper()}")
print(f"\n{'=' * 50}")
print(f"   ✅ Project 2 Complete!")
print(f"{'=' * 50}")