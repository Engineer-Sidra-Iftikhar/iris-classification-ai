"""
Data Classification Using AI (KNN)
-----------------------------------
Trains a simple K-Nearest Neighbors model on the Iris flower dataset
to classify flowers into 3 species: Setosa, Versicolor, Virginica.

Decodelab Internship Program - Project 2
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import pandas as pd


def main():
    # -------------------------------------------------
    # STEP 1: Load and understand the dataset
    # -------------------------------------------------
    iris = load_iris()
    X = iris.data          # 4 features: sepal length/width, petal length/width
    y = iris.target        # 3 classes: 0=Setosa, 1=Versicolor, 2=Virginica

    df = pd.DataFrame(X, columns=iris.feature_names)
    df["species"] = [iris.target_names[i] for i in y]

    print("=" * 55)
    print("STEP 1: Dataset Overview")
    print("=" * 55)
    print(f"Total samples : {df.shape[0]}")
    print(f"Features      : {iris.feature_names}")
    print(f"Classes       : {list(iris.target_names)}")
    print("\nFirst 5 rows:\n", df.head())

    # -------------------------------------------------
    # STEP 2: Feature scaling (the "gatekeeper rule")
    # -------------------------------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # -------------------------------------------------
    # STEP 3: Train-test split (80% train, 20% test)
    # -------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, shuffle=True
    )

    print("\n" + "=" * 55)
    print("STEP 2: Train-Test Split")
    print("=" * 55)
    print(f"Training samples : {len(X_train)}")
    print(f"Testing samples  : {len(X_test)}")

    # -------------------------------------------------
    # STEP 4: Build and train the KNN model
    # -------------------------------------------------
    k = 5
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)

    # -------------------------------------------------
    # STEP 5: Predict on test data
    # -------------------------------------------------
    predictions = model.predict(X_test)

    # -------------------------------------------------
    # STEP 6: Evaluate the model
    # -------------------------------------------------
    acc = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)
    report = classification_report(y_test, predictions, target_names=iris.target_names)

    print("\n" + "=" * 55)
    print(f"STEP 3: Model Evaluation (K={k})")
    print("=" * 55)
    print(f"Accuracy: {acc * 100:.2f}%\n")
    print("Confusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(report)

    # -------------------------------------------------
    # BONUS: Predict a brand-new flower sample
    # -------------------------------------------------
    print("=" * 55)
    print("BONUS: Predicting a new flower sample")
    print("=" * 55)
    sample = [[5.1, 3.5, 1.4, 0.2]]  # looks like a Setosa
    sample_scaled = scaler.transform(sample)
    predicted_class = model.predict(sample_scaled)[0]
    print(f"Sample measurements: {sample[0]}")
    print(f"Predicted species  : {iris.target_names[predicted_class]}")


if __name__ == "__main__":
    main()
