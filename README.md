# Data Classification Using AI (KNN) 🌸

A supervised-learning project that trains a **K-Nearest Neighbors (KNN)** classifier on the classic **Iris flower dataset** to predict a flower's species from its measurements. Built as **Project 2** of the **Decodelab Internship Program**.

## 📌 Overview

| | |
|---|---|
| **Project Title** | Data Classification Using AI |
| **Goal** | Build a basic classification model using a small dataset |
| **Key Skills** | Data handling, supervised learning basics, model training |

### Key Requirements
- Load and understand a dataset
- Split data into training and testing sets
- Apply a simple classification algorithm

## 🌼 About the Dataset

The **Iris dataset** is the classic starter dataset for classification, built directly into scikit-learn (no download needed):

| | |
|---|---|
| Samples | 150 (balanced) |
| Classes | 3 — Setosa, Versicolor, Virginica |
| Features | 4 — Sepal Length, Sepal Width, Petal Length, Petal Width (all in cm) |

## ⚙️ How It Works (Pipeline)

1. **Load & understand the data** — read the 150 flower samples and their 4 measurements
2. **Feature scaling** — `StandardScaler` normalizes all measurements to the same range (mean=0, variance=1) so no single feature dominates
3. **Train-test split** — data is shuffled and split 80% training / 20% testing
4. **Train the model** — a `KNeighborsClassifier` (K=5) learns patterns from the training data
5. **Predict** — the trained model predicts species for the unseen test data
6. **Evaluate** — accuracy, confusion matrix, and a full classification report (precision/recall/F1) are printed
7. **Bonus** — the model predicts the species of one brand-new sample flower

## 🚀 Usage

```bash
pip install scikit-learn pandas
python classifier.py
```

**Example output:**

```
STEP 3: Model Evaluation (K=5)
Accuracy: 100.00%

Confusion Matrix:
[[10  0  0]
 [ 0  9  0]
 [ 0  0 11]]

Classification Report:
              precision    recall  f1-score   support
      setosa       1.00      1.00      1.00        10
  versicolor       1.00      1.00      1.00         9
   virginica       1.00      1.00      1.00        11
```

## 🧠 Key Concepts Learned

- **Supervised learning**: teaching a model using labeled historical data instead of hardcoded rules
- **Feature scaling**: why raw, unscaled numbers can bias a model
- **Train/test split**: keeping a portion of data unseen to fairly evaluate performance
- **K-Nearest Neighbors (KNN)**: classifying a new point based on the majority vote of its closest neighbors
- **Evaluation metrics**: why accuracy alone can be misleading, and how confusion matrix / precision / recall / F1-score give a fuller picture

## 📁 Project Structure

```
iris-classification-ai/
├── classifier.py     # Main script (load → scale → split → train → predict → evaluate)
├── README.md          # Project documentation
└── LICENSE            # MIT License
```

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---
*Submitted as part of the Decodelab Internship Program.*
