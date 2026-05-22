# 🌸 Iris Flower Classification — AI Project 2
> Powered by DecodeLabs | Batch 2026

---

## 📌 Project Overview

This project builds a **K-Nearest Neighbors (KNN)** classification model to predict the species of an Iris flower based on its measurements.

| Detail | Info |
|---|---|
| **Algorithm** | K-Nearest Neighbors (KNN) |
| **Dataset** | Iris Dataset (150 samples) |
| **Classes** | Setosa, Versicolor, Virginica |
| **Accuracy** | 100% |
| **Language** | Python 3 |

---

## 📁 Project Structure

```
AI_Project2/
│
├── iris.csv               # Raw Dataset
├── iris_project.py        # Main Python Code
├── README.md              # This File
│
└── iris_graphs/
    ├── 1_confusion_matrix.png   # Model Accuracy Grid
    ├── 2_best_k_value.png       # Best K Graph
    └── 3_petal_chart.png        # Flower Scatter Plot
```

---

## ⚙️ Installation

### Step 1 — Python Check
```bash
python --version
```

### Step 2 — Libraries Install
```bash
pip install pandas scikit-learn matplotlib seaborn
```

---

## 🚀 How to Run

```bash
python iris_project.py
```

---

## 📊 What the Code Does

### 1️⃣ Data Load
```python
df = pd.read_csv("iris.csv")
```
- Loads 150 flower records from CSV
- 4 features + 1 label (species)

### 2️⃣ Preprocessing
```python
X = df.drop('species', axis=1)   # Features
y = le.fit_transform(df['species'])  # Labels → Numbers
```
- Separates input (X) and output (y)
- Converts species names to numbers:
  - setosa → 0
  - versicolor → 1
  - virginica → 2

### 3️⃣ Train-Test Split
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```
- 120 flowers → Training
- 30 flowers → Testing

### 4️⃣ Feature Scaling
```python
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```
- Normalizes all values to same scale
- Prevents bias in distance calculation

### 5️⃣ Model Training
```python
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)
```
- KNN with K=5
- Learns patterns from training data

### 6️⃣ Evaluation
```python
print(classification_report(y_test, predictions))
```
- Accuracy, Precision, Recall, F1 Score

---

## 🌸 Input Format

To predict a new flower, enter 4 measurements:

| Feature | Example | Range |
|---|---|---|
| Sepal Length (cm) | 5.1 | 4.3 – 7.9 |
| Sepal Width (cm) | 3.5 | 2.0 – 4.4 |
| Petal Length (cm) | 1.4 | 1.0 – 6.9 |
| Petal Width (cm) | 0.2 | 0.1 – 2.5 |

---

## 🧪 Sample Test Values

### 🔴 Setosa
```
Sepal Length: 5.1
Sepal Width:  3.5
Petal Length: 1.4
Petal Width:  0.2
```

### 🔵 Versicolor
```
Sepal Length: 6.0
Sepal Width:  2.7
Petal Length: 4.5
Petal Width:  1.5
```

### 🟢 Virginica
```
Sepal Length: 6.3
Sepal Width:  3.3
Petal Length: 6.0
Petal Width:  2.5
```

---

## 📈 Results

```
✅ Accuracy: 1.0 (100%)

              precision    recall  f1-score
    setosa       1.00      1.00      1.00
versicolor       1.00      1.00      1.00
 virginica       1.00      1.00      1.00
```

---

## 📉 Graphs Generated

| Graph | Description |
|---|---|
| `1_confusion_matrix.png` | Shows correct vs wrong predictions |
| `2_best_k_value.png` | Finds the optimal K value |
| `3_petal_chart.png` | Scatter plot of all 3 species |

---

## 🧠 Key Concepts Learned

- ✅ Supervised Learning
- ✅ Data Preprocessing & Scaling
- ✅ Train-Test Split
- ✅ KNN Algorithm
- ✅ Confusion Matrix
- ✅ F1 Score & Classification Report
- ✅ Data Visualization

---

## 👨‍💻 Author

- **Program**: AI Industrial Training — Project 2
- **Organization**: DecodeLabs
- **Batch**: 2026

---

> *"We do not write the rules. We provide history, and the machine derives the logic."*
> — DecodeLabs
