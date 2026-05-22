import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# ✅ Folder Create 
folder = "iris_graphs"
os.makedirs(folder, exist_ok=True)
print(f"📁 Folder Ready: {folder}/")

# ✅ Data Load
df = pd.read_csv("iris.csv")
X = df.drop('species', axis=1)
y = df['species']

# ✅ Encode
le = LabelEncoder()
y = le.fit_transform(y)

# ✅ Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ✅ Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ✅ Model Train
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

# ✅ Result Print
print("\n✅ Accuracy:", accuracy_score(y_test, predictions))
print("\n📊 Report:")
print(classification_report(y_test, predictions,
      target_names=le.classes_))

# ✅ Graph 1 — Confusion Matrix Save
cm = confusion_matrix(y_test, predictions)
plt.figure(figsize=(8, 6))
sns.heatmap(cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=le.classes_,
            yticklabels=le.classes_)
plt.title('Confusion Matrix')
plt.ylabel('Actual Flower')
plt.xlabel('Predicted Flower')
plt.savefig(f"{folder}/1_confusion_matrix.png")
plt.close()
print("✅ Graph 1 Saved: confusion_matrix.png")

# ✅ Graph 2 — Best K Value Save
error_rates = []
for k in range(1, 31):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    pred = knn.predict(X_test)
    error = 1 - accuracy_score(y_test, pred)
    error_rates.append(error)

best_k = error_rates.index(min(error_rates)) + 1
print(f"✅ Best K Value: {best_k}")

plt.figure(figsize=(10, 6))
plt.plot(range(1, 31), error_rates,
         color='blue',
         marker='o',
         markerfacecolor='red')
plt.title('Finding Best K Value')
plt.xlabel('K Value')
plt.ylabel('Error Rate')
plt.xticks(range(1, 31))
plt.grid(True)
plt.savefig(f"{folder}/2_best_k_value.png")
plt.close()
print("✅ Graph 2 Saved: best_k_value.png")

# ✅ Graph 3 — Petal Chart Save
plt.figure(figsize=(10, 6))
colors = {'setosa': 'red',
          'versicolor': 'blue',
          'virginica': 'green'}
for sp in df['species'].unique():
    subset = df[df['species'] == sp]
    plt.scatter(subset['petal_length'],
                subset['petal_width'],
                label=sp,
                c=colors[sp],
                s=100)
plt.title('🌸 Iris Flowers - Petal Chart')
plt.xlabel('Petal Length')
plt.ylabel('Petal Width')
plt.legend()
plt.grid(True)
plt.savefig(f"{folder}/3_petal_chart.png")
plt.close()
print("✅ Graph 3 Saved: petal_chart.png")

print(f"\n📁 All Graphs Saved in '{folder}/' folder!")

# ✅ Model Run — User Input
def predict_flower():
    print("\n🌸 IRIS FLOWER PREDICTOR 🌸")
    print("=" * 35)
    sepal_length = float(input("Enter Sepal Length (e.g., 5.1): "))
    sepal_width  = float(input("Enter Sepal Width  (e.g., 3.5): "))
    petal_length = float(input("Enter Petal Length (e.g., 1.4): "))
    petal_width  = float(input("Enter Petal Width  (e.g., 0.2): "))

    new_flower = np.array([[sepal_length, sepal_width,
                            petal_length, petal_width]])
    new_flower_scaled = scaler.transform(new_flower)
    result = model.predict(new_flower_scaled)
    species_name = le.inverse_transform(result)

    print("\n" + "=" * 35)
    print(f"✅ This is a {species_name[0].upper()}!")
    print("=" * 35)

predict_flower()