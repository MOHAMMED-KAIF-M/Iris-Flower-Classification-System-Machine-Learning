# train_model.py
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import joblib, os

# Load iris data
iris = load_iris()
X, y = iris.data, iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

# Train model
clf = DecisionTreeClassifier()
clf.fit(X_train, y_train)

# Make sure model folder exists
os.makedirs("model", exist_ok=True)

# Save model
joblib.dump(clf, "model/iris_model.pkl")
print("Model trained and saved as iris_model.pkl ✅")
