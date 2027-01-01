# Iris Flower Classification System (Machine Learning)

A supervised machine learning project that predicts the species of an iris flower — Setosa, Versicolor or Virginica — from sepal and petal measurements, served through a small web app.

## Dataset
- Iris dataset from scikit-learn: 150 samples, 3 species
- Features: sepal length, sepal width, petal length, petal width

## Algorithms Compared
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Support Vector Machine (SVM)
- Random Forest

## Tech Stack
- Python, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn
- Flask web interface (`app.py`, `templates/`, `static/`)

## Project Structure
- `train_model.py` — model training
- `model/` — trained model files
- `app.py` — web application for predictions

## Run Locally
```bash
pip install numpy pandas scikit-learn flask matplotlib seaborn
python train_model.py
python app.py
```

---

Built by [Mohammed Kaif M](https://github.com/MOHAMMED-KAIF-M) — AI/ML Engineer | Generative AI Engineer | Python Developer, Bengaluru.
