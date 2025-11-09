from flask import Flask, render_template, request, redirect, session, url_for
import joblib
import os
from sklearn.datasets import load_iris

app = Flask(__name__)
app.secret_key = os.urandom(24).hex()

VALID_USER = "kaifu123"
VALID_PASS = "kaifu@123"

MODEL_PATH = os.path.join("model", "iris_model.pkl")
try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    raise FileNotFoundError("Model file 'model/iris_model.pkl' not found. Train and save it first.")

iris = load_iris()

def login_required(fn):
    from functools import wraps
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if session.get("logged_in"):
            return fn(*args, **kwargs)
        return redirect(url_for("login"))
    return wrapper

@app.route("/")
@login_required
def home():
    return render_template("home.html", user=session.get("user"))

@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    result = None
    if request.method == "POST":
        try:
            inputs = [
                request.form.get("sepal_len", "").strip(),
                request.form.get("sepal_wid", "").strip(),
                request.form.get("petal_len", "").strip(),
                request.form.get("petal_wid", "").strip(),
            ]

            if not all(inputs):
                result = "⚠️ All fields are required."
            else:
                vals = [float(v) for v in inputs]
                if any(v <= 0 for v in vals):
                    result = "⚠️ Please enter positive numbers only."
                else:
                    pred = model.predict([vals])[0]
                    result = f"🌸 Predicted Iris Flower: {iris.target_names[pred].capitalize()}"
        except ValueError:
            result = "⚠️ Invalid input — enter numeric values only."
        except Exception as e:
            result = f"⚠️ Error: {str(e)}"
    return render_template("predict.html", result=result, user=session.get("user"))

@app.route("/about")
@login_required
def about():
    return render_template("about.html", user=session.get("user"))

@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("logged_in"):
        return redirect(url_for("home"))
    error = None
    if request.method == "POST":
        user = request.form.get("username", "").strip()
        pwd = request.form.get("password", "").strip()
        if user == VALID_USER and pwd == VALID_PASS:
            session["logged_in"] = True
            session["user"] = user
            return redirect(url_for("home"))
        error = "❌ Invalid username or password."
    return render_template("login.html", error=error)

@app.route("/logout")
@login_required
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.errorhandler(404)
def not_found(e):
    return render_template("404.html"), 404

if __name__ == "__main__":
    app.run(debug=True)
