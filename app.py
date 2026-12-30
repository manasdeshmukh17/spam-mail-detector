from flask import Flask, request, render_template
import joblib

app = Flask(__name__)
model = joblib.load("spam_model.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    text = request.form.get("email", "")
    result = None
    if text.strip():
        p = float(model.predict_proba([text])[0][1])
        label = "Spam" if p >= 0.8 else "Not spam" if p <= 0.2 else "Not sure"
        result = {"label": label, "percent": round(p * 100, 1),
                  "kind": label.lower().replace(" ", "-"),
                  "short": len(text.split()) < 15}
    return render_template("index.html", text=text, result=result)

if __name__ == "__main__":
    app.run()
