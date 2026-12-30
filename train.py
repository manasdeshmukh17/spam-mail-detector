import pandas as pd, joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv("enron_spam_data.zip").fillna("")
df["text"] = (df["Subject"] + " " + df["Message"]).str.strip()
df = df[df["text"] != ""].drop_duplicates("text")   # duplicates would inflate the score
y = (df["Spam/Ham"] == "spam").astype(int)
X_tr, X_te, y_tr, y_te = train_test_split(
    df["text"], y, test_size=0.2, stratify=y, random_state=42)

def build(clf):
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                         sublinear_tf=True, max_features=100000), clf)

models = {"Naive Bayes": MultinomialNB(alpha=0.1),
          "Logistic Regression": LogisticRegression(C=10, max_iter=1000),
          "Linear SVM": LinearSVC(C=1)}
# pick the winner using the training data only
scores = {n: cross_val_score(build(m), X_tr, y_tr, cv=3, scoring="f1").mean()
          for n, m in models.items()}
for n, s in scores.items():
    print(f"{n}: cross-validation F1 = {s:.4f}")
best = max(scores, key=scores.get)

clf = models[best]
if best == "Linear SVM":
    clf = CalibratedClassifierCV(clf, cv=3)   # gives probabilities
model = build(clf).fit(X_tr, y_tr)
pred = model.predict(X_te)
print("\nBest:", best, "| emails used:", len(df))
print(classification_report(y_te, pred, target_names=["not spam", "spam"], digits=4))
print(confusion_matrix(y_te, pred))
joblib.dump(model, "spam_model.pkl", compress=3)
