import json
import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def load_jsonl(filename):
  path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
  rows = []
  with open(path, "r", encoding="utf-8") as f:
    for line in f:
      if line.strip():
        rows.append(json.loads(line))
  return rows


def flatten_aspect_rows(records):
  expanded = []
  for r in records:
    base = {
        "review_id": r.get("review_id"),
        "hotel": r.get("hotel"),
        "city": r.get("city"),
        "rating": r.get("rating"),
        "text": r.get("text", ""),
    }
    for lbl in r.get("labels", []):
      expanded.append({
          **base,
          "aspect": lbl.get("aspect"),
          "polarity": lbl.get("polarity"),
      })
  return pd.DataFrame(expanded)


train_df = flatten_aspect_rows(load_jsonl("train_silver.jsonl")).dropna(
    subset=["text", "aspect", "polarity"]
)
test_df = flatten_aspect_rows(load_jsonl("test_gold.jsonl")).dropna(
    subset=["text", "aspect", "polarity"]
)

# Latih ulang TF-IDF + Logistic Regression seperti di run_analysis.py
train_input = (
    train_df["aspect"].astype(str) + " : " + train_df["text"].astype(str)
)
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train = vectorizer.fit_transform(train_input)

clf = LogisticRegression(max_iter=1000, class_weight="balanced")
clf.fit(X_train, train_df["polarity"])

vocab = vectorizer.vocabulary_
classes = list(clf.classes_)


def cek_kata(kata):
  k = kata.strip().lower()
  print(f"\n=== ANALISIS KATA: '{k}' ===")

  # A. Cek bobot di model Logistic Regression
  if k in vocab:
    idx = vocab[k]
    print("Bobot koefisien model Logistic Regression:")
    for c_idx, c_name in enumerate(classes):
      print(f"  - {c_name:8s}: {clf.coef_[c_idx][idx]:+.4f}")
  else:
    print(
        "Kata tidak masuk ke 5.000 fitur teratas TF-IDF (coba cek langsung di"
        " data)."
    )

  # B. Cek kemunculan di test_gold.jsonl
  mask = test_df["text"].astype(str).str.lower().str.contains(k, regex=False)
  sub = test_df[mask]
  print(f"Kemunculan di test_gold.jsonl: {len(sub)} baris aspek")
  if len(sub) > 0:
    print(sub["polarity"].value_counts())
    print("\nContoh kalimat ulasan:")
    for txt in sub["text"].head(3):
      print(f"  • {txt[:160]}...")


# Ganti kata sesuai kebutuhan saat demo
cek_kata("nyaman")
cek_kata("bersih")
cek_kata("kotor")