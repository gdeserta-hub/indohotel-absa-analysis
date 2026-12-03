import json
import os
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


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


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

train_df = flatten_aspect_rows(load_jsonl("train_silver.jsonl")).dropna(
    subset=["text", "aspect", "polarity"]
)
test_df = flatten_aspect_rows(load_jsonl("test_gold.jsonl")).dropna(
    subset=["text", "aspect", "polarity"]
)

# 1. Diagram Pie: Distribusi Polaritas Sentimen (Test Gold)
pol_counts = test_df["polarity"].value_counts()
plt.figure(figsize=(6, 6))
plt.pie(
    pol_counts.values,
    labels=pol_counts.index,
    autopct="%1.1f%%",
    startangle=140,
)
plt.title("Proporsi Polaritas Sentimen per Aspek (Test Gold)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "pie_polaritas.png"), dpi=300)
plt.close()

# 2. Diagram Pie: Komposisi Aspek Ulasan (Test Gold)
asp_counts = test_df["aspect"].value_counts()
plt.figure(figsize=(7, 7))
plt.pie(
    asp_counts.values,
    labels=asp_counts.index,
    autopct="%1.1f%%",
    startangle=140,
)
plt.title("Komposisi Aspek pada Ulasan Hotel (Test Gold)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "pie_aspek.png"), dpi=300)
plt.close()

# 3. Grafik Batang: Rasio Sentimen Negatif per Aspek
ct = pd.crosstab(test_df["aspect"], test_df["polarity"], normalize="index") * 100
ct_sorted = ct.sort_values("NEGATIF", ascending=True)
plt.figure(figsize=(8, 4.5))
plt.barh(ct_sorted.index, ct_sorted["NEGATIF"])
plt.xlabel("Persentase Sentimen NEGATIF (%)")
plt.title("Porsi Keluhan (Sentimen NEGATIF) per Aspek")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "bar_negatif_per_aspek.png"), dpi=300)
plt.close()

# 4. Unsupervised K-Means dengan stopword umum bahasa Indonesia & slang
indo_stopwords = {
    "yang",
    "yg",
    "dan",
    "di",
    "ke",
    "dari",
    "untuk",
    "pada",
    "dengan",
    "ini",
    "itu",
    "saya",
    "aku",
    "kami",
    "kita",
    "nya",
    "ga",
    "gak",
    "nggak",
    "tidak",
    "tak",
    "ada",
    "aja",
    "saja",
    "juga",
    "sudah",
    "udah",
    "bgt",
    "banget",
    "sangat",
    "sekali",
    "lebih",
    "kurang",
    "karena",
    "karna",
    "tapi",
    "tp",
    "jadi",
    "saat",
    "ketika",
    "bisa",
    "dapat",
    "oleh",
    "dalam",
    "atas",
    "bawah",
    "ke",
    "pun",
    "lah",
    "kah",
    "deh",
    "dong",
    "kok",
    "mah",
    "sih",
    "ya",
    "ye",
    "kan",
    "tau",
    "tahu",
    "bilang",
    "kasih",
    "beri",
    "pake",
    "pakai",
    "buat",
    " bikin",
    "kamar",
    "hotel",
}

neg_texts = (
    test_df[test_df["polarity"] == "NEGATIF"]["text"]
    .astype(str)
    .str.lower()
    .tolist()
)
vec_c = TfidfVectorizer(
    max_features=800, stop_words=list(indo_stopwords), token_pattern=r"[a-z]{3,}"
)
X_neg = vec_c.fit_transform(neg_texts)
km = KMeans(n_clusters=4, random_state=42, n_init=10)
clusters = km.fit_predict(X_neg)
terms = vec_c.get_feature_names_out()

print("=== KLASTER NEGATIF BERSIH (STOPWORDS DIHAPUS) ===")
for c in range(4):
  top_idx = km.cluster_centers_[c].argsort()[::-1][:8]
  top_words = [terms[i] for i in top_idx]
  print(f"Cluster {c} ({int((clusters == c).sum())} item): {', '.join(top_words)}")

print(f"\nGrafik tersimpan di folder: {OUT_DIR}")