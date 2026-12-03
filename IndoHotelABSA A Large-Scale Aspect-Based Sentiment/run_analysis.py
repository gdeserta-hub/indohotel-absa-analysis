import json
import os
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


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

print("=== 1. DISTRIBUSI SENTIMEN (TEST GOLD) ===")
print(test_df["polarity"].value_counts())
print("\n=== DISTRIBUSI ASPEK (TEST GOLD) ===")
print(test_df["aspect"].value_counts())

train_input = (
    train_df["aspect"].astype(str) + " : " + train_df["text"].astype(str)
)
test_input = test_df["aspect"].astype(str) + " : " + test_df["text"].astype(str)

vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train = vectorizer.fit_transform(train_input)
X_test = vectorizer.transform(test_input)

clf = LogisticRegression(max_iter=1000, class_weight="balanced")
clf.fit(X_train, train_df["polarity"])
preds = clf.predict(X_test)

print("\n=== 2. HASIL SUPERVISED (LOGISTIC REGRESSION) ===")
print("Accuracy:", round(accuracy_score(test_df["polarity"], preds), 4))
print(classification_report(test_df["polarity"], preds, digits=4))

neg_texts = (
    test_df[test_df["polarity"] == "NEGATIF"]["text"].astype(str).tolist()
)
if len(neg_texts) >= 4:
    vec_cluster = TfidfVectorizer(max_features=1000)
    X_neg = vec_cluster.fit_transform(neg_texts)

    k = 4
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    clusters = km.fit_predict(X_neg)

    terms = vec_cluster.get_feature_names_out()
    print("\n=== 3. HASIL UNSUPERVISED (K-MEANS PADA SENTIMEN NEGATIF) ===")
    for c in range(k):
        center = km.cluster_centers_[c]
        top_idx = center.argsort()[::-1][:8]
        top_words = [terms[i] for i in top_idx]
        count_c = int((clusters == c).sum())
        print(f"Cluster {c} ({count_c} item): {', '.join(top_words)}")
