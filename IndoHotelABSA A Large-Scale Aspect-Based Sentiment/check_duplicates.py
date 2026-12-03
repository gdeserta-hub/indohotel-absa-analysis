import json
import os
import pandas as pd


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
        "corpus_review_id": r.get("corpus_review_id"),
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


files_to_check = [
    "train_silver.jsonl",
    "val_gold.jsonl",
    "test_gold.jsonl",
    "gold_final.jsonl",
    "dataset_merged.jsonl",
]

for fname in files_to_check:
  full_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)
  if not os.path.exists(full_path):
    continue

  raw_rows = load_jsonl(fname)
  df_raw = pd.DataFrame(raw_rows)
  total_raw = len(df_raw)

  print(f"\n================ {fname} (Total baris: {total_raw}) ================")

  if "review_id" in df_raw.columns:
    dup_rid = int(df_raw.duplicated(subset=["review_id"]).sum())
    print(f"- Duplikat review_id         : {dup_rid}")

  if "corpus_review_id" in df_raw.columns:
    dup_crid = int(
        df_raw["corpus_review_id"]
        .dropna()
        .duplicated()
        .sum()
    )
    print(f"- Duplikat corpus_review_id  : {dup_crid}")

  if "text" in df_raw.columns:
    norm_text = (
        df_raw["text"]
        .astype(str)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    dup_text = int(norm_text.duplicated().sum())
    print(f"- Duplikat teks ulasan (norm) : {dup_text}")

  if "labels" in df_raw.columns:
    df_flat = flatten_aspect_rows(raw_rows)
    if not df_flat.empty:
      dup_aspect_pair = int(
          df_flat.duplicated(subset=["review_id", "aspect"]).sum()
      )
      dup_text_aspect = int(
          df_flat.duplicated(subset=["text", "aspect"]).sum()
      )
      print(
          f"- Duplikat (review_id, aspect): {dup_aspect_pair} dari"
          f" {len(df_flat)} baris aspek"
      )
      print(
          f"- Duplikat (text, aspect)     : {dup_text_aspect} dari"
          f" {len(df_flat)} baris aspek"
      )