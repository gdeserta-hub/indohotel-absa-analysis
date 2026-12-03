from collections import Counter
import json
import os


def load_jsonl(filename):
  path = os.path.join(os.getcwd(), filename)
  data = []
  with open(path, "r", encoding="utf-8") as f:
    for line in f:
      if line.strip():
        data.append(json.loads(line))
  return data


files_to_check = [
    "train_silver.jsonl",
    "val_gold.jsonl",
    "test_gold.jsonl",
    "gold_final.jsonl",
    "dataset_merged.jsonl",
]

for fname in files_to_check:
  rows = load_jsonl(fname)
  print(f"{fname}: {len(rows)} baris")

print("\n--- Contoh 1 Record dari val_gold.jsonl ---")
val_data = load_jsonl("val_gold.jsonl")
print(json.dumps(val_data[0], indent=2, ensure_ascii=False))

aspect_polarity = Counter()
for row in val_data:
  for key, val in row.items():
    if isinstance(val, list):
      for item in val:
        if isinstance(item, dict):
          asp = (
              item.get("aspect")
              or item.get("category")
              or item.get("aspect_category")
          )
          pol = (
              item.get("polarity")
              or item.get("sentiment")
              or item.get("label")
          )
          if asp or pol:
            aspect_polarity[(asp, pol)] += 1
    elif isinstance(val, dict):
      for k, v in val.items():
        if isinstance(v, str) and v.lower() in {
            "positive",
            "negative",
            "neutral",
        }:
          aspect_polarity[(k, v.lower())] += 1

if aspect_polarity:
  print("\n--- Ringkasan Aspek & Polaritas (val_gold.jsonl) ---")
  for (asp, pol), count in aspect_polarity.most_common():
    print(f"  {asp} | {pol}: {count}")