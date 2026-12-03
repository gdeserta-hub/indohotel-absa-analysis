# IndoHotelABSA

A large-scale benchmark for **aspect-based sentiment analysis (ABSA)** of
**Indonesian hotel reviews**, built for hospitality customer relationship
management (CRM).

- **14,988** unique, deduplicated Indonesian reviews from **3,075 establishments**
  in **55 cities** across all six major regions of Indonesia, collected on
  **10 July 2026** through the official Google Places API.
- **7** CRM-meaningful aspect categories, three-way polarity.
- Two annotation tiers, and the distinction matters:
  - **silver**, 2,480 released training records, **LLM-drafted and unverified**,
  - **gold**, a **500-review** set checked and corrected independently by
    **3 annotators** and adjudicated by majority vote
    (Fleiss' κ = **0.894**, with 1,506 gold aspect annotations).
- **Human verification was applied to the 500 gold reviews only.** Every record
  carries `gold` and `verified` flags so the tiers can never be confused.
- **All benchmark evaluations must use gold labels only.**

If you use this resource, please cite the companion article (see
[Citation](#citation)).

> **Version 2** (August 2026). Changes from v1: an in-text PII scrubbing pass was
> applied to all text. The per-annotator label files, the adjudication record, the
> gold subset identifiers, and the 20 excluded records were added. The licence is
> now stated per component (see [Licence](#licence)), documentation was corrected
> so that "human-verified" refers only to the gold subset.

---

## Files

| File | Description | Records |
|------|-------------|---------|
| `dataset_merged.jsonl` | Full unlabelled corpus | 14,988 |
| `train_silver.jsonl` | Silver (LLM-drafted, **unverified**) training labels | 2,480 |
| `val_gold.jsonl` | Gold (human-verified) validation labels | 100 |
| `test_gold.jsonl` | Gold (human-verified) test labels | 400 |
| `gold_final.jsonl` | Full adjudicated gold set (= validation ∪ test) | 500 |
| `excluded_empty_labels.jsonl` | Sampled reviews the model left with an empty aspect set | 20 |
| `annotator_1_verified.jsonl` | Annotator 1's raw, unadjudicated gold labels | 500 |
| `annotator_2_verified.jsonl` | Annotator 2's raw, unadjudicated gold labels | 500 |
| `annotator_3_verified.jsonl` | Annotator 3's raw, unadjudicated gold labels | 500 |
| `adjudication_record.jsonl` | Per-cell votes, adjudicated label, disagreement flags | 3,500 cells |
| `annotation_prefilled_gold500.jsonl` | The LLM draft shown to the annotators | 500 |
| `gold_subset_ids.txt` | Identifiers of the 500 gold reviews | 500 |
| `sample_to_corpus_ids.tsv` | Maps labelled `review_id` to corpus `review_id` | 3,000 |
| `annotator_1_blind.jsonl` | Annotator 1's blinded re-annotation (no draft shown) | 100 |
| `annotator_2_blind.jsonl` | Annotator 2's blinded re-annotation | 100 |
| `annotator_3_blind.jsonl` | Annotator 3's blinded re-annotation | 100 |
| `blind_subset_ids.txt` | Identifiers of the blinded sub-sample | 100 |
| `blind_kappa_report.md` | Blinded vs verification comparison, full result | n/a |
| `annotation_guidelines.md` | Aspect schema, decision rules, verbatim LLM prompt | n/a |
| `datasheet.md` | Datasheet for Datasets (provenance, uses, limits) | n/a |
| `LICENSE_DATA.md` | Licence split, attribution, takedown procedure | n/a |
| `verify_release.py` | Recomputes every count and overlap claimed in the article | n/a |
| `scrub_pii.py` | The deterministic in-text PII scrubbing pass | n/a |
| `remove_records.py` | Applies a takedown request consistently across all files | n/a |
| `compute_blind_kappa.py` | Reproduces the blinded-round comparison | n/a |
| `make_corpus_figures.py` | Regenerates the corpus figures | n/a |
| `requirements.txt` | Python version and pinned dependencies | n/a |

All data files are UTF-8 **JSON Lines** (one JSON object per line).

### Check the release yourself

```
python verify_release.py
```

It reproduces the inclusion/overlap table, the record counts, the polarity
distributions, and the adjudication statistics reported in the data article, and
exits non-zero if any claim fails.

---

## Record schema

**Unlabelled corpus** (`dataset_merged.jsonl`):

```json
{"review_id": 1444, "hotel": "<hotel name>", "city": "Denpasar",
 "rating": 5, "text": "<review text>", "source": "google_places"}
```

**Labelled sets** (`train_silver`, `val_gold`, `test_gold`, `gold_final`):

```json
{"review_id": 1444, "hotel": "<hotel name>", "city": "Denpasar", "rating": 5,
 "text": "<review text>",
 "labels": [{"aspect": "Pelayanan", "polarity": "POSITIF"},
            {"aspect": "Kebersihan", "polarity": "NEGATIF"}],
 "verified": true, "gold": true}
```

| Field | Type | Meaning |
|-------|------|---------|
| `review_id` | int | Review identifier **within this file family** (see the warning below) |
| `corpus_review_id` | int | The same review's identifier in `dataset_merged.jsonl`, **use this to join** |
| `hotel` | string | Hotel name |
| `city` | string | City |
| `rating` | int | Star rating (1–5) |
| `text` | string | Review text, verbatim (informal spelling preserved), with PII placeholders substituted |
| `source` | string | Collection source (`google_places`), corpus file only |
| `labels` | list | List of `{aspect, polarity}` pairs for **mentioned** aspects |
| `llm_prefilled` | bool | Silver file: label originated from an LLM draft |
| `verified` | bool | **true only for the 500 gold reviews** |
| `gold` | bool | **true only for the 500 gold reviews** |
| `pii_scrubbed` | bool | Present when the scrubbing pass modified this record's text |

> **Two identifier spaces, read this before joining files.** The annotation sample
> was renumbered 1..3000 when it was drawn, so `review_id` 1444 in
> `dataset_merged.jsonl` and `review_id` 1444 in `test_gold.jsonl` are **different
> reviews**. Join the labelled files to the corpus on `corpus_review_id`, never on
> `review_id`. The full correspondence is released as `sample_to_corpus_ids.tsv`
> (3,000 rows), and `verify_release.py` checks that every link resolves to a corpus
> record with identical text.

An aspect **not** present in `labels` is treated as **N/A** (not mentioned) for
that review. Reviews therefore encode a vector of seven categorical labels drawn
from {N/A, POSITIF, NEGATIF, NETRAL}.

---

## Aspect inventory (7 categories)

Aspect names are stored in Indonesian, English equivalents used in the article:

| Indonesian (in data) | English (in article) |
|----------------------|----------------------|
| Lokasi | Location |
| Kebersihan | Cleanliness |
| Pelayanan | Service/Staff |
| Kamar & Fasilitas | Room & Facilities |
| Harga | Price/Value |
| Makanan & Minuman | Food & Beverage |
| Fasilitas Pendukung | Public Facilities |

**Polarity set:** `POSITIF`, `NEGATIF`, `NETRAL` (positive / negative / neutral).

See `annotation_guidelines.md` for the scope of each aspect and the decision rules.

---

## Splits, inclusion, and overlap

| Split | File | Records | Labels |
|-------|------|---------|--------|
| Train | `train_silver.jsonl` | 2,480 | silver (LLM-drafted, unverified) |
| Validation | `val_gold.jsonl` | 100 | gold (human-verified) |
| Test | `test_gold.jsonl` | 400 | gold (human-verified) |

How the 3,000-review annotation sample maps onto the released files:

```
annotation sample                3,000
├── gold subset                    500   -> gold_final.jsonl
│   ├── validation                 100   -> val_gold.jsonl
│   └── test                       400   -> test_gold.jsonl
└── silver pool                  2,500
    ├── released                 2,480   -> train_silver.jsonl
    └── empty aspect set            20   -> excluded_empty_labels.jsonl
```

`gold_final.jsonl` is **exactly** the union of `val_gold.jsonl` and
`test_gold.jsonl`, provided only as a convenience file. **Do not train on
`gold_final.jsonl` if you evaluate on `test_gold.jsonl`.** `train_silver.jsonl`
shares no `review_id` with any gold file.

The 20 excluded reviews received a well-formed but **empty** label set from the
model: they mention none of the seven schema aspects (generic one-line reactions,
bare establishment names, booking-contact solicitations, off-topic or
non-Indonesian text). They carry no supervision signal and were therefore left out
of the training file. They are released so that the arithmetic
2,480 + 100 + 400 + 20 = 3,000 is verifiable from the files alone.

---

## Collection and privacy

Reviews were retrieved on **10 July 2026** through the **Google Places API**,
using Text Search for establishment discovery and Place Details
(`fields=name,review`) for reviews. Both were called with `language=id`, and
Place Details additionally with `reviews_no_translations=true`. No scraping was used. Each city
was queried with eight complementary Indonesian search expressions. Establishments
were merged and de-duplicated by place identifier at collection time, and capped at
60 per city.

**Filtering was deterministic and threshold-free**, with no fuzzy or
embedding-based matching. Whitespace was normalised. Reviews shorter than 20 or longer than 2,000
characters were dropped (169 removed). A deduplication key was formed by
lower-casing the normalised text and truncating to its first 200 characters, and
the first review per distinct key was kept (148 removed). 15,305 raw reviews →
**14,988** unique.

**Anonymisation happened at two levels.**

1. *At collection.* Reviewer name, profile and photo URLs, author attribution, and
   timestamp were **never requested and never stored**. Place identifiers were used
   transiently for de-duplication only. Only text, rating, hotel name, and city
   were written to disk.
2. *In the text itself.* `scrub_pii.py` replaced telephone numbers, e-mail
   addresses, and URLs with `[PHONE]`, `[EMAIL]`, `[URL]`, including
   homoglyph-obfuscated contact numbers used in listing-owner spam. It affected 111
   of 14,988 corpus records (0.74%): 109 phone numbers, 2 URLs, no e-mail
   addresses.

**Person names in the review body were deliberately left in place.** Indonesian NER
over informal, code-mixed review text has a high false-positive rate on hotel,
place, and brand names, and destructive substitution would damage the aspect-bearing
spans this dataset exists to support. Names occurring here are overwhelmingly staff
first names used in praise. See the takedown procedure in `LICENSE_DATA.md`.

## Note on LLM assistance

A large language model (Google Gemini, Flash family) produced draft (**silver**)
annotations for all 3,000 sampled reviews on 16 July 2026, zero-shot, with the
prompt reproduced verbatim in `annotation_guidelines.md`.

**Human verification was applied to the 500-review gold subset only.** Those 500
reviews were checked and corrected by three annotators and adjudicated by per-cell
majority vote (3,500 cells. 3,170 unanimous, 90.6%, no three-way ties. 275 cells,
7.9%, corrected from the draft). The remaining 2,480 released silver records are
**unverified model output**.

Annotators were **not blinded**: each aspect row was pre-set to the LLM draft and
the task was to confirm or correct it. The raw per-annotator files and the
adjudication record are released so this can be checked independently.

### What the blinded re-annotation found

Because that design affects how the agreement figures should be read, we measured
its effect. A random 100-review sub-sample was re-annotated by the same three
annotators with every label cleared and no model output shown.

| Condition | Fleiss' κ | Unanimous |
|---|---:|---:|
| Blinded (labels cleared) | **0.975** | 97.7% |
| Verification (draft visible) | 0.908 | 91.9% |

Agreement is **higher** without the draft, so the reported κ is not an artefact of
three annotators accepting one shared suggestion.

The cost falls elsewhere. The blinded labels differ from the adjudicated gold in
133 of 697 cells (19.1%), and the divergence is directional: the blinded round marks
378 aspect mentions against 303 in the gold (**+24.8%**), and 65% of the differing
cells are aspects the gold left unmarked, 60 of those 87 being negative.

**Practical consequence for users.** Treat the gold aspect inventory as
conservative, especially for negative mentions. A model predicting an aspect the
gold does not record may be right rather than wrong, and recall measured against
this gold is likely understated. Polarity assignment on detected aspects is the more
dependable part of the resource. The silver tier inherits this more strongly, having
had no human pass at all.

Caveat: the same annotators had seen these reviews three weeks earlier, so recall of
the first session cannot be excluded, though it would pull the blinded labels
*towards* the gold, whereas the observed divergence is away from it.

See `blind_kappa_report.md` for the full result, including the checks confirming
the three annotators worked independently.

---

## Licence

**The licence is split by component, read `LICENSE_DATA.md` before reuse.**

- **Annotations, schema, guidelines, splits, datasheet, statistics, and all code:**
  CC BY 4.0.
- **Review text and hotel names:** third-party, user-generated content served
  through Google Places. Copyright remains with the individual review authors, the
  dataset authors do **not** relicense it. Redistributed for non-commercial
  academic research only, with attribution to Google Maps and to the review
  authors. You remain bound by the source platform's terms.

A takedown procedure is documented in `LICENSE_DATA.md`, requests are actioned
within 30 days.

## Citation

> X. Sika, E. Sediyono, I. Sembiring, T. Wahyono, E. A. Winanto. "IndoHotelABSA:
> An Explainable Aspect-Based Sentiment Analysis Framework and Benchmark Dataset for
> Indonesian Hotel Reviews in Hospitality CRM," *Natural Language Processing
> Journal*, 2026. DOI: (to be added on acceptance).

Please also cite the data article in *Data in Brief* describing this release.

Dataset DOI (Mendeley Data): 10.17632/9vhzg5wkf9.1
