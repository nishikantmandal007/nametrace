# Benchmark: original nametrace 0.1.1 (PyTorch) vs nametrace 0.3.0 (NumPy)

Run on 15 Oct 2026. Scripts are in `tools/benchmark/`.

## 1. Gender

### Test data

Gold labels come from the raw sources, using only clear-cut names (≥90% one gender):

- **India**: Indian electoral rolls (naampy). The record-weighted row weights each name by how many voters carry it.
- **Europe**: nam_dict strict M/F names, grouped by the country where the name is most frequent.
- **Other regions**: names-dataset, grouped by top origin country (immigration hubs such as the US, UK and UAE excluded).

Each first name is paired with a common surname from the same country (gender-marked forms like -ova or -dóttir excluded). Both systems see the same full-name strings. Up to 1,500 names per region and split.

### Unseen names (the fair comparison)

10% of all first names were held out of every source before building the new lexicon and training the new fallback model, so the new system has never seen these names.

The original model may have seen some of them in its own training data, which favours the original.

| Region | n | original | new | gain |
|---|---:|---:|---:|---:|
| Northern Europe | 664 | 0.0% | 85.5% | +85.5 |
| Western Europe | 621 | 0.0% | 90.2% | +90.2 |
| Southern Europe | 800 | 0.0% | 92.2% | +92.2 |
| Eastern Europe | 427 | 0.0% | 90.2% | +90.2 |
| India | 1500 | 0.0% | 89.8% | +89.8 |
| India (record-weighted) | — | 0.0% | 96.4% | +96.4 |
| South Asia (ex-India) | 1409 | 0.0% | 90.8% | +90.8 |
| South-east Asia | 1173 | 0.0% | 86.2% | +86.2 |
| East Asia | 1500 | 0.0% | 91.2% | +91.2 |
| Middle East & Central Asia | 1500 | 0.0% | 81.6% | +81.6 |
| Africa | 1500 | 0.0% | 82.9% | +82.9 |
| Latin America | 1500 | 0.0% | 92.5% | +92.5 |
| **ALL** | 12594 | 0.0% | 88.2% | +88.2 |

### Known names (what most real-world inputs look like)

These names are in the new lexicon. Because the lexicon is built from the same sources as the gold labels, this mainly shows how often the original model gets common names wrong.

| Region | n | original | new | gain |
|---|---:|---:|---:|---:|
| Northern Europe | 1500 | 0.0% | 96.7% | +96.7 |
| Western Europe | 1500 | 0.0% | 97.1% | +97.1 |
| Southern Europe | 1500 | 0.0% | 97.6% | +97.6 |
| Eastern Europe | 1500 | 0.0% | 96.7% | +96.7 |
| India | 1500 | 0.0% | 98.9% | +98.9 |
| India (record-weighted) | — | 0.0% | 99.4% | +99.4 |
| South Asia (ex-India) | 1500 | 0.0% | 97.9% | +97.9 |
| South-east Asia | 1500 | 0.0% | 99.9% | +99.9 |
| East Asia | 1500 | 0.0% | 99.3% | +99.3 |
| Middle East & Central Asia | 1500 | 0.0% | 97.7% | +97.7 |
| Africa | 1500 | 0.0% | 99.2% | +99.2 |
| Latin America | 1500 | 0.0% | 99.7% | +99.7 |
| **ALL** | 16500 | 0.0% | 98.2% | +98.2 |

### Chinese names (Chinese Names Corpus, 10% held out, 20k names)

Balanced accuracy is used because the corpus is 64% male.

| Input | original (balanced) | new (balanced) |
|---|---:|---:|
| Characters, e.g. 王芳 | 50.0% | **99.7%** |
| Characters, given name never seen in training (per-character model) | — | **98.2%** |
| Pinyin, e.g. "Fang Wang" | 54.6% | **86.7%** |

The original's character model has no Chinese characters in its vocabulary, so it falls back to calling everyone male.

## 2. Human-name detection

"Non-humans accepted" is the share of companies, pages and usernames wrongly called a person. "People found" is the share of real names correctly called a person.

| Test set | n | original accuracy | new accuracy | original: non-humans accepted | new: non-humans accepted | original: people found | new: people found |
|---|---:|---:|---:|---:|---:|---:|---:|
| hand-written (152) | 152 | 62.5% | **97.4%** | 74.7% | **4.0%** | 98.7% | 98.7% |
| synthetic worldwide (held-out) | 7957 | 65.2% | **99.3%** | 66.4% | **0.3%** | 97.2% | 98.9% |
| Wikipedia organisation names (held-out) | 4000 | 22.9% | **95.5%** | 77.1% | **4.5%** | — | — |
| ele-sage person/company (held-out) | 4043 | 55.4% | **97.7%** | 78.3% | **2.4%** | 97.7% | 97.8% |

- **Company register:** ele-sage person/company test split (Québec business register and person names).
- **Wikipedia organisations:** spans from nbroad/company_names, test split, never used in training.
- **Synthetic:** a 10% hold-out of the generated training data.
- **Hand-written set:** written before the model, but I looked at its errors while choosing training-data types (surname + business word, real organisation names). Treat it as a sanity check rather than an independent test.

Remaining errors in the hand-written set: Tupac Shakur, Real Madrid, Coca Cola, El País.

## Footprint

| | original | new |
|---|---|---|
| Runtime deps | torch, nameparser | numpy, anyascii |
| Package data | 4.9 MB .pth + 1 MB name list | 13.4 MB (.npz lexicons + models) |
| Peak RAM | ~400 MB+ with torch | ~80 MB for gender/human detection; ~250 MB during big origin batches |
| Speed | ~3 ms/name | gender ~0.07 ms, human detection ~0.1 ms; full `predict()` ~2.5 ms (origin BiLSTM) |
