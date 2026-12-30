# NameTrace (lite, v0.3.0)

`NameTrace` identifies "real" human names and predicts the **gender** and **geographic origin** of a name.

This version is a **PyTorch-free rewrite** of [parobo/nametrace](https://github.com/parobo/nametrace) with a new worldwide gender engine:

| | original 0.1.1 | this version 0.3.0 |
|---|---|---|
| Runtime dependencies | torch (~800 MB) + nameparser | **numpy + anyascii** |
| Installed size | ~6 MB package + torch | **~14 MB total** |
| Gender accuracy, known names (16.5k test names, 12 regions) | 80.0% | **98.3%** |
| Gender accuracy, unseen names (12.6k held-out names) | 78.2% | **88.2%** |
| India (electoral-roll names, held-out, record-weighted) | 76.2% | **96.4%** |
| Chinese names, held-out (balanced accuracy): characters / pinyin | 50% / 55% | **99.7% / 86.7%** |
| Human detection: companies/orgs wrongly accepted as people | 77–78% | **2–5%** |
| Gender speed | ~3 ms / name | **~0.07 ms / name** (`predict_gender`) |
| Scripts | Latin only | Latin, Devanagari & other Indic, Cyrillic, Arabic, Greek, Hebrew, Chinese (Simplified + Traditional), Hangul, Kana |

Full per-region results: [BENCHMARK.md](BENCHMARK.md).

> Rewritten Oct–Nov 2026 by Nishi Kant Mandal as a fork of [parobo/nametrace](https://github.com/parobo/nametrace) (GPL-3.0). Benchmarks in [BENCHMARK.md](BENCHMARK.md).

## Installation

```bash
pip install git+https://github.com/nishikantmandal007/nametrace.git   # needs only numpy and anyascii
```

## Quick start

```python
from nametrace import NameTracer

nt = NameTracer()

nt.predict("Priya Sharma")
# {'is_human': True, 'gender': 'female', 'subregion': 'Southern Asia',
#  'gender_source': 'lexicon',
#  'confidence': {'human': 1.0, 'gender': 0.98, 'subregion': 0.65}}

# Fast gender-only call (no human check, no origin model)
nt.predict_gender("Nguyen Thi Lan")
# {'gender': 'female', 'p_female': 0.99, 'confidence': 0.99, 'source': 'lexicon+rule',
#  'given_names': ['lan'], 'surname': 'nguyen'}

# Country-dependent names: pass an ISO-2 hint, or let the surname decide
nt.predict_gender("Andrea", country="IT")   # male
nt.predict_gender("Andrea", country="US")   # female
nt.predict_gender("Nikita Sharma")          # female (Indian surname)
nt.predict_gender("Nikita Petrov")          # male   (Russian surname)

# Batches, top-k and per-name country hints work as before
nt.predict(["Maria Garcia", "user123", "Ahmed Hassan"], batch_size=256)
nt.predict("John Smith", topk=3)
nt.predict(["Andrea Bianchi", "Kim Jensen"], country=["IT", "DK"])
```

The output keys are the same as the original package, plus `gender_source`, which says where the gender came from: `lexicon`, `title`, `rule`, `model`, `model+bilstm` or `bilstm`.

## How gender is decided

1. **Parsing.** Handles titles (Mr/Mrs/Ms, Smt/Shri/Kumari/Thirumathi, Herr/Frau, Señor/Señora, Mme…), initials ("K. Ramesh") and relation markers ("Ramesh S/O Suresh"). It also handles "Last, First" and surname-first orders (Chinese, Korean, Vietnamese, Hungarian) and transliterates non-Latin scripts.
2. **Lexicon lookup** over **~700k first names** from 105+ countries. Names whose gender depends on the country, such as Andrea (IT male / US female), Nikita (IN female / RU male), Jean, Kim, Simone, Kiran and Sasha, are resolved with a country context. That context comes from your hint, else from the surname's origin (466k-surname table), else from the origin model.
3. **Rules**:
   - **Indian**: Kaur, Devi, Kumari, Bai, Begum, Khatun, Bano; Gujarati -ben/-bhai; Telugu compounds ("Venkata Lakshmi", "Sai Pallavi").
   - **Slavic/Baltic/Greek/Icelandic surname forms** (-ova/-ov, -ska/-ski, -aitė, -ou/-os, -dóttir). These only apply when the counterpart surname exists and has the right origin, so Medina, Martin and Santos are left alone.
   - **Other particles**: Malay/Arabic bin/binti, Vietnamese Thị/Văn.
4. **Unknown names** go to a hashed character n-gram model (0.5 MB, trained on 546k names). It is blended 70/30 with the original full-name BiLSTM, which helped on held-out names.

All evidence is combined in log-odds space, and `confidence` reflects real ambiguity. For example, "Andrea" with no context comes out near 0.5.

## Human-name detection

`is_human` comes from a classifier that reads the whole string, not just the first word. It weighs:

- how strong each word is as a first name or surname (~700k / 466k-name lexicons) against how common it is as an ordinary word (word-frequency data for 31 languages)
- company endings (Inc, Ltd, Pvt, GmbH…), digits, underscores, @/#, web addresses and casing
- which words appear in which position, so "Sharma" + "Traders" reads as a business but "Sharma" + "Priya" as a person

It was trained on about 1.1M examples:

- **People:** worldwide synthetic names (105 countries, Indian electoral-roll names, Chinese names in characters and pinyin, with titles, initials, "Last, First" and lowercase variants) plus real person names
- **Non-people:** real company and organisation names, plus generated brand pages, phrases, usernames and websites

| Held-out test | original: non-humans accepted | new: non-humans accepted | original: people found | new: people found |
|---|---:|---:|---:|---:|
| Company register (ele-sage, 4k) | 78.3% | **2.4%** | 97.7% | 97.8% |
| Wikipedia organisation names (4k) | 77.1% | **4.5%** | — | — |
| Worldwide synthetic names vs pages/usernames (8k) | 66.4% | **0.3%** | 97.2% | 98.9% |
| Hand-written mixed set (152) | 74.7% | **4.0%** | 98.7% | 98.7% |

Still hard: famous brands made of name-like words ("Real Madrid", "Coca Cola"). Very rare one-word names may also be rejected.

## Chinese names

Built from the Chinese Names Corpus (~1.05M labelled names):

- **Characters:** handles 1- and 2-character surnames (欧阳), Simplified and Traditional forms, full given-name statistics, and a per-character fallback (98.2% balanced accuracy on given names not seen in training).
- **Pinyin:** romanised names such as "Wang Fang" and "Li Jianguo" use pinyin statistics (86–87% balanced; pinyin loses the tones that distinguish 芳 from 方).

## What did not change

**Origin (subregion)** comes from the original BiLSTM, run in NumPy with identical predictions (max probability difference ~3e-4 from float16 weight storage). Its training data is not public, so it was ported rather than retrained.

## Rebuilding the data and models

Build-time only (`pip install .[build]`):

```bash
# 1. lexicons (sources below)
python tools/build_lexicon.py --names-dataset <names_dataset/v3> --nam-dict nam_dict.txt \
    --naampy naampy_v2_1k_global_binary.parquet --extra-first-names first_names.txt \
    --out nametrace/data
python tools/build_chinese.py <Chinese-Names-Corpus> nametrace/data/chinese.npz
python tools/build_words.py nametrace/data/words.npz
# 2. fallback gender model
python tools/train_ngram.py nametrace/data/first_names.npz nametrace/models/gender_ngram.npz
# 3. human-name detector
python tools/train_human.py --names-dataset <names_dataset/v3> --naampy <parquet> \
    --cn-corpus <Chinese-Names-Corpus> --pc-dir <ele-sage csv dir> --orgs orgs_train.txt \
    --out nametrace/models/human_lr.npz
# 4. (only if you have new torch checkpoints) convert the origin BiLSTM
python tools/convert_torch_weights.py
```

`tools/benchmark/` contains the benchmark script used for BENCHMARK.md.

## Data sources and credits

- **names-dataset v3** (Philippe Rémy, Apache-2.0): first and last names with gender and country statistics for 105 countries.
- **nam_dict.txt** by Jörg Michael via [gender_guesser](https://github.com/lead-ratings/gender-guesser) (GFDL): per-country gender codes, especially Europe.
- **naampy v0.11** lookup table (CC0, Harvard Dataverse doi:10.7910/DVN/WZGJBM): Indian electoral rolls from 31 states, 40.6k first names with ≥1,000 records each.
- **Chinese Names Corpus** (wainshine, Apache-2.0): ~1.05M Chinese names with gender and a 1,074-surname list.
- **wordfreq** (Robyn Speer, Apache-2.0 code; CC-BY-SA data): word frequencies in 31 languages.
- **ele-sage/person-company-names-classification** (MIT) and **nbroad/company_names** (Wikipedia organisation spans): training and testing for human detection only; not shipped.
- Original nametrace models, name list and code by Paul Bose (GPL-3.0); [name2nat](https://github.com/Kyubyong/name2nat/) and Gender By Name (Kaggle), as credited in the original.

## Responsible use

Name-based gender inference estimates **population-level patterns**. It does not identify any individual's gender, and it cannot represent non-binary people. Use it for aggregate research, not for decisions about individuals.

## License

GNU GPL v3 (see LICENSE), as the original.
