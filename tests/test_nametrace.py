"""Smoke tests: run with `python -m pytest tests` (or `python tests/test_nametrace.py`)."""
import sys

from nametrace import NameTracer

nt = NameTracer()

CASES = [
    # (name, expected gender, country hint)
    ("John Smith", "male", None),
    ("Priya Sharma", "female", None),
    ("Nikita Sharma", "female", None),       # India: female
    ("Nikita Petrov", "male", None),         # Russia: male
    ("Andrea Rossi", "male", None),          # Italy: male
    ("Andrea", "female", "US"),             # US: female
    ("Gurpreet Kaur", "female", None),
    ("Gurpreet Singh", "male", None),
    ("Hetalben Patel", "female", None),
    ("Smt. Sunita Devi", "female", None),
    ("K. Ramesh", "male", None),
    ("Sai Pallavi", "female", None),
    ("Md Rafiqul Islam", "male", None),
    ("Nguyen Thi Lan", "female", None),
    ("Nguyen Van An", "male", None),
    ("Anna Ivanova", "female", None),
    ("Sasha Petrov", "male", None),
    ("Sigrid Jónsdóttir", "female", None),
    ("Dimitra Papadopoulou", "female", None),
    ("Nur Aisyah binti Ahmad", "female", None),
    ("Chiamaka Okafor", "female", None),
    ("Hiroshi Tanaka", "male", None),
    ("Наталья Иванова", "female", None),     # Cyrillic
    ("प्रिया शर्मा", "female", None),          # Devanagari
    ("Mrs. Alex Taylor", "female", None),
    ("王芳", "female", None),                # Simplified Chinese
    ("陳偉", "male", None),                  # Traditional Chinese
    ("欧阳娜娜", "female", None),             # two-character surname
    ("Wang Fang", "female", None),          # pinyin
    ("Li Jianguo", "male", None),
]


def test_gender_cases():
    bad = []
    for name, want, cc in CASES:
        got = nt.predict_gender(name, country=cc)["gender"]
        if got != want:
            bad.append((name, want, got))
    assert not bad, bad


def test_api_shape_and_non_human():
    r = nt.predict("John Smith")
    assert r["is_human"] and r["gender"] == "male" and r["subregion"]
    assert set(r["confidence"]) == {"human", "gender", "subregion"}
    rs = nt.predict(["Maria Garcia", "user123", "Ahmed Hassan"], batch_size=2)
    assert [x["is_human"] for x in rs] == [True, False, True]
    top = nt.predict("John Smith", topk=3)
    assert len(top["subregion"]) == 3 and top["gender"][0][0] == "male"


def test_human_detection():
    for s in ["Pizza Hut", "Tech News", "Sharma Traders", "Reliance Industries Ltd",
              "user123", "@elonmusk", "www.example.com", "Breaking News"]:
        assert not nt.predict(s)["is_human"], s
    for s in ["Priya Sharma", "K. Ramesh", "王芳", "Наталья Иванова", "Grace Lee", "Kofi Mensah"]:
        assert nt.predict(s)["is_human"], s


def test_no_torch():
    assert "torch" not in sys.modules


if __name__ == "__main__":
    test_gender_cases()
    test_api_shape_and_non_human()
    test_human_detection()
    test_no_torch()
    print("all tests passed")
