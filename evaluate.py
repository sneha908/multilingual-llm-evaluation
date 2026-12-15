"""Lexical evaluation of a bilingual response dataset."""
from collections import Counter
from pathlib import Path
import unicodedata
import pandas as pd

ROOT = Path(__file__).resolve().parent
REQUIRED = ["id", "language", "category", "prompt", "reference", "response"]

def normalize(value):
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    return " ".join("".join(" " if unicodedata.category(c).startswith("P") else c
                            for c in value).split())

def token_f1(reference, response):
    a, b = normalize(reference).split(), normalize(response).split()
    if not a or not b:
        return float(a == b)
    overlap = sum((Counter(a) & Counter(b)).values())
    return 2 * overlap / (len(a) + len(b))

def validate(df):
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    blank = df[REQUIRED].fillna("").astype(str).apply(lambda c: c.str.strip().eq("")).any(axis=1)
    duplicate = df["id"].duplicated(keep=False)
    unsupported = ~df["language"].isin(["en", "hi"])
    return pd.DataFrame({"blank_field": blank, "duplicate_id": duplicate,
                         "unsupported_language": unsupported}, index=df.index)

def evaluate(df):
    issues = validate(df)
    clean = df.loc[~issues.any(axis=1)].copy()
    clean["exact_match"] = [int(normalize(a) == normalize(b)) for a,b in zip(clean.reference, clean.response)]
    clean["token_f1"] = [token_f1(a,b) for a,b in zip(clean.reference, clean.response)]
    return clean, issues

def summarize(scored, by="language"):
    return scored.groupby(by).agg(records=("id","size"), accuracy=("exact_match","mean"),
                                   mean_f1=("token_f1","mean")).reset_index()

if __name__ == "__main__":
    df = pd.read_csv(ROOT / "data/evaluation.csv", dtype=str, keep_default_na=False)
    scored, issues = evaluate(df)
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    scored.to_csv(output / "scored.csv", index=False)
    issues.to_csv(output / "quality_flags.csv", index=False)
    summary = summarize(scored)
    summary.to_csv(output / "language_metrics.csv", index=False)
    print(summary.to_string(index=False))
    print("Flagged rows:", int(issues.any(axis=1).sum()))
