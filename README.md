# Multilingual LLM Evaluation & Data Quality Analysis

Independent portfolio project demonstrating bilingual AI response evaluation and data-quality monitoring in English and Hindi. Not affiliated with any employer.

## Scope
- Validate response records for missing values, duplicate IDs and unsupported languages.
- Calculate normalized exact-match accuracy and token F1 against reference answers.
- Compare results by language and task category.
- Explore results in an interactive Streamlit dashboard and export CSV metrics.

## Run locally
```bash
python -m pip install -r requirements.txt
python evaluate.py
streamlit run app.py
python -m unittest discover -s tests
```

## Dataset
The included CSV is a small, manually authored synthetic demonstration with deliberately correct and incorrect candidate responses. It contains no confidential or personal information. Replace it with independently collected model outputs for real benchmarking.

## Verified sample evaluation results

The Python evaluation pipeline was executed on the 100-record synthetic dataset (50 English, 50 Hindi). The tested evaluation script, dataset and test files matched the GitHub blob hashes.

| Language | Records | Exact match | Mean token F1 |
|---|---:|---:|---:|
| English | 50 | 76% | 77% |
| Hindi | 50 | 76% | 76% |
| Overall | 100 | 76% | 76.5% |

All 100 records passed structural validation (no blank required fields, duplicate IDs or unsupported language tags). All three unit tests passed. CSV reports were generated successfully. The Streamlit dashboard was not runtime-tested because the runtime lacked Streamlit.

These scores reflect deliberately constructed sample responses, not measured performance of a real LLM.

## Limitations
Exact match and token F1 are lexical proxies, not measures of factuality, safety or semantic equivalence. Hindi inflection and punctuation may affect scores. Use bilingual human reviewers and larger representative samples before making production decisions. No commercial model performance or employment claims are made.

## Stack
Python, pandas, Streamlit, unittest.
