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

## Limitations
Exact match and token F1 are lexical proxies, not measures of factuality, safety or semantic equivalence. Hindi inflection and punctuation may affect scores. Use bilingual human reviewers and larger representative samples before making production decisions. No commercial model performance or employment claims are made.

## Stack
Python, pandas, Streamlit, unittest.
