# Evaluation methodology

1. Collect prompts, reference answers and candidate responses with unique IDs.
2. Validate required fields and supported language tags (en, hi). Exclude all flagged rows from scoring and retain a quality audit.
3. Normalize Unicode, case, punctuation and whitespace.
4. Compute exact match (binary) and multiset token F1 (twice shared token count divided by total token count).
5. Aggregate means by language and category. Report sample sizes alongside results.
6. Inspect mismatches with bilingual reviewers. Equivalent answers such as पानी and जल may receive zero lexical credit.

## Future work
Add independent human ratings for factuality, instruction adherence, fluency and safety; double-annotate a subset and measure agreement; benchmark actual model responses with documented model versions and settings. The supplied sample is not a representative test set.
