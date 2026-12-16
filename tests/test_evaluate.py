import unittest
import pandas as pd
from evaluate import normalize, token_f1, evaluate, summarize

class EvaluationTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalize("  New Delhi! "), "new delhi")
        self.assertEqual(normalize("नई दिल्ली।"), "नई दिल्ली")

    def test_token_f1(self):
        self.assertEqual(token_f1("hello world", "hello world"), 1)
        self.assertEqual(token_f1("hello", "bye"), 0)
        self.assertAlmostEqual(token_f1("thank you", "thank"), 2/3)

    def test_validation(self):
        data = pd.DataFrame([
            ["1","en","math","2+2","4","4"],
            ["2","hi","math","2+2","4",""],
            ["3","fr","math","2+2","4","4"],
            ["4","en","math","2+2","4","4"],
            ["4","en","math","2+2","4","4"],
        ], columns=["id","language","category","prompt","reference","response"])
        scored, flags = evaluate(data)
        self.assertEqual(len(scored), 1)
        self.assertEqual(int(flags.any(axis=1).sum()), 4)
        self.assertEqual(scored.exact_match.iloc[0], 1)

    def test_repeated_tokens_use_multiset_overlap(self):
        self.assertAlmostEqual(token_f1("cat cat dog", "cat dog dog"), 2 / 3)
        self.assertEqual(token_f1("", ""), 1.0)
        self.assertEqual(token_f1("hello", ""), 0.0)

    def test_unicode_and_case_normalization(self):
        self.assertEqual(normalize(" ＨＥＬＬＯ,   World! "), "hello world")
        self.assertEqual(normalize("नमस्ते।"), "नमस्ते")

    def test_missing_required_column(self):
        with self.assertRaisesRegex(ValueError, "Missing columns"):
            evaluate(pd.DataFrame({"id": ["1"]}))

    def test_summary_groups_only_valid_rows(self):
        data = pd.DataFrame([
            ["1", "en", "general", "Greeting?", "hello world", "Hello world!"],
            ["2", "en", "general", "Greeting?", "hello world", "hello"],
            ["3", "hi", "general", "Greeting?", "नमस्ते", "नमस्ते।"],
            ["4", "hi", "general", "Greeting?", "नमस्ते", ""],
        ], columns=["id", "language", "category", "prompt", "reference", "response"])
        scored, flags = evaluate(data)
        summary = summarize(scored).set_index("language")
        self.assertEqual(int(flags.any(axis=1).sum()), 1)
        self.assertEqual(summary.loc["en", "records"], 2)
        self.assertAlmostEqual(summary.loc["en", "accuracy"], 0.5)
        self.assertAlmostEqual(summary.loc["en", "mean_f1"], (1 + 2 / 3) / 2)
        self.assertEqual(summary.loc["hi", "records"], 1)
        self.assertEqual(summary.loc["hi", "accuracy"], 1.0)

if __name__ == "__main__":
    unittest.main()
