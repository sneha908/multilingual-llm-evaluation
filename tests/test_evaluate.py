import unittest
import pandas as pd
from evaluate import normalize, token_f1, evaluate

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

if __name__ == "__main__":
    unittest.main()
