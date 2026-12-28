import unittest

from compare_reports import (
    bootstrap_ci_95,
    check_prose_number_consistency,
    estimate_cost_usd,
    wilson_ci_95,
)


class CompareReportsTests(unittest.TestCase):
    def test_wilson_and_bootstrap_ci_bounds(self):
        lo, hi = wilson_ci_95(12, 13)
        self.assertGreater(lo, 0.6)
        self.assertLess(hi, 1.0)
        b_lo, b_hi = bootstrap_ci_95([1] * 12 + [0], iterations=500, seed=42)
        self.assertLessEqual(b_lo, 12 / 13)
        self.assertGreaterEqual(b_hi, 12 / 13)

    def test_prose_consistency_matches_formatted_and_unformatted_numbers(self):
        ok_case = {
            "question": "Top countries?",
            "agent_answer": "Singapore averaged £3039.90 and UK had 3,921 customers and 1,509,496.33 GBP.",
            "actual_rows": [{"country": "Singapore", "v": 3039.9}, {"n": 3921}, {"rev": 1509496.33}],
        }
        self.assertEqual(check_prose_number_consistency(ok_case), [])

        bad_case = {
            "question": "What is UK revenue?",
            "agent_answer": "Total revenue is £999,123.45.",
            "actual_rows": [{"revenue": 8187806.36}],
        }
        self.assertEqual(check_prose_number_consistency(bad_case), ["999,123.45"])

    def test_cost_estimator(self):
        self.assertAlmostEqual(estimate_cost_usd(1_000_000, 1_000_000), 0.42, places=5)


if __name__ == "__main__":
    unittest.main()
