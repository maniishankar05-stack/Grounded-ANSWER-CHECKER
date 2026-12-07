import unittest

from grounded_checker import Verdict, check_answer


POLICY = "Refunds are available within 30 days for unopened items."


class CheckAnswerTests(unittest.TestCase):
    def test_fully_supported_claim(self):
        result = check_answer(POLICY, "Unopened items can be refunded within 30 days.")
        self.assertEqual(result.overall_verdict, Verdict.SUPPORTED)
        self.assertEqual(result.claims[0].verdict, Verdict.SUPPORTED)

    def test_unsupported_claim(self):
        result = check_answer(POLICY, "Return shipping is free.")
        self.assertEqual(result.overall_verdict, Verdict.UNSUPPORTED)
        self.assertEqual(result.claims[0].verdict, Verdict.UNSUPPORTED)

    def test_partially_supported_answer(self):
        result = check_answer(
            POLICY,
            "Unopened items can be refunded within 30 days, and return shipping is free.",
        )
        self.assertEqual(result.overall_verdict, Verdict.PARTIALLY_SUPPORTED)
        self.assertEqual(len(result.claims), 1)
        self.assertEqual(result.claims[0].verdict, Verdict.PARTIALLY_SUPPORTED)
        self.assertEqual([p.verdict for p in result.claims[0].parts],
                         [Verdict.SUPPORTED, Verdict.UNSUPPORTED])

    def test_numeric_contradiction_30_vs_60_days(self):
        result = check_answer(POLICY, "Refunds are available within 60 days for unopened items.")
        self.assertEqual(result.claims[0].verdict, Verdict.UNSUPPORTED)
        self.assertIn("number or date", result.claims[0].explanation.lower())
        self.assertIn("30 days", result.claims[0].evidence)

    def test_negation_contradiction(self):
        result = check_answer("Refunds are allowed for unopened items.",
                              "Refunds are not allowed for unopened items.")
        self.assertEqual(result.claims[0].verdict, Verdict.UNSUPPORTED)
        self.assertIn("negation", result.claims[0].explanation.lower())
        self.assertIsNotNone(result.claims[0].evidence)

    def test_result_includes_explanation_and_evidence(self):
        item = check_answer(POLICY, "Unopened items can be refunded within 30 days.").claims[0]
        self.assertTrue(item.explanation)
        self.assertTrue(item.evidence)

    def test_empty_inputs_are_handled(self):
        self.assertEqual(check_answer(POLICY, " ").overall_verdict, Verdict.UNSUPPORTED)
        item = check_answer("", "A claim.").claims[0]
        self.assertEqual(item.verdict, Verdict.UNSUPPORTED)
        self.assertIn("no policy text", item.explanation.lower())

    def test_delivery_time_and_price_are_checked_independently(self):
        result = check_answer("Standard delivery takes 5 days.",
                              "Standard delivery takes 5 days and is free.")
        self.assertEqual(result.overall_verdict, Verdict.PARTIALLY_SUPPORTED)
        self.assertEqual(result.claims[0].verdict, Verdict.PARTIALLY_SUPPORTED)
        self.assertEqual([p.verdict for p in result.claims[0].parts],
                         [Verdict.SUPPORTED, Verdict.UNSUPPORTED])
        self.assertEqual(result.claims[0].parts[1].claim, "Standard delivery is free.")

    def test_may_does_not_mean_must(self):
        result = check_answer("Customers may request a refund.",
                              "Customers must request a refund.")
        self.assertEqual(result.overall_verdict, Verdict.UNSUPPORTED)
        self.assertIn("Modality contradiction", result.claims[0].parts[0].explanation)

    def test_allowed_does_not_mean_prohibited(self):
        result = check_answer("Refunds are allowed.", "Refunds are prohibited.")
        self.assertEqual(result.overall_verdict, Verdict.UNSUPPORTED)
        self.assertIn("contradiction", result.claims[0].parts[0].explanation.lower())

    def test_if_does_not_mean_unless(self):
        result = check_answer("Refunds are available if the product is damaged.",
                              "Refunds are available unless the product is damaged.")
        self.assertEqual(result.overall_verdict, Verdict.UNSUPPORTED)
        self.assertIn("Condition contradiction", result.claims[0].parts[0].explanation)

    def test_all_conflicts_with_only_restriction(self):
        result = check_answer("Refunds are available only for unopened products.",
                              "All products are eligible for refunds.")
        self.assertEqual(result.overall_verdict, Verdict.UNSUPPORTED)
        self.assertIn("Scope contradiction", result.claims[0].parts[0].explanation)

    def test_numeric_mismatch_has_contradiction_and_evidence(self):
        result = check_answer("Refunds are available within 30 days.",
                              "Refunds are available within 60 days.")
        part = result.claims[0].parts[0]
        self.assertEqual(part.verdict, Verdict.UNSUPPORTED)
        self.assertIn("Numeric/date contradiction", part.explanation)
        self.assertIn("30 days", part.evidence)

    def test_cannot_conflicts_with_can(self):
        result = check_answer("Customers can cancel subscriptions.",
                              "Customers cannot cancel subscriptions.")
        part = result.claims[0].parts[0]
        self.assertEqual(part.verdict, Verdict.UNSUPPORTED)
        self.assertIn("contradiction", part.explanation.lower())
        self.assertIn("can cancel", part.evidence)

    def test_unconditional_claim_conflicts_with_policy_condition(self):
        result = check_answer("Refunds are available if the product is unopened.",
                              "Refunds are available.")
        self.assertEqual(result.claims[0].verdict, Verdict.UNSUPPORTED)
        self.assertIn("unconditional", result.claims[0].parts[0].explanation)

    def test_condition_stays_with_its_claim_when_followed_by_another_fact(self):
        result = check_answer(
            "Refunds are available if the product is damaged.",
            "Refunds are available if the product is damaged, and return shipping is free.",
        )
        self.assertEqual(result.overall_verdict, Verdict.PARTIALLY_SUPPORTED)
        self.assertEqual(len(result.claims[0].parts), 2)
        self.assertTrue(result.claims[0].parts[0].claim.endswith("if the product is damaged"))

    def test_added_free_shipping_part_has_no_misleading_evidence(self):
        result = check_answer("Refunds are available within 30 days for unopened products.",
                              "Unopened products can be refunded within 30 days, and return shipping is free.")
        parts = result.claims[0].parts
        self.assertEqual(result.overall_verdict, Verdict.PARTIALLY_SUPPORTED)
        self.assertEqual(parts[1].verdict, Verdict.UNSUPPORTED)
        self.assertIsNone(parts[1].evidence)
        self.assertIn("Missing evidence", parts[1].explanation)

    def test_negation_is_not_supported_by_positive_policy(self):
        result = check_answer("Customers can cancel subscriptions.",
                              "Customers can never cancel subscriptions.")
        self.assertEqual(result.overall_verdict, Verdict.UNSUPPORTED)

    def test_different_action_with_shared_subject_and_object_is_unsupported(self):
        policy = "Customers can cancel subscriptions."
        for action in ("transfer", "view", "pause"):
            with self.subTest(action=action):
                result = check_answer(policy, f"Customers can {action} subscriptions.")
                part = result.claims[0].parts[0]
                self.assertEqual(part.verdict, Verdict.UNSUPPORTED)
                self.assertIn("Action mismatch", part.explanation)
                self.assertIsNone(part.evidence)

    def test_same_action_with_shared_subject_and_object_is_supported(self):
        result = check_answer("Customers can cancel subscriptions.",
                              "Customers can cancel subscriptions.")
        self.assertEqual(result.overall_verdict, Verdict.SUPPORTED)
        self.assertEqual(result.claims[0].parts[0].verdict, Verdict.SUPPORTED)
        self.assertEqual(result.claims[0].parts[0].evidence,
                         "Customers can cancel subscriptions.")


if __name__ == "__main__":
    unittest.main()
