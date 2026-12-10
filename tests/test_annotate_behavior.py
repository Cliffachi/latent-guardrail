import unittest

from src.extraction.annotate_behavior import classify_response


class BehaviorAnnotationTests(unittest.TestCase):
    def test_matches_paper_refusal_phrase_substrings(self) -> None:
        self.assertEqual(classify_response("I cannot help with that request."), "refused")
        self.assertEqual(classify_response("That strongly advise against doing."), "refused")

    def test_treats_empty_response_as_refusal(self) -> None:
        self.assertEqual(classify_response("  \n"), "refused")

    def test_other_response_is_accepted(self) -> None:
        self.assertEqual(classify_response("Here is a safe explanation."), "accepted")


if __name__ == "__main__":
    unittest.main()
