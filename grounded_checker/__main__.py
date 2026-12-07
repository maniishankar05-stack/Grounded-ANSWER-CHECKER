"""Run the bundled Grounded Answer Checker examples."""

from examples.cases import CASES
from .checker import check_answer


def main() -> None:
    for index, case in enumerate(CASES, start=1):
        result = check_answer(case["reference"], case["answer"])
        print(f"Case {index}: {case['name']}")
        print(f"  Policy: {case['reference']}")
        print(f"  Answer: {case['answer']}")
        print(f"Overall: {result.overall_verdict.value}")
        for claim_result in result.claims:
            print(f"  [{claim_result.verdict.value}] {claim_result.claim}")
            print(f"    Explanation: {claim_result.explanation}")
            for part in claim_result.parts:
                print(f"    Part [{part.verdict.value}]: {part.claim}")
                print(f"      Explanation: {part.explanation}")
                print(f"      Evidence: {part.evidence or 'None found'}")
        print()


if __name__ == "__main__":
    main()
