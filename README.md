# Grounded Answer Checker

A small, dependency-free Python checker for reviewing whether an AI assistant's answer is supported by a supplied policy text. It extracts answer claims, compares them with policy sentences, and reports claim-level and overall verdicts with explanations and evidence excerpts.

Requires Python 3.9 or newer. The project uses only the Python standard library; no installation step is needed.

## Project structure

- `grounded_checker/checker.py` contains normalization, claim splitting, evidence ranking, rule checks, and the public `check_answer(reference_text, answer)` function.
- `grounded_checker/__main__.py` runs the three bundled examples.
- `examples/cases.py` defines supported, unsupported, and partially supported scenarios.
- `tests/test_checker.py` contains standard-library `unittest` coverage.

## How verification works

The checker keeps each answer sentence as a claim, then splits clear independent clauses joined by `and` or `but` into factual parts. Conditions stay attached to the clause they modify, and a subject is carried forward for simple elliptical predicates such as “delivery takes 5 days and is free.” Each part is matched separately to policy sentences. Word overlap ranks candidate excerpts but cannot establish support: a recognized action/predicate must also match, along with checks for quantities and dates, polarity, modal force (`may`, `must`, `can`), condition operators (`if`, `unless`, `when`), conditional versus unconditional language, and `only`/`all` scope. A claim with a mixture of supported and unsupported factual parts is `PARTIALLY_SUPPORTED`; overall verdicts aggregate the sentence-level claim results.

Each claim result contains the original sentence, a `SUPPORTED`, `UNSUPPORTED`, or `PARTIALLY_SUPPORTED` verdict, an explanation, evidence, and results for its independently checked parts. Contradictions name the conflicting rule and include the relevant excerpt; missing evidence is described separately.

## Example

Policy: `Refunds are available within 30 days for unopened items.`

Answer: `Unopened items can be refunded within 30 days.`

Simplified output:

```text
Overall: SUPPORTED
  [SUPPORTED] Unopened items can be refunded within 30 days
    Evidence: Refunds are available within 30 days for unopened items.
```

The bundled CLI demonstrates all three outcomes:

```powershell
python -m grounded_checker
```

Run commands from the project root directory.

## Use as a function

```python
from grounded_checker import check_answer

result = check_answer(policy_text, generated_answer)
print(result.overall_verdict.value)
for claim in result.claims:
    print(claim.claim, claim.verdict.value, claim.evidence)
```

Run tests with:

```powershell
python -m unittest discover -s tests -v
```

## Limitations

This is an explainable heuristic baseline, not a natural-language inference engine. Action matching uses a small built-in vocabulary of common predicates and simple English inflection rules; unknown verbs and legitimate paraphrases may be reported unsupported. Clause splitting recognizes common conjunction patterns and a limited set of predicate starts; ellipsis, lists, and complex grammar can still be split incorrectly. Modality, conditions, scope, dates, and numbers use simple word and pattern rules; nuanced modal meanings, nested conditions, negation scope, quantities attached to different subclaims, and evidence spread over multiple policy sentences may be misclassified. Paraphrases and implied meaning also remain difficult. `UNSUPPORTED` means this checker did not establish the claim from the supplied text; it does not prove the claim is false in the world. Review important decisions against the source policy.
