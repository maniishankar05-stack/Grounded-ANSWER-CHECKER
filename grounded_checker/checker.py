"""Dependency-free, explainable checks of answer claims against policy text.

Token overlap finds candidate policy sentences only. Support also requires the
candidate to agree on quantities, polarity, modality, and simple conditions.
These rules are intentionally conservative and are not general semantic inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
from typing import Optional


class Verdict(str, Enum):
    SUPPORTED = "SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"


@dataclass(frozen=True)
class PartResult:
    """Verdict and evidence for one independently evaluated factual part."""
    claim: str
    verdict: Verdict
    explanation: str
    evidence: Optional[str]


@dataclass(frozen=True)
class ClaimResult:
    """Result for an original answer sentence, possibly containing several parts."""
    claim: str
    verdict: Verdict
    explanation: str
    evidence: Optional[str]
    parts: tuple[PartResult, ...] = ()


@dataclass(frozen=True)
class CheckResult:
    claims: tuple[ClaimResult, ...]
    overall_verdict: Verdict


_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but",
    "by", "can", "could", "did", "do", "does", "for", "from", "had", "has",
    "have", "if", "in", "into", "is", "it", "its", "of", "on", "or", "our",
    "the", "their", "this", "those", "to", "was", "were", "will", "with",
    "within", "would", "you", "your",
}
_UNIT = r"(?:days?|weeks?|months?|years?|hours?|minutes?|dollars?|%|percent)"
_NUMBER_RE = re.compile(rf"\b\d+(?:\.\d+)?\s*{_UNIT}?\b", re.IGNORECASE)
_DATE_RE = re.compile(r"\b(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4})\b")
_CONDITION_RE = re.compile(r"\b(?P<operator>if|unless|when)\s+(?P<text>[^,.;]+)", re.IGNORECASE)
_POSITIVE_PERMISSION = {"allowed", "permitted"}
_NEGATIVE_PERMISSION = {"prohibited", "forbidden", "disallowed"}
_NEGATIONS = {"not", "never", "no", "cannot", "can't", "isn't", "aren't", "won't"}
_ACTIONS = {
    "accept", "add", "allow", "cancel", "change", "charge", "claim", "close",
    "contact", "create", "deliver", "delete", "download", "exchange", "expire",
    "extend", "free", "get", "give", "include", "keep", "lose", "make", "manage",
    "modify", "move", "offer", "pay", "permit", "provide", "purchase", "receive",
    "refund", "reject", "renew", "replace", "request", "return", "send", "ship",
    "start", "stop", "submit", "suspend", "take", "transfer", "use", "view",
    "withdraw", "allow", "available", "require", "need", "prohibit", "forbid",
    "pause", "resume", "upgrade", "downgrade", "activate", "deactivate", "renew",
}
_NON_ACTION_PREDICATES = {"allowed", "permitted", "prohibited", "forbidden", "disallowed"}


def _normalize(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = re.sub(r"\bcan't\b", "cannot", text)
    text = re.sub(r"\b(isn't|aren't|wasn't|weren't)\b", "not", text)
    text = re.sub(r"[^\w%./'-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def _starts_clause(text: str) -> bool:
    """Whether a conjunction is followed by a likely independent predicate."""
    words = re.findall(r"[a-z']+", text.lower())
    if not words:
        return False
    subjects = {"i", "we", "you", "they", "customers", "customer", "users", "user",
                "products", "product", "items", "item", "shipping", "delivery",
                "return", "refunds", "refund", "subscriptions", "subscription", "it", "this"}
    predicates = {"is", "are", "was", "were", "has", "have", "can", "cannot", "may",
                  "must", "will", "should", "takes", "take", "costs", "cost", "allows",
                  "allow", "offers", "offer", "provides", "provide", "gets", "get"}
    return words[0] in subjects or words[0] in predicates


def _split_parts(sentence: str) -> list[str]:
    """Split independent and/but clauses while keeping local conditions intact."""
    parts: list[str] = []
    start = 0
    condition_start = -1
    for match in re.finditer(r"\b(?:and|but)\b", sentence, re.IGNORECASE):
        prefix = sentence[start:match.start()]
        condition_match = re.search(r"\b(?:if|unless|when)\b", prefix, re.IGNORECASE)
        if condition_match:
            condition_start = start + condition_match.start()
        # A comma closes the simple condition span; a conjunction after it may
        # introduce a separate factual clause without detaching the condition.
        if condition_start >= 0 and prefix.rfind(",") > prefix.lower().rfind("if") and prefix.rfind(",") > prefix.lower().rfind("unless") and prefix.rfind(",") > prefix.lower().rfind("when"):
            condition_start = -1
        next_start = match.end()
        while next_start < len(sentence) and sentence[next_start].isspace():
            next_start += 1
        # A conjunction inside a condition is not a claim boundary.
        if condition_start >= 0 and match.start() > condition_start:
            continue
        if _starts_clause(sentence[next_start:]):
            part = sentence[start:match.start()].strip(" ,;")
            if part:
                parts.append(part)
            start = next_start
            condition_start = -1
    tail = sentence[start:].strip(" ,;")
    if tail:
        parts.append(tail)
    raw_parts = parts or [sentence.strip()]
    labeled: list[str] = []
    inherited_subject: Optional[str] = None
    for part in raw_parts:
        if inherited_subject and re.match(r"^(?:is|are|was|were|has|have)\b", part, re.IGNORECASE):
            part = f"{inherited_subject} {part}"
        labeled.append(part)
        inherited_subject = _subject_before_action(part) or inherited_subject
    return labeled


def _terms(text: str) -> set[str]:
    terms = set()
    for token in re.findall(r"[a-z0-9%]+", _normalize(text)):
        if token in _STOP_WORDS or len(token) <= 1:
            continue
        terms.add(token[:-1] if len(token) > 3 and token.endswith("s") and not token.endswith("ss") else token)
    return terms


def _lemma(token: str) -> str:
    """Apply a small, explainable English verb inflection rule."""
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) > len(suffix) + 2:
            stem = token[:-len(suffix)]
            if len(stem) > 2 and stem[-1] == stem[-2]:
                stem = stem[:-1]
            if stem in _ACTIONS:
                return stem
    return token


def _action(text: str) -> Optional[str]:
    """Return the first recognized action/predicate, not a similarity score.

    `Refunds are available` and `items can be refunded` share the refund action
    for this domain. Other recognized actions must match their policy predicate.
    """
    words = re.findall(r"[a-z']+", _normalize(text))
    for index, word in enumerate(words):
        # Here, an initial “refund(s)” is commonly the subject noun; use its
        # predicate so “refunds are available” aligns with “items are refunded.”
        if index == 0 and word in {"refund", "refunds"}:
            continue
        lemma = _lemma(word)
        if lemma in _ACTIONS and lemma not in _NON_ACTION_PREDICATES:
            if lemma == "available" and any(w in {"refund", "refunds"} for w in words):
                return "refund"
            return lemma
    return None


def _subject_before_action(text: str) -> Optional[str]:
    """Capture a short subject phrase so elliptical predicates stay readable."""
    words = re.findall(r"[a-z'-]+", text, re.IGNORECASE)
    helpers = {"can", "cannot", "may", "must", "will", "should", "could", "would",
               "is", "are", "was", "were", "be", "been", "being", "has", "have"}
    for index, word in enumerate(words):
        lemma = _lemma(word.lower())
        if lemma in _ACTIONS and lemma not in _NON_ACTION_PREDICATES:
            subject = [w for w in words[:index] if w.lower() not in helpers]
            if subject:
                return " ".join(subject[-3:])
    return None


def _numbers(text: str) -> set[str]:
    values = {re.sub(r"\s+", " ", m.group().lower().strip()) for m in _NUMBER_RE.finditer(text)}
    values.update(m.group().lower() for m in _DATE_RE.finditer(text))
    return values


def _condition(text: str) -> Optional[tuple[str, frozenset[str]]]:
    match = _CONDITION_RE.search(text)
    if not match:
        return None
    return match.group("operator").lower(), frozenset(_terms(match.group("text")))


def _modal(text: str) -> Optional[str]:
    words = set(re.findall(r"[a-z']+", _normalize(text)))
    if words & _NEGATIVE_PERMISSION:
        return "prohibited"
    if words & _POSITIVE_PERMISSION:
        return "allowed"
    if words & _NEGATIONS:
        if words & {"allow", "allows"}:
            return "prohibited"
        if "cannot" in words:
            return "cannot"
    for modal in ("must", "may", "cannot", "can", "shall", "should", "might"):
        if modal in words:
            return modal
    return None


def _polarity(text: str) -> bool:
    words = set(re.findall(r"[a-z']+", _normalize(text)))
    return bool(words & (_NEGATIONS | _NEGATIVE_PERMISSION))


def _candidate_score(claim: str, sentence: str) -> float:
    claim_terms, sentence_terms = _terms(claim), _terms(sentence)
    if not claim_terms or not sentence_terms:
        return 0.0
    return 2 * len(claim_terms & sentence_terms) / (len(claim_terms) + len(sentence_terms))


def _contradictions(claim: str, evidence: str) -> list[str]:
    reasons: list[str] = []
    claim_action, policy_action = _action(claim), _action(evidence)
    if claim_action != policy_action:
        if claim_action and policy_action:
            reasons.append(f"Action mismatch: policy describes '{policy_action}', while the claim asserts '{claim_action}'.")
        elif claim_action:
            reasons.append(f"Missing action evidence: policy excerpt does not establish '{claim_action}'.")
        else:
            reasons.append("Missing action evidence: the claim's predicate could not be matched to this excerpt.")
    claim_numbers, policy_numbers = _numbers(claim), _numbers(evidence)
    if claim_numbers != policy_numbers and (claim_numbers or policy_numbers):
        reasons.append("Numeric/date contradiction: the number or date differs from the policy.")

    claim_modal, policy_modal = _modal(claim), _modal(evidence)
    if claim_modal and policy_modal and claim_modal != policy_modal:
        reasons.append(f"Modality contradiction: policy says '{policy_modal}' but claim says '{claim_modal}'.")
    if _polarity(claim) != _polarity(evidence):
        reasons.append("Negation/polarity contradiction: the claim reverses the policy's allowed/prohibited meaning.")

    claim_condition, policy_condition = _condition(claim), _condition(evidence)
    if claim_condition != policy_condition and (claim_condition or policy_condition):
        if claim_condition and policy_condition and claim_condition[1] == policy_condition[1]:
            reasons.append(f"Condition contradiction: '{claim_condition[0]}' conflicts with '{policy_condition[0]}'.")
        elif policy_condition and not claim_condition:
            reasons.append("The claim is unconditional but the policy limits it with a condition.")
        elif claim_condition and not policy_condition:
            reasons.append("The claim adds a condition that is not stated in the policy evidence.")
        else:
            reasons.append("The claim and policy specify different conditions.")

    c_words = set(re.findall(r"[a-z']+", _normalize(claim)))
    p_words = set(re.findall(r"[a-z']+", _normalize(evidence)))
    if "all" in c_words and "only" in p_words:
        reasons.append("Scope contradiction: 'all' conflicts with the policy's 'only' restriction.")
    elif "only" in p_words and "only" not in c_words:
        # A claim naming the allowed subset is still consistent with "only".
        restricted = _terms(evidence) - {"refund", "available", "product", "item", "eligible"}
        if not restricted.issubset(_terms(claim)):
            reasons.append("Scope contradiction: the claim broadens a policy rule marked 'only'.")
    return reasons


def _verify_part(claim: str, policy_sentences: list[str]) -> PartResult:
    if not policy_sentences:
        return PartResult(claim, Verdict.UNSUPPORTED, "Missing evidence: no policy text was provided.", None)
    claim_action = _action(claim)
    compatible = [s for s in policy_sentences if claim_action and _action(s) == claim_action]
    # Prefer evidence with the same recognized action. If none exists, retain
    # the best lexical candidate so an action contradiction can be explained.
    evidence = max(compatible or policy_sentences, key=lambda s: _candidate_score(claim, s))
    score = _candidate_score(claim, evidence)
    if score < 0.2:
        return PartResult(claim, Verdict.UNSUPPORTED,
                          "Missing evidence: no sufficiently relevant policy excerpt was found.", None)
    if not claim_action:
        return PartResult(claim, Verdict.UNSUPPORTED,
                          "Missing action evidence: a supported predicate could not be identified in the claim.", evidence)
    contradictions = _contradictions(claim, evidence)
    if contradictions:
        if claim_action and _action(evidence) and claim_action != _action(evidence):
            # The closest sentence may explain why this is unsupported, but it
            # is not evidence for the different action asserted by the claim.
            explanation = " ".join(contradictions) + f" Closest policy wording: {evidence}"
            return PartResult(claim, Verdict.UNSUPPORTED, explanation, None)
        return PartResult(claim, Verdict.UNSUPPORTED, " ".join(contradictions), evidence)
    claim_terms, evidence_terms = _terms(claim), _terms(evidence)
    coverage = len(claim_terms & evidence_terms) / max(1, len(claim_terms))
    if coverage < 0.55:
        return PartResult(claim, Verdict.UNSUPPORTED,
                          "Missing evidence: the excerpt does not establish the claim's key details.", evidence)
    return PartResult(claim, Verdict.SUPPORTED, "The cited policy excerpt supports this factual part.", evidence)


def _verify_claim(claim: str, policy_sentences: list[str]) -> ClaimResult:
    parts = tuple(_verify_part(part, policy_sentences) for part in _split_parts(claim))
    verdicts = {part.verdict for part in parts}
    if verdicts == {Verdict.SUPPORTED}:
        verdict, explanation = Verdict.SUPPORTED, "All independently checked factual parts are supported."
    elif Verdict.SUPPORTED in verdicts:
        verdict = Verdict.PARTIALLY_SUPPORTED
        details = " ".join(dict.fromkeys(p.explanation for p in parts if p.verdict != Verdict.SUPPORTED))
        explanation = f"Some factual parts are supported and others are not. {details}"
    else:
        verdict = Verdict.UNSUPPORTED
        explanation = " ".join(dict.fromkeys(p.explanation for p in parts))
    excerpts = tuple(dict.fromkeys(p.evidence for p in parts if p.evidence))
    return ClaimResult(claim, verdict, explanation, "\n".join(excerpts) if excerpts else None, parts)


def check_answer(reference_text: str, answer: str) -> CheckResult:
    """Check each answer sentence and factual part against supplied policy text."""
    if not isinstance(reference_text, str) or not isinstance(answer, str):
        part = PartResult("", Verdict.UNSUPPORTED,
                          "Invalid input: reference text and answer must both be strings.", None)
        claim = ClaimResult("", Verdict.UNSUPPORTED, part.explanation, None, (part,))
        return CheckResult((claim,), Verdict.UNSUPPORTED)
    sentences = _sentences(answer)
    if not sentences:
        return CheckResult((), Verdict.UNSUPPORTED)
    policy_sentences = _sentences(reference_text)
    claims = tuple(_verify_claim(sentence, policy_sentences) for sentence in sentences)
    verdicts = {claim.verdict for claim in claims}
    if verdicts == {Verdict.SUPPORTED}:
        overall = Verdict.SUPPORTED
    elif Verdict.SUPPORTED in verdicts or Verdict.PARTIALLY_SUPPORTED in verdicts:
        overall = Verdict.PARTIALLY_SUPPORTED
    else:
        overall = Verdict.UNSUPPORTED
    return CheckResult(claims, overall)
