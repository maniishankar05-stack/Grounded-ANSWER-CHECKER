"""Deterministic, policy-based answer checking."""

from .checker import ClaimResult, CheckResult, Verdict, check_answer

__all__ = ["ClaimResult", "CheckResult", "Verdict", "check_answer"]
