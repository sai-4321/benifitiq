"""Metadata filtering: search only the booklets that fit the question.

Every chunk carries metadata (its source file and page). Each source booklet belongs to one category:

    10050 Medicare & You             -> general     (the handbook: covers everything at a high level)
    10110 Preventive Services guide  -> preventive  (screenings, shots, wellness visits)
    11109 Prescription Drug guide    -> drugs       (Part D, formularies, late-enrollment penalty)
    11045 Durable Medical Equipment  -> dme         (walkers, wheelchairs, oxygen, CPAP)

infer_categories() reads the question (and the service the router picked) and returns the categories to
search, or None for "no filter". "general" is always included because the handbook covers every topic, so
filtering can only narrow away the *specialist* booklets that don't fit - never the handbook.

Why rules and not the LLM? The router already returns a service, and these keyword rules are free,
instant, testable and explainable to an auditor. A missed keyword just means "no filter" (old behaviour).

Production mapping: Amazon Bedrock Knowledge Bases / OpenSearch support the same idea natively
(a metadata filter such as {"in": {"key": "category", "value": ["drugs", "general"]}} on the query).
"""
from __future__ import annotations

import re

from app.rag.chunker import doc_code

GENERAL = "general"

# CMS product number (the start of the file name) -> category
DOC_CATEGORIES: dict[str, str] = {
    "10050": GENERAL,
    "10110": "preventive",
    "11109": "drugs",
    "11045": "dme",
}

# Whole-word / phrase patterns per specialist category (lower-case question text).
CATEGORY_PATTERNS: dict[str, tuple[str, ...]] = {
    "drugs": (
        r"\bdrugs?\b", r"\bprescriptions?\b", r"\bpart d\b", r"\bformular(y|ies)\b", r"\bpharmac(y|ies|ist)\b",
        r"\bmedications?\b", r"\bgenerics?\b", r"\binsulin\b", r"\blate enrollment penalty\b",
        r"\bcreditable\b", r"\bextra help\b", r"\bcopay(ment)? for (a |my )?(drug|prescription)",
    ),
    "preventive": (
        r"\bpreventive\b", r"\bscreenings?\b", r"\bmammograms?\b", r"\bcolonoscop(y|ies)\b", r"\bvaccines?\b",
        r"\bvaccinations?\b", r"\bflu shots?\b", r"\bshots?\b", r"\bwellness\b", r"\bpap (test|smear)",
        r"\bbone (mass|density)\b", r"\bcolorectal\b", r"\bdiabetes screening", r"\bcounseling\b",
        r"\bhepatitis\b", r"\blung cancer\b", r"\bdepression screening",
    ),
    "dme": (
        r"\bdme\b", r"\bdurable medical\b", r"\bmedical equipment\b", r"\bwalkers?\b", r"\bwheelchairs?\b",
        r"\bhospital beds?\b", r"\boxygen\b", r"\bcpap\b", r"\bcanes?\b", r"\bcrutch(es)?\b", r"\bscooters?\b",
        r"\bsuppl(y|ies)\b", r"\bprosthe(sis|tic|tics)\b", r"\borthotics?\b", r"\bblood sugar monitor",
    ),
}

# Router services that point at a specialist booklet.
SERVICE_CATEGORIES: dict[str, str] = {"durable_medical_equipment": "dme"}


def category_of(source: str) -> str:
    """'11109-your-guide-...pdf' -> 'drugs'. Unknown documents count as general (never filtered out)."""
    return DOC_CATEGORIES.get(doc_code(source), GENERAL)


def infer_categories(question: str, service: str | None = None) -> list[str] | None:
    """Categories to search for this question, sorted, always including 'general'. None = no filter."""
    q = question.lower()
    found = {cat for cat, patterns in CATEGORY_PATTERNS.items() if any(re.search(p, q) for p in patterns)}
    if service in SERVICE_CATEGORIES:
        found.add(SERVICE_CATEGORIES[service])
    if not found:
        return None
    return sorted(found | {GENERAL})


def allowed_sources(sources: list[str], categories: list[str] | None) -> list[str] | None:
    """The source files whose category is in `categories` (None = all sources allowed)."""
    if categories is None:
        return None
    wanted = set(categories)
    return sorted(s for s in set(sources) if category_of(s) in wanted)
