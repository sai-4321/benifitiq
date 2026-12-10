"""Which extra MCP tools a member question needs (BIQ-24).

The lookup agent always calls get_member_plan + get_plan_benefits (+ check_prior_auth when a service is named).
These rules add the Sprint 6 tools only when the (masked) question asks for them:

    "How much will [MEMBER_ID_1] pay for an MRI?"          -> estimate_cost(service="mri")
    "How much of her deductible has she met?"               -> get_accumulators
    "Is Ozempic covered on [MEMBER_ID_1]'s plan?"           -> lookup_formulary(drug_name="semaglutide")
    "Find an in-network cardiologist in Plano"              -> find_network_providers(specialty="cardiology")
    "Would another plan be cheaper for [MEMBER_ID_1]?"      -> compare_plans

Deterministic on purpose (same reasoning as claims_intent.py): free, instant, testable, and the LLM never
decides on its own which member data to read. Tool-calling by the LLM is the alternative; for a fixed set of
read-only lookups, rules are cheaper and easier to audit.
"""
from __future__ import annotations

import re

from app.data.synthetic import CITIES, FORMULARY

COST = re.compile(r"\b(how much|cost|costs|price|pay|paying|owe|estimate|expensive|cheap)\b", re.I)
ACCUMULATORS = re.compile(r"\b(deductible|out[- ]of[- ]pocket|oop|max(imum)? (met|left|reached)|"
                          r"met so far|spent so far)\b", re.I)
NETWORK = re.compile(r"\b(in[- ]network|network|providers?|doctors?|physicians?|specialists?|find (a|an|me)|"
                     r"near|accepting)\b", re.I)
COMPARE = re.compile(r"\bcompare\b.*\bplans?\b|\b(other|different|cheaper|better|another) plans?\b|"
                     r"\bswitch(ing)? plans?\b", re.I)

# words in the question -> estimate_cost service
COST_SERVICES: list[tuple[str, str]] = [
    (r"\bmri\b", "mri"), (r"\b(ct|cat) scans?\b", "ct_scan"), (r"\bphysical therap(y|ist)\b", "physical_therapy"),
    (r"\b(wheelchair|walker|cpap|dme|medical equipment|hospital bed)s?\b", "durable_medical_equipment"),
    (r"\bhome health\b", "home_health"), (r"\b(skilled nursing|snf)\b", "skilled_nursing"),
    (r"\b(outpatient )?surgery\b", "outpatient_surgery"), (r"\bsleep stud(y|ies)\b", "sleep_study"),
    (r"\bgenetic test(ing|s)?\b", "genetic_testing"), (r"\burgent care\b", "urgent_care"),
    (r"\b(emergency room|er visit|emergency)\b", "er_visit"),
    (r"\b(specialist|cardiologist|dermatologist|endocrinologist|orthopedi\w*)( visit)?\b", "specialist_visit"),
    (r"\b(primary care|pcp|office visit|doctor visit|check-?up|family doctor)\b", "pcp_visit"),
]
# router service (app.schemas.Service) -> estimate_cost service, when the question names no cost word above
ROUTER_TO_COST = {"mri": "mri", "ct_scan": "ct_scan", "physical_therapy": "physical_therapy",
                  "durable_medical_equipment": "durable_medical_equipment", "home_health": "home_health",
                  "skilled_nursing": "skilled_nursing", "outpatient_surgery": "outpatient_surgery",
                  "sleep_study": "sleep_study", "genetic_testing": "genetic_testing",
                  "specialist_visit": "specialist_visit"}

SPECIALTY_WORDS: list[tuple[str, str]] = [
    (r"\b(cardiolog\w*|heart doctor)\b", "cardiology"), (r"\b(dermatolog\w*|skin doctor)\b", "dermatology"),
    (r"\b(endocrinolog\w*|diabetes doctor)\b", "endocrinology"), (r"\b(orthopedi\w*|bone doctor)\b", "orthopedics"),
    (r"\bphysical therap(y|ist)s?\b", "physical_therapy"), (r"\b(radiolog\w*|imaging)\b", "radiology"),
    (r"\bsleep (medicine|doctor|specialist|clinic)\b", "sleep_medicine"),
    (r"\b(primary care|pcp|family doctor|general practitioner)\b", "primary_care"),
]
BRAND_TO_GENERIC = {"ozempic": "semaglutide", "wegovy": "semaglutide", "humira": "adalimumab",
                    "eliquis": "apixaban", "lantus": "insulin glargine", "lipitor": "atorvastatin",
                    "zoloft": "sertraline", "synthroid": "levothyroxine", "norvasc": "amlodipine",
                    "glucophage": "metformin", "zestril": "lisinopril"}
_DRUGS = sorted(set(FORMULARY) | set(BRAND_TO_GENERIC), key=len, reverse=True)
DRUG = re.compile(r"\b(" + "|".join(re.escape(d) for d in _DRUGS) + r")\b", re.I)
CITY = re.compile(r"\b(" + "|".join(re.escape(c) for c in CITIES) + r")\b", re.I)


def _first(rules: list[tuple[str, str]], text: str) -> str | None:
    return next((value for pattern, value in rules if re.search(pattern, text, re.I)), None)


def drug_in(question: str) -> str | None:
    m = DRUG.search(question or "")
    if not m:
        return None
    name = " ".join(m.group(1).lower().split())
    return BRAND_TO_GENERIC.get(name, name)


def plan_extra_tools(question: str, service: str | None = None) -> dict[str, dict]:
    """{tool_name: args} for the extra tools this question needs. member_id / plan_id are filled in later."""
    q = question or ""
    tools: dict[str, dict] = {}

    if ACCUMULATORS.search(q):
        tools["get_accumulators"] = {}

    if COST.search(q):
        cost_service = _first(COST_SERVICES, q) or ROUTER_TO_COST.get(service or "")
        if cost_service:
            tools["estimate_cost"] = {"service": cost_service}

    # A drug question without a known drug name ("is my medication covered?") calls nothing;
    # the summarizer then asks which drug.
    drug = drug_in(q)
    if drug:
        tools["lookup_formulary"] = {"drug_name": drug}

    if NETWORK.search(q):
        specialty = _first(SPECIALTY_WORDS, q)
        if specialty:
            args: dict = {"specialty": specialty}
            city = CITY.search(q)
            if city:
                args["city"] = city.group(1).title()
            tools["find_network_providers"] = args

    if COMPARE.search(q):
        tools["compare_plans"] = {}
    return tools
