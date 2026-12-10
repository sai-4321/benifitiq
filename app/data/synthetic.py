"""Synthetic member/plan database - 100% FAKE data, never real patients.

Names, DOBs and phones come from Faker with a fixed seed, so every run builds exactly the
same database (repeatable tests and evals). Every row carries synthetic=1.

Sample IDs (stable): M1001 -> PLN-001 PPO, M1002 -> PLN-002 HMO, M1003 -> PLN-003 EPO,
M1004 -> PLN-004 Medicare Advantage HMO; every 10th member (M1010, M1020 ...) is inactive.

Sprint 6 tables (all synthetic): service_costs (typical allowed amounts), providers (fake doctors and their
network status per plan), formulary (common drugs with made-up tiers/copays per plan) and accumulators
(how much of the deductible / out-of-pocket maximum each member has met this plan year).
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from faker import Faker

SEED = 42
NUM_MEMBERS = 50

PLANS = [
    # plan_id, name, type, deductible, pcp, specialist, er, urgent_care, oop_max, coinsurance %, referral needed
    ("PLN-001", "Demo Silver PPO", "PPO", 1500, 25, 50, 300, 75, 6500, 20, 0),
    ("PLN-002", "Demo Gold HMO", "HMO", 500, 15, 35, 250, 50, 4500, 10, 1),
    ("PLN-003", "Demo Bronze EPO", "EPO", 4000, 40, 80, 500, 100, 8500, 30, 0),
    ("PLN-004", "Demo Medicare Advantage HMO", "MA-HMO", 0, 0, 40, 120, 45, 5000, 20, 1),
]

# service -> {plan_id: (prior_auth_required, note)}
PRIOR_AUTH = {
    "mri": {p: (1, "Prior authorization required for all non-emergency MRI scans.") for p in
            ("PLN-001", "PLN-002", "PLN-003", "PLN-004")},
    "ct_scan": {
        "PLN-001": (0, "No prior authorization needed for CT scans in network."),
        "PLN-002": (1, "Prior authorization required for non-emergency CT scans."),
        "PLN-003": (1, "Prior authorization required for non-emergency CT scans."),
        "PLN-004": (1, "Prior authorization required for non-emergency CT scans."),
    },
    "specialist_visit": {
        "PLN-001": (0, "No prior authorization or referral needed."),
        "PLN-002": (0, "No prior authorization, but a PCP referral is required."),
        "PLN-003": (0, "No prior authorization; must use in-network specialists."),
        "PLN-004": (0, "No prior authorization, but a PCP referral is required."),
    },
    "physical_therapy": {
        "PLN-001": (1, "Prior authorization required after the first 12 visits per year."),
        "PLN-002": (1, "Prior authorization required before the first visit."),
        "PLN-003": (1, "Prior authorization required after the first 20 visits per year."),
        "PLN-004": (1, "Prior authorization required before the first visit."),
    },
    "durable_medical_equipment": {
        "PLN-001": (1, "Prior authorization required for items costing more than $500."),
        "PLN-002": (1, "Prior authorization required for all DME items."),
        "PLN-003": (1, "Prior authorization required for all DME items."),
        "PLN-004": (1, "Prior authorization required for items costing more than $500."),
    },
    "home_health": {p: (1, "Prior authorization required; physician plan of care needed.") for p in
                    ("PLN-001", "PLN-002", "PLN-003", "PLN-004")},
    "skilled_nursing": {p: (1, "Prior authorization required before admission.") for p in
                        ("PLN-001", "PLN-002", "PLN-003", "PLN-004")},
    "outpatient_surgery": {p: (1, "Prior authorization required for scheduled outpatient surgery.") for p in
                           ("PLN-001", "PLN-002", "PLN-003", "PLN-004")},
    "sleep_study": {
        "PLN-001": (0, "No prior authorization needed for in-lab sleep studies."),
        "PLN-002": (1, "Prior authorization required."),
        "PLN-003": (1, "Prior authorization required."),
        "PLN-004": (1, "Prior authorization required."),
    },
    "genetic_testing": {p: (1, "Prior authorization required; genetic counseling recommended.") for p in
                        ("PLN-001", "PLN-002", "PLN-003", "PLN-004")},
}

# service -> (typical allowed amount in USD, how the member pays: "copay:<plans column>" or "coinsurance")
SERVICE_COSTS = {
    "pcp_visit": (150, "copay:pcp_copay"),
    "specialist_visit": (250, "copay:specialist_copay"),
    "urgent_care": (200, "copay:urgent_care_copay"),
    "er_visit": (2200, "copay:er_copay"),
    "mri": (1200, "coinsurance"),
    "ct_scan": (900, "coinsurance"),
    "physical_therapy": (120, "coinsurance"),
    "durable_medical_equipment": (600, "coinsurance"),
    "home_health": (180, "coinsurance"),
    "skilled_nursing": (650, "coinsurance"),
    "outpatient_surgery": (4800, "coinsurance"),
    "sleep_study": (1800, "coinsurance"),
    "genetic_testing": (2500, "coinsurance"),
}

SPECIALTIES = ("primary_care", "cardiology", "dermatology", "endocrinology", "orthopedics",
               "physical_therapy", "radiology", "sleep_medicine")
CITIES = ("Frisco", "Plano", "Dallas", "McKinney", "Irving", "Fort Worth")
PROVIDERS_PER_SPECIALTY = 4

# drug -> (generic?, tier by plan PLN-001..004, prior auth?, quantity limit)
FORMULARY = {
    "metformin": (True, (1, 1, 1, 1), False, None),
    "atorvastatin": (True, (1, 1, 1, 1), False, None),
    "lisinopril": (True, (1, 1, 1, 1), False, None),
    "amlodipine": (True, (1, 1, 1, 1), False, None),
    "sertraline": (True, (1, 2, 1, 1), False, None),
    "levothyroxine": (True, (1, 1, 1, 1), False, None),
    "albuterol inhaler": (True, (2, 2, 2, 2), False, "2 inhalers per 30 days"),
    "insulin glargine": (False, (3, 2, 3, 3), False, None),
    "apixaban": (False, (3, 3, 3, 3), False, None),
    "semaglutide": (False, (4, 4, None, 4), True, "1 pen per 28 days"),
    "adalimumab": (False, (5, 5, 5, 5), True, "2 doses per 28 days"),
}
TIER_COPAY = {1: 5, 2: 15, 3: 47, 4: 100, 5: 250}

SCHEMA = """
DROP TABLE IF EXISTS members;
DROP TABLE IF EXISTS plans;
DROP TABLE IF EXISTS prior_auth_rules;
DROP TABLE IF EXISTS service_costs;
DROP TABLE IF EXISTS providers;
DROP TABLE IF EXISTS formulary;
DROP TABLE IF EXISTS accumulators;
CREATE TABLE plans (
    plan_id TEXT PRIMARY KEY, plan_name TEXT NOT NULL, plan_type TEXT NOT NULL,
    deductible INTEGER, pcp_copay INTEGER, specialist_copay INTEGER, er_copay INTEGER,
    urgent_care_copay INTEGER, oop_max INTEGER, coinsurance_pct INTEGER, referral_required INTEGER,
    synthetic INTEGER DEFAULT 1
);
CREATE TABLE members (
    member_id TEXT PRIMARY KEY, first_name TEXT, last_name TEXT, dob TEXT, phone TEXT,
    plan_id TEXT REFERENCES plans(plan_id), coverage_start TEXT, status TEXT, synthetic INTEGER DEFAULT 1
);
CREATE TABLE prior_auth_rules (
    plan_id TEXT REFERENCES plans(plan_id), service TEXT, prior_auth_required INTEGER, notes TEXT,
    synthetic INTEGER DEFAULT 1, PRIMARY KEY (plan_id, service)
);
CREATE TABLE service_costs (
    service TEXT PRIMARY KEY, allowed_amount INTEGER, cost_basis TEXT, synthetic INTEGER DEFAULT 1
);
CREATE TABLE providers (
    provider_id TEXT, plan_id TEXT REFERENCES plans(plan_id), name TEXT, specialty TEXT, city TEXT,
    in_network INTEGER, accepting_new_patients INTEGER, synthetic INTEGER DEFAULT 1,
    PRIMARY KEY (provider_id, plan_id)
);
CREATE TABLE formulary (
    plan_id TEXT REFERENCES plans(plan_id), drug_name TEXT, generic INTEGER, tier INTEGER, copay INTEGER,
    prior_auth INTEGER, quantity_limit TEXT, synthetic INTEGER DEFAULT 1, PRIMARY KEY (plan_id, drug_name)
);
CREATE TABLE accumulators (
    member_id TEXT PRIMARY KEY REFERENCES members(member_id), plan_year INTEGER, deductible_met INTEGER,
    oop_met INTEGER, synthetic INTEGER DEFAULT 1
);
"""


def build_database(db_path: Path) -> dict:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    fake = Faker("en_US")
    Faker.seed(SEED)
    con = sqlite3.connect(db_path)
    try:
        con.executescript(SCHEMA)
        con.executemany("INSERT INTO plans VALUES (?,?,?,?,?,?,?,?,?,?,?,1)", PLANS)
        members = []
        for i in range(NUM_MEMBERS):
            plan_id = PLANS[i % len(PLANS)][0]          # deterministic: M1001->PLN-001, M1002->PLN-002 ...
            status = "inactive" if i % 10 == 9 else "active"  # M1010, M1020 ... are inactive
            members.append((
                f"M{1001 + i}",
                fake.first_name(),
                fake.last_name(),
                fake.date_of_birth(minimum_age=26, maximum_age=90).isoformat(),
                fake.numerify("###-###-####"),
                plan_id,
                f"202{4 + i % 3}-01-01",
                status,
            ))
        con.executemany("INSERT INTO members VALUES (?,?,?,?,?,?,?,?,1)", members)
        rules = [(plan, svc, req, note) for svc, by_plan in PRIOR_AUTH.items()
                 for plan, (req, note) in by_plan.items()]
        con.executemany("INSERT INTO prior_auth_rules VALUES (?,?,?,?,1)", rules)
        extra = _build_sprint6_tables(con, fake, members)
        con.commit()
    finally:
        con.close()
    return {"plans": len(PLANS), "members": NUM_MEMBERS, "prior_auth_rules": len(rules), **extra}


def _build_sprint6_tables(con: sqlite3.Connection, fake: Faker, members: list[tuple]) -> dict:
    """Generated AFTER members, so adding these tables doesn't change any existing member row."""
    con.executemany("INSERT INTO service_costs VALUES (?,?,?,1)",
                    [(svc, amt, basis) for svc, (amt, basis) in SERVICE_COSTS.items()])

    providers = []
    n = 0
    for specialty in SPECIALTIES:
        for _ in range(PROVIDERS_PER_SPECIALTY):
            n += 1
            pid, name, city = f"PRV-{n:04d}", f"Dr. {fake.first_name()} {fake.last_name()}", CITIES[n % len(CITIES)]
            accepting = int(n % 5 != 0)
            for p_index, plan in enumerate(PLANS):
                # Deterministic network pattern: HMO / MA-HMO networks are narrower than PPO.
                in_network = int((n + p_index) % (3 if plan[2] in ("HMO", "MA-HMO") else 4) != 0)
                providers.append((pid, plan[0], name, specialty, city, in_network, accepting))
    con.executemany("INSERT INTO providers VALUES (?,?,?,?,?,?,?,1)", providers)

    formulary = []
    for drug, (generic, tiers, pa, qty) in FORMULARY.items():
        for plan, tier in zip(PLANS, tiers, strict=True):
            if tier is None:
                continue  # not on this plan's formulary
            formulary.append((plan[0], drug, int(generic), tier, TIER_COPAY[tier], int(pa), qty))
    con.executemany("INSERT INTO formulary VALUES (?,?,?,?,?,?,?,1)", formulary)

    plans = {p[0]: p for p in PLANS}
    accumulators = []
    for i, m in enumerate(members):
        deductible, oop_max = plans[m[5]][3], plans[m[5]][8]
        ded_met = min(deductible, (i * 137) % (deductible + 400)) if deductible else 0
        oop_met = min(oop_max, ded_met + (i * 59) % 900)
        accumulators.append((m[0], 2026, ded_met, oop_met))
    con.executemany("INSERT INTO accumulators VALUES (?,?,?,?,1)", accumulators)
    return {"service_costs": len(SERVICE_COSTS), "providers": len(providers), "formulary": len(formulary),
            "accumulators": len(accumulators)}

