"""Safe, read-only queries against the synthetic member database.

Every query is parameterized ("?" placeholders) - user/LLM text is never pasted
into SQL, so SQL injection is impossible through the tools.
Only the minimum necessary fields are returned (no names, DOBs or phones):
the LLM never needs them to answer a benefits question (HIPAA "minimum necessary").
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path


class NotFoundError(LookupError):
    pass


def db_path() -> Path:
    from app.config import PROJECT_ROOT

    raw = os.environ.get("MEMBER_DB_PATH", "data/synthetic/members.db")
    p = Path(raw)
    return p if p.is_absolute() else PROJECT_ROOT / p


@contextmanager
def connect():
    path = db_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run: python scripts/generate_synthetic_data.py")
    # as_uri() gives file:///C:/... on Windows and file:///home/... on Linux; mode=ro = read-only
    con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        yield con
    finally:
        con.close()


def get_member_plan(member_id: str) -> dict:
    with connect() as con:
        row = con.execute(
            """SELECT m.member_id, m.status, m.coverage_start, p.plan_id, p.plan_name, p.plan_type
               FROM members m JOIN plans p ON p.plan_id = m.plan_id WHERE m.member_id = ?""",
            (member_id,),
        ).fetchone()
    if row is None:
        raise NotFoundError(f"Member {member_id} not found")
    return dict(row) | {"synthetic": True}


def get_plan_benefits(plan_id: str) -> dict:
    with connect() as con:
        row = con.execute(
            """SELECT plan_id, plan_name, plan_type, deductible, pcp_copay, specialist_copay, er_copay,
                      urgent_care_copay, oop_max, coinsurance_pct, referral_required
               FROM plans WHERE plan_id = ?""",
            (plan_id,),
        ).fetchone()
    if row is None:
        raise NotFoundError(f"Plan {plan_id} not found")
    data = dict(row)
    data["referral_required"] = bool(data["referral_required"])
    return data | {"currency": "USD", "synthetic": True}


def check_prior_auth(plan_id: str, service: str) -> dict:
    with connect() as con:
        row = con.execute(
            "SELECT plan_id, service, prior_auth_required, notes FROM prior_auth_rules WHERE plan_id=? AND service=?",
            (plan_id, service),
        ).fetchone()
    if row is None:
        raise NotFoundError(f"No prior-auth rule for plan {plan_id} and service {service}")
    data = dict(row)
    data["prior_auth_required"] = bool(data["prior_auth_required"])
    return data | {"synthetic": True}


# ------------------------------------------------------------------ Sprint 6 tools (BIQ-24)
def get_accumulators(member_id: str) -> dict:
    """How much of the deductible and out-of-pocket maximum the member has met this plan year."""
    with connect() as con:
        row = con.execute(
            """SELECT a.plan_year, a.deductible_met, a.oop_met, p.plan_id, p.deductible, p.oop_max
               FROM accumulators a JOIN members m ON m.member_id = a.member_id
               JOIN plans p ON p.plan_id = m.plan_id WHERE a.member_id = ?""",
            (member_id,),
        ).fetchone()
    if row is None:
        raise NotFoundError(f"No accumulators for member {member_id}")
    d = dict(row)
    return {
        "plan_id": d["plan_id"], "plan_year": d["plan_year"],
        "deductible": d["deductible"], "deductible_met": d["deductible_met"],
        "deductible_remaining": max(0, d["deductible"] - d["deductible_met"]),
        "oop_max": d["oop_max"], "oop_met": d["oop_met"], "oop_remaining": max(0, d["oop_max"] - d["oop_met"]),
        "currency": "USD", "synthetic": True,
    }


def estimate_cost(member_id: str, service: str) -> dict:
    """Member's estimated share for one in-network service, using their plan and what they've met so far."""
    acc = get_accumulators(member_id)
    benefits = get_plan_benefits(acc["plan_id"])
    with connect() as con:
        row = con.execute("SELECT allowed_amount, cost_basis FROM service_costs WHERE service = ?",
                          (service,)).fetchone()
    if row is None:
        raise NotFoundError(f"No cost data for service {service}")
    allowed, basis = row["allowed_amount"], row["cost_basis"]
    if basis.startswith("copay:"):
        member_pays = min(allowed, benefits[basis.split(":", 1)[1]])
        how = f"flat copay ({basis.split(':', 1)[1]})"
    else:
        toward_deductible = min(allowed, acc["deductible_remaining"])
        coinsurance = round((allowed - toward_deductible) * benefits["coinsurance_pct"] / 100)
        member_pays = toward_deductible + coinsurance
        how = (f"${toward_deductible} toward the remaining deductible + {benefits['coinsurance_pct']}% "
               f"coinsurance on the rest")
    member_pays = min(member_pays, acc["oop_remaining"])  # can never exceed what's left of the OOP max
    return {
        "plan_id": acc["plan_id"], "service": service, "typical_allowed_amount": allowed,
        "estimated_member_cost": member_pays, "estimated_plan_pays": allowed - member_pays,
        "how_calculated": how, "deductible_remaining_before": acc["deductible_remaining"],
        "oop_remaining_before": acc["oop_remaining"],
        "disclaimer": "Estimate for an in-network service at a typical allowed amount; the final cost depends "
                      "on the actual claim.",
        "currency": "USD", "synthetic": True,
    }


def find_network_providers(plan_id: str, specialty: str, city: str | None = None, limit: int = 5) -> dict:
    """In-network providers for a plan and specialty (accepting new patients first)."""
    sql = """SELECT provider_id, name, specialty, city, accepting_new_patients FROM providers
             WHERE plan_id = ? AND specialty = ? AND in_network = 1"""
    params: list = [plan_id, specialty]
    if city:
        sql += " AND lower(city) = lower(?)"
        params.append(city)
    sql += " ORDER BY accepting_new_patients DESC, provider_id LIMIT ?"
    params.append(limit)
    with connect() as con:
        if con.execute("SELECT 1 FROM plans WHERE plan_id = ?", (plan_id,)).fetchone() is None:
            raise NotFoundError(f"Plan {plan_id} not found")
        rows = [dict(r) for r in con.execute(sql, params).fetchall()]
    for r in rows:
        r["accepting_new_patients"] = bool(r["accepting_new_patients"])
    return {"plan_id": plan_id, "specialty": specialty, "city": city, "in_network_providers": rows,
            "count": len(rows), "synthetic": True}


def lookup_formulary(plan_id: str, drug_name: str) -> dict:
    """Formulary status of a drug on a plan: tier, copay, prior auth and quantity limits."""
    drug = " ".join(drug_name.lower().split())
    with connect() as con:
        if con.execute("SELECT 1 FROM plans WHERE plan_id = ?", (plan_id,)).fetchone() is None:
            raise NotFoundError(f"Plan {plan_id} not found")
        row = con.execute(
            """SELECT drug_name, generic, tier, copay, prior_auth, quantity_limit FROM formulary
               WHERE plan_id = ? AND drug_name = ?""", (plan_id, drug)).fetchone()
    if row is None:
        return {"plan_id": plan_id, "drug_name": drug, "on_formulary": False,
                "note": "Not on this plan's formulary; the prescriber can request a formulary exception.",
                "synthetic": True}
    d = dict(row)
    return {"plan_id": plan_id, "drug_name": d["drug_name"], "on_formulary": True, "generic": bool(d["generic"]),
            "tier": d["tier"], "copay_30_day": d["copay"], "prior_auth_required": bool(d["prior_auth"]),
            "quantity_limit": d["quantity_limit"], "currency": "USD", "synthetic": True}


def compare_plans(plan_ids: list[str]) -> dict:
    """Side-by-side cost-sharing for 2-4 plans (helper for 'would another plan be cheaper?')."""
    return {"plans": [get_plan_benefits(pid) for pid in dict.fromkeys(plan_ids)], "synthetic": True}
