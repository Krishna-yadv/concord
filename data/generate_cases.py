"""
Concord — synthetic KYC case generator.

Generates believable applicant "cases" with three independent evidence
sources (application text, ID document, photo descriptor), and labels
each case as CLEAN or CONTRADICTED (with the specific mismatched field).

This is the ground truth your agents will be tested against in week 5.
"""

import json
import random
from dataclasses import dataclass, asdict
from datetime import date, timedelta
from pathlib import Path

from faker import Faker

fake = Faker("en_IN")  # Indian locale fits your context; swap if needed
random.seed(42)

OCCUPATIONS_BY_INCOME_BAND = {
    "low":    ["Delivery Executive", "Retail Associate", "Data Entry Clerk", "Security Guard"],
    "mid":    ["Software Engineer", "Accountant", "Sales Manager", "Teacher"],
    "high":   ["Senior Software Engineer", "Doctor", "Chartered Accountant", "Investment Analyst"],
}
INCOME_RANGES = {
    "low": (180000, 400000),
    "mid": (500000, 1200000),
    "high": (1500000, 4500000),
}

CONTRADICTION_TYPES = [
    "age_mismatch",       # text DOB vs ID DOB disagree
    "address_mismatch",   # text address vs ID address disagree
    "name_mismatch",      # text name vs ID name disagree (typo-level, not random)
    "income_occupation_mismatch",  # claimed income wildly inconsistent with claimed occupation
    "photo_age_mismatch", # photo apparent age vs ID DOB disagree
]


@dataclass
class Case:
    case_id: str
    label: str                  # "clean" or "contradicted"
    contradiction_type: str     # one of CONTRADICTION_TYPES, or "none"
    application_text: str       # what the applicant typed in the form
    id_document_text: str       # what the ID document (OCR) says
    photo_descriptor: dict      # stand-in for a real vision-model output
    ground_truth_fields: dict   # the "true" underlying fields, for debugging/eval


def _random_dob(min_age=18, max_age=65):
    age = random.randint(min_age, max_age)
    today = date.today()
    return today.replace(year=today.year - age) - timedelta(days=random.randint(0, 364))


def _make_clean_case(case_id: str) -> Case:
    band = random.choice(list(INCOME_RANGES.keys()))
    name = fake.name()
    dob = _random_dob()
    address = fake.address().replace("\n", ", ")
    occupation = random.choice(OCCUPATIONS_BY_INCOME_BAND[band])
    income = random.randint(*INCOME_RANGES[band])
    apparent_age = today_age(dob)

    application_text = (
        f"Name: {name}\n"
        f"Date of birth: {dob.isoformat()}\n"
        f"Current address: {address}\n"
        f"Occupation: {occupation}\n"
        f"Declared annual income: INR {income:,}\n"
        f"Purpose of account: Savings account for salary deposits."
    )
    id_document_text = (
        f"GOVERNMENT ID CARD\n"
        f"Name: {name}\n"
        f"DOB: {dob.strftime('%d/%m/%Y')}\n"
        f"Address: {address}\n"
        f"ID No: {fake.bothify('??######')}"
    )
    photo_descriptor = {
        "apparent_age_range": [max(18, apparent_age - 3), apparent_age + 3],
        "tamper_signals": [],
        "face_match_confidence": round(random.uniform(0.88, 0.99), 2),
    }
    ground_truth_fields = {
        "name": name, "dob": dob.isoformat(), "address": address,
        "occupation": occupation, "income": income,
    }
    return Case(case_id, "clean", "none", application_text, id_document_text,
                photo_descriptor, ground_truth_fields)


def today_age(dob: date) -> int:
    today = date.today()
    return today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))


def _make_contradicted_case(case_id: str) -> Case:
    base = _make_clean_case(case_id)
    ctype = random.choice(CONTRADICTION_TYPES)

    if ctype == "age_mismatch":
        wrong_dob = _random_dob(min_age=18, max_age=65)
        base.id_document_text = base.id_document_text.replace(
            base.ground_truth_fields["dob"][8:10] + "/" +
            base.ground_truth_fields["dob"][5:7] + "/" +
            base.ground_truth_fields["dob"][0:4],
            wrong_dob.strftime("%d/%m/%Y"),
        )
        base.ground_truth_fields["id_dob_actually_says"] = wrong_dob.isoformat()

    elif ctype == "address_mismatch":
        wrong_address = fake.address().replace("\n", ", ")
        base.id_document_text = base.id_document_text.replace(
            base.ground_truth_fields["address"], wrong_address
        )
        base.ground_truth_fields["id_address_actually_says"] = wrong_address

    elif ctype == "name_mismatch":
        # plausible typo/variant, not a totally random name (more realistic + harder)
        name_parts = base.ground_truth_fields["name"].split()
        if len(name_parts) > 1:
            name_parts[-1] = fake.last_name()
        wrong_name = " ".join(name_parts)
        base.id_document_text = base.id_document_text.replace(
            base.ground_truth_fields["name"], wrong_name
        )
        base.ground_truth_fields["id_name_actually_says"] = wrong_name

    elif ctype == "income_occupation_mismatch":
        # claimed income jumps to "high" band while occupation stays "low" band
        low_occupation = random.choice(OCCUPATIONS_BY_INCOME_BAND["low"])
        high_income = random.randint(*INCOME_RANGES["high"])
        base.application_text = base.application_text.replace(
            f"Occupation: {base.ground_truth_fields['occupation']}",
            f"Occupation: {low_occupation}",
        )
        import re
        base.application_text = re.sub(
            r"Declared annual income: INR [\d,]+",
            f"Declared annual income: INR {high_income:,}",
            base.application_text,
        )
        base.ground_truth_fields["occupation"] = low_occupation
        base.ground_truth_fields["income"] = high_income

    elif ctype == "photo_age_mismatch":
        real_age = today_age(date.fromisoformat(base.ground_truth_fields["dob"]))
        fake_apparent = real_age + random.choice([-25, -20, 20, 25])
        fake_apparent = max(18, fake_apparent)
        base.photo_descriptor["apparent_age_range"] = [fake_apparent - 3, fake_apparent + 3]
        base.photo_descriptor["tamper_signals"] = []  # mismatch is purely in age, no overt tampering

    base.label = "contradicted"
    base.contradiction_type = ctype
    return base


def generate_dataset(n_clean=60, n_contradicted=60, out_path="cases.jsonl"):
    cases = []
    for i in range(n_clean):
        cases.append(_make_clean_case(f"clean_{i:03d}"))
    for i in range(n_contradicted):
        cases.append(_make_contradicted_case(f"contra_{i:03d}"))
    random.shuffle(cases)

    out_file = Path(__file__).parent / out_path
    with open(out_file, "w") as f:
        for c in cases:
            f.write(json.dumps(asdict(c)) + "\n")

    print(f"Generated {len(cases)} cases -> {out_file}")
    print(f"  clean: {n_clean}, contradicted: {n_contradicted}")
    by_type = {}
    for c in cases:
        by_type[c.contradiction_type] = by_type.get(c.contradiction_type, 0) + 1
    print("  contradiction type breakdown:", by_type)
    return cases


if __name__ == "__main__":
    generate_dataset(n_clean=60, n_contradicted=60)