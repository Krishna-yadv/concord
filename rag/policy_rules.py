"""
Concord — KYC Policy Rules

WHAT THIS FILE IS:
A realistic set of KYC (Know Your Customer) policy rules that a
financial institution would use when onboarding a new applicant.

WHY THIS EXISTS:
This is the "knowledge base" your RAG layer searches at decision time.
When the contradiction agent is unsure whether a mismatch is actually
a policy violation (e.g. is a 3-year age gap suspicious or just a
data entry error?), it retrieves the relevant rule here and uses it
to make a grounded, policy-backed decision.

This is what makes your RAG "agentic" — the agent decides WHEN to
retrieve and WHAT to query, rather than always retrieving on every
step regardless of need.

INTERVIEW TALKING POINT:
"The RAG layer isn't decorative — the contradiction agent only triggers
a retrieval when its confidence in a verdict is below a threshold. That
way the pipeline doesn't waste tokens fetching policy context for
obvious clean cases, but always grounds borderline decisions in the
actual policy document."

FORMAT:
Each rule is a dict with:
- rule_id   : unique identifier
- category  : which field/topic this rule governs
- rule_text : the actual policy statement (what gets embedded + retrieved)
- severity  : how serious a violation of this rule is
"""

KYC_POLICY_RULES = [
    # --- Age rules ---
    {
        "rule_id": "AGE_001",
        "category": "age_eligibility",
        "rule_text": (
            "An applicant must be at least 18 years of age at the time "
            "of account opening. The date of birth on the application form "
            "must match the date of birth on the submitted government-issued "
            "ID document exactly. A discrepancy of more than 365 days between "
            "the two sources is classified as a high-risk age mismatch and "
            "requires manual review before approval."
        ),
        "severity": "high",
    },
    {
        "rule_id": "AGE_002",
        "category": "age_eligibility",
        "rule_text": (
            "If the applicant's stated date of birth implies an age greater "
            "than 80 years, enhanced due diligence is required. The applicant "
            "must provide a secondary proof of age document in addition to the "
            "primary government ID."
        ),
        "severity": "medium",
    },

    # --- Identity / name rules ---
    {
        "rule_id": "NAME_001",
        "category": "identity_verification",
        "rule_text": (
            "The full name on the application form must match the full name on "
            "the government-issued ID document. Minor spelling variations of up "
            "to 2 characters are acceptable (e.g. initials vs full name). "
            "A last name mismatch or a first name mismatch of more than 2 "
            "characters is classified as a medium-risk identity discrepancy "
            "and must be flagged for review."
        ),
        "severity": "medium",
    },
    {
        "rule_id": "NAME_002",
        "category": "identity_verification",
        "rule_text": (
            "Nicknames or shortened name variants are not acceptable on the "
            "application form. The name must match the legal name as it appears "
            "on the government-issued ID. If the names differ by more than an "
            "acceptable minor variation, the application must be held pending "
            "clarification from the applicant."
        ),
        "severity": "medium",
    },

    # --- Address rules ---
    {
        "rule_id": "ADDR_001",
        "category": "address_verification",
        "rule_text": (
            "The residential address provided on the application must match "
            "the address on the submitted proof-of-address document. A complete "
            "street address mismatch — where neither the street name nor the "
            "city match — is classified as a high-risk address discrepancy. "
            "Minor formatting differences (e.g. 'Road' vs 'Rd') are acceptable."
        ),
        "severity": "high",
    },
    {
        "rule_id": "ADDR_002",
        "category": "address_verification",
        "rule_text": (
            "PO Box addresses are not acceptable as a primary residential "
            "address for KYC purposes. The applicant must provide a physical "
            "street address. If a PO Box is detected as the primary address, "
            "the application must be flagged for address clarification."
        ),
        "severity": "medium",
    },

    # --- Income and occupation rules ---
    {
        "rule_id": "INC_001",
        "category": "income_verification",
        "rule_text": (
            "The declared annual income must be consistent with the stated "
            "occupation. Applications where the declared income exceeds the "
            "95th percentile for the stated occupation category are flagged "
            "as medium-risk income inconsistency. For example, a delivery "
            "executive declaring an annual income above INR 800,000, or a "
            "retail associate declaring above INR 600,000, requires income "
            "proof documentation before approval."
        ),
        "severity": "medium",
    },
    {
        "rule_id": "INC_002",
        "category": "income_verification",
        "rule_text": (
            "For high-value accounts (declared annual income above INR 1,500,000), "
            "the applicant must submit supporting income documentation such as "
            "the last 3 months of salary slips or the most recent Income Tax "
            "Return (ITR). Applications above this threshold without supporting "
            "documents are classified as high-risk."
        ),
        "severity": "high",
    },

    # --- Photo / liveness rules ---
    {
        "rule_id": "PHOTO_001",
        "category": "photo_verification",
        "rule_text": (
            "The applicant's verification photo must reflect an apparent age "
            "consistent with the date of birth on the submitted ID document. "
            "If the estimated age from the photo differs from the ID-stated age "
            "by more than 15 years, the case is classified as a high-risk photo "
            "mismatch, which may indicate use of another person's identity or "
            "a fraudulently obtained ID document."
        ),
        "severity": "high",
    },
    {
        "rule_id": "PHOTO_002",
        "category": "photo_verification",
        "rule_text": (
            "Photos showing signs of digital manipulation, inconsistent lighting "
            "across facial regions, or metadata indicating the image was captured "
            "more than 6 months before the application date are classified as "
            "medium-risk tamper signals and require a fresh liveness check."
        ),
        "severity": "medium",
    },

    # --- General fraud risk rules ---
    {
        "rule_id": "FRAUD_001",
        "category": "fraud_risk",
        "rule_text": (
            "Any application with two or more individual risk flags — regardless "
            "of severity — must be escalated to the fraud review team and cannot "
            "be auto-approved by any automated system. A single high-severity flag "
            "alone is also sufficient grounds for mandatory human review."
        ),
        "severity": "high",
    },
    {
        "rule_id": "FRAUD_002",
        "category": "fraud_risk",
        "rule_text": (
            "Applications where the same photo, address, or ID number has been "
            "submitted under a different name within the past 90 days are "
            "classified as critical-risk duplicate identity fraud and must be "
            "immediately rejected and reported to the compliance team."
        ),
        "severity": "critical",
    },
]