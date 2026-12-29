"""Generator for a realistic 10,000+ respondent SYNTHETIC public opinion survey dataset."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


REGIONS_STATES = {
    "North": ["Uttar Pradesh", "Punjab", "Haryana", "Rajasthan", "Delhi"],
    "South": ["Karnataka", "Tamil Nadu", "Kerala", "Telangana", "Andhra Pradesh"],
    "East": ["West Bengal", "Odisha", "Bihar", "Jharkhand"],
    "West": ["Maharashtra", "Gujarat", "Goa", "Madhya Pradesh"],
    "Northeast": ["Assam", "Meghalaya", "Tripura"],
}

POSITIVE_FEEDBACK = [
    "Public transit reliability has improved noticeably this year and commuting feels much smoother.",
    "Digital public services saved me a lot of time; online applications are fast and transparent.",
    "Local clinics are better stocked and healthcare staff have been helpful and courteous.",
    "Great progress on renewable energy projects and cleaner neighborhood parks.",
    "Education scholarships and school upgrades are making a real positive difference.",
    "Satisfied with road repairs and street lighting upgrades in our district.",
    "Municipal grievance portal responded quickly and resolved my issue effectively.",
    "Strong focus on citizen safety and community policing has built trust locally.",
]

NEUTRAL_FEEDBACK = [
    "Overall services are acceptable, though wait times can still be improved during peak hours.",
    "Some policy changes look promising, but it is too early to judge long-term impact.",
    "Average experience with local infrastructure; maintenance is consistent but slow.",
    "Communication about new civic programs could be clearer, though the intent is reasonable.",
    "Prices have stabilized somewhat, yet household budgets remain tight for many families.",
    "Online portal works most of the time, with occasional downtime during deadlines.",
]

NEGATIVE_FEEDBACK = [
    "Rising living costs and inflation are hurting families; policy relief has been inadequate.",
    "Traffic congestion and poor road conditions make daily commuting frustrating and unsafe.",
    "Long delays at public hospitals and shortage of specialists remain serious concerns.",
    "Water supply interruptions and drainage issues persist after heavy rainfall.",
    "Slow bureaucratic processes and lack of accountability delay essential approvals.",
    "Limited job opportunities for graduates are pushing young people to relocate.",
    "Poor waste management and declining air quality require urgent government action.",
]

POLICY_PRIORITIES = [
    "Healthcare",
    "Education",
    "Jobs & Economy",
    "Infrastructure",
    "Environment",
    "Public Safety",
]

CONSUMER_CHANNELS = [
    "Digital Payments",
    "Local Retail",
    "E-Commerce",
    "Subscription Services",
    "Direct-to-Consumer",
]

LIKERT_MAP = {
    1: "Strongly Disagree",
    2: "Disagree",
    3: "Neutral",
    4: "Agree",
    5: "Strongly Agree",
}


def generate_sample_survey_csv(output_path: Path, n_rows: int = 10_500, seed: int = 42) -> Path:
    """Create a realistic synthetic public opinion survey CSV with controlled data quality noise."""
    rng = np.random.default_rng(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    regions = list(REGIONS_STATES.keys())
    region_probs = [0.26, 0.24, 0.20, 0.22, 0.08]
    chosen_regions = rng.choice(regions, size=n_rows, p=region_probs)
    chosen_states = [rng.choice(REGIONS_STATES[r]) for r in chosen_regions]

    ages = np.clip(rng.normal(loc=38, scale=13.5, size=n_rows).round().astype(int), 18, 82)
    genders = rng.choice(["Female", "Male", "Non-Binary", "Prefer not to say"], size=n_rows, p=[0.48, 0.48, 0.025, 0.015])
    education = rng.choice(
        ["High School", "Diploma", "Bachelor's", "Master's", "Doctorate"],
        size=n_rows,
        p=[0.22, 0.14, 0.36, 0.23, 0.05],
    )
    income = rng.choice(
        ["Low (<3L)", "Lower-Middle (3L-7L)", "Middle (7L-15L)", "Upper-Middle (15L-30L)", "High (>30L)"],
        size=n_rows,
        p=[0.20, 0.28, 0.30, 0.15, 0.07],
    )

    # Inject realistic demographic correlations into satisfaction
    region_effect = {"North": -0.1, "South": 0.45, "East": -0.25, "West": 0.25, "Northeast": 0.1}
    edu_effect = {"High School": -0.15, "Diploma": 0.0, "Bachelor's": 0.1, "Master's": 0.25, "Doctorate": 0.3}
    inc_effect = {
        "Low (<3L)": -0.35,
        "Lower-Middle (3L-7L)": -0.1,
        "Middle (7L-15L)": 0.1,
        "Upper-Middle (15L-30L)": 0.3,
        "High (>30L)": 0.45,
    }

    base_score = np.array([
        3.25 + region_effect[r] + edu_effect[e] + inc_effect[i]
        for r, e, i in zip(chosen_regions, education, income)
    ])
    age_effect = np.where(ages >= 55, 0.15, np.where(ages <= 25, -0.12, 0.0))
    noise = rng.normal(0, 0.85, size=n_rows)
    sat_score = np.clip(np.round(base_score + age_effect + noise, 1), 1.0, 5.0)
    sat_int = np.clip(np.round(sat_score).astype(int), 1, 5)

    trust_score = np.clip(np.round(sat_score + rng.normal(0, 0.75, size=n_rows)), 1, 5).astype(int)
    economy_outlook = np.clip(np.round(sat_score - 0.15 + rng.normal(0, 0.9, size=n_rows)), 1, 5).astype(int)
    recommend_nps = np.clip(np.round((sat_score - 1) * 2.5 + rng.normal(0, 1.3, size=n_rows)), 0, 10).astype(int)

    policy_opinion = [LIKERT_MAP[v] for v in trust_score]
    top_priority = rng.choice(POLICY_PRIORITIES, size=n_rows, p=[0.22, 0.17, 0.27, 0.15, 0.10, 0.09])

    # Multi-select priorities (delimited by ';')
    multi_priorities = [
        "; ".join(rng.choice(POLICY_PRIORITIES, size=int(rng.integers(1, 4)), replace=False))
        for _ in range(n_rows)
    ]

    consumer_pref = rng.choice(CONSUMER_CHANNELS, size=n_rows, p=[0.32, 0.20, 0.26, 0.12, 0.10])
    monthly_spend = np.round(
        np.exp(
            np.array([
                8.1 + (0.45 if inc in ("Upper-Middle (15L-30L)", "High (>30L)") else 0.0)
                - (0.35 if inc == "Low (<3L)" else 0.0)
                for inc in income
            ])
            + rng.normal(0, 0.45, size=n_rows)
        ),
        0,
    )

    # Correlated free-text feedback
    feedback: list[str] = []
    for s in sat_score:
        p = rng.random()
        if s >= 3.8:
            text = rng.choice(POSITIVE_FEEDBACK if p < 0.80 else NEUTRAL_FEEDBACK)
        elif s <= 2.4:
            text = rng.choice(NEGATIVE_FEEDBACK if p < 0.82 else NEUTRAL_FEEDBACK)
        else:
            if p < 0.55:
                text = rng.choice(NEUTRAL_FEEDBACK)
            elif p < 0.78:
                text = rng.choice(POSITIVE_FEEDBACK)
            else:
                text = rng.choice(NEGATIVE_FEEDBACK)
        feedback.append(str(text))

    # Timestamps spread over 12 months
    start_dt = datetime(2025, 1, 1)
    offsets = rng.integers(0, 365 * 24, size=n_rows)
    timestamps = [(start_dt + timedelta(hours=int(h))).strftime("%Y-%m-%d %H:%M:%S") for h in offsets]

    df = pd.DataFrame(
        {
            "respondent_id": [f"SYN-{100001 + i}" for i in range(n_rows)],
            "age": ages,
            "gender": genders,
            "region": chosen_regions,
            "state": chosen_states,
            "education": education,
            "income_group": income,
            "survey_question": "Overall, how satisfied are you with public services in your area?",
            "satisfaction_score": sat_score,
            "satisfaction_likert": [LIKERT_MAP[v] for v in sat_int],
            "trust_in_institutions": trust_score,
            "economy_outlook_score": economy_outlook,
            "nps_score": recommend_nps,
            "policy_opinion": policy_opinion,
            "top_policy_priority": top_priority,
            "selected_priorities": multi_priorities,
            "consumer_preference": consumer_pref,
            "monthly_spend_inr": monthly_spend,
            "feedback_text": feedback,
            "timestamp": timestamps,
            "data_origin": "SYNTHETIC_SAMPLE",
        }
    )

    # Inject small realistic imperfections so Cleaning & Validation modules shine immediately
    missing_sat_idx = rng.choice(n_rows, size=int(n_rows * 0.025), replace=False)
    df.loc[missing_sat_idx, "satisfaction_score"] = np.nan

    missing_inc_idx = rng.choice(n_rows, size=int(n_rows * 0.03), replace=False)
    df.loc[missing_inc_idx, "income_group"] = np.nan

    missing_fb_idx = rng.choice(n_rows, size=int(n_rows * 0.04), replace=False)
    df.loc[missing_fb_idx, "feedback_text"] = np.nan

    # Inject a few spend outliers
    outlier_idx = rng.choice(n_rows, size=25, replace=False)
    df.loc[outlier_idx, "monthly_spend_inr"] = df.loc[outlier_idx, "monthly_spend_inr"] * 12

    # Inject 45 exact duplicates
    dup_sample = df.sample(n=45, random_state=seed)
    df = pd.concat([df, dup_sample], ignore_index=True)

    df.to_csv(output_path, index=False, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    dest = Path(__file__).resolve().parent.parent / "data" / "sample_survey.csv"
    generate_sample_survey_csv(dest)
    print(f"Generated synthetic survey dataset at: {dest}")
