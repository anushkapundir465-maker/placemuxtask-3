import random
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "raw_student_records.csv"
CLEAN_PATH = DATA_DIR / "student_placement_clean.csv"


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate_synthetic_data(n=5500, random_state=42):
    np.random.seed(random_state)
    random.seed(random_state)
    genders = ["Male", "Female", "Non-binary"]
    tiers = ["Tier 1", "Tier 2", "Tier 3"]
    degrees = ["B.Tech", "B.Sc", "BCA", "BBA"]
    branches = [
        "Computer Science",
        "Information Technology",
        "Electronics",
        "Mechanical",
        "Civil",
        "Electrical",
        "Business Analytics",
        "Mathematics",
    ]

    sample = []
    for student_id in range(1, n + 1):
        gender = np.random.choice(genders, p=[0.48, 0.48, 0.04])
        college_tier = np.random.choice(tiers, p=[0.25, 0.45, 0.30])
        degree = np.random.choice(degrees, p=[0.50, 0.20, 0.18, 0.12])
        branch = np.random.choice(branches)
        age = int(np.clip(np.random.normal(21, 1.7), 18, 26))
        cgpa = float(np.clip(np.random.normal(7.1 + 0.4 * (tiers.index(college_tier) == 0), 0.9), 5.0, 10.0))
        ssc_percentage = float(np.clip(np.random.normal(78 + 2 * tiers.index(college_tier), 10), 55, 100))
        puc_percentage = float(np.clip(np.random.normal(75 + 2 * tiers.index(college_tier), 10), 55, 100))
        attendance_rate = float(np.clip(np.random.normal(82 + 3 * (cgpa > 7.5), 9), 55, 100))
        internship_months = int(np.clip(np.random.poisson(2 + (cgpa - 6.5) * 0.7), 0, 12))
        projects_count = int(np.clip(np.random.poisson(2 + 0.15 * internship_months), 0, 8))
        extra_curricular = int(np.clip(np.random.poisson(1.5), 0, 5))
        soft_skills_score = float(np.clip(np.random.normal(72 + 4 * extra_curricular, 12), 30, 100))
        technical_skills_score = float(np.clip(np.random.normal(70 + 2 * internship_months, 14), 30, 100))
        aptitude_score = float(np.clip(np.random.normal(68 + 0.8 * projects_count, 14), 30, 100))
        english_score = float(np.clip(np.random.normal(70 + 0.5 * extra_curricular, 13), 30, 100))
        hours_studied_per_week = float(np.clip(np.random.normal(18 + 3 * (cgpa > 7.5), 7), 5, 45))
        mentoring_sessions_attended = int(np.clip(np.random.poisson(1.2 + 0.2 * extra_curricular), 0, 8))
        placement_safety = (
            0.25 * (cgpa - 7.0)
            + 0.18 * ((ssc_percentage + puc_percentage) / 2 - 70) / 10
            + 0.20 * (technical_skills_score - 65) / 10
            + 0.15 * (soft_skills_score - 60) / 10
            + 0.12 * attendance_rate / 100
            + 0.10 * internship_months / 12
            + 0.08 * projects_count / 5
            + 0.08 * mentoring_sessions_attended / 5
            - 0.15 * (age - 21) / 4
        )
        placement_prob = sigmoid(placement_safety * 2.0 - 0.4 * (tiers.index(college_tier) == 2))
        placed_within_6_months = int(np.random.rand() < placement_prob)

        sample.append(
            {
                "student_id": student_id,
                "gender": gender,
                "age": age,
                "college_tier": college_tier,
                "degree": degree,
                "branch": branch,
                "cgpa": round(cgpa, 2),
                "ssc_percentage": round(ssc_percentage, 1),
                "puc_percentage": round(puc_percentage, 1),
                "attendance_rate": round(attendance_rate, 1),
                "internship_months": internship_months,
                "projects_count": projects_count,
                "extra_curricular": extra_curricular,
                "soft_skills_score": round(soft_skills_score, 1),
                "technical_skills_score": round(technical_skills_score, 1),
                "aptitude_score": round(aptitude_score, 1),
                "english_score": round(english_score, 1),
                "hours_studied_per_week": round(hours_studied_per_week, 1),
                "mentoring_sessions_attended": mentoring_sessions_attended,
                "placed_within_6_months": placed_within_6_months,
            }
        )

    df = pd.DataFrame(sample)
    for col in ["cgpa", "attendance_rate", "technical_skills_score", "soft_skills_score", "aptitude_score", "english_score"]:
        missing_mask = np.random.rand(len(df)) < 0.02
        df.loc[missing_mask, col] = np.nan

    for col in ["college_tier", "degree", "branch"]:
        missing_mask = np.random.rand(len(df)) < 0.01
        df.loc[missing_mask, col] = np.nan

    return df


def load_raw_data(path=RAW_PATH):
    if path.exists():
        return pd.read_csv(path)
    df = generate_synthetic_data()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def clean_data(df):
    df = df.copy()
    df = df.drop_duplicates(subset=["student_id"])
    df["gender"] = df["gender"].fillna("Male").astype(str)
    df["college_tier"] = df["college_tier"].fillna("Tier 3").astype(str)
    df["degree"] = df["degree"].fillna("B.Tech").astype(str)
    df["branch"] = df["branch"].fillna("Computer Science").astype(str)
    numeric = [
        "age",
        "cgpa",
        "ssc_percentage",
        "puc_percentage",
        "attendance_rate",
        "internship_months",
        "projects_count",
        "extra_curricular",
        "soft_skills_score",
        "technical_skills_score",
        "aptitude_score",
        "english_score",
        "hours_studied_per_week",
        "mentoring_sessions_attended",
    ]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

    df["cgpa"] = df["cgpa"].clip(5.0, 10.0)
    df["attendance_rate"] = df["attendance_rate"].clip(50.0, 100.0)
    df["technical_skills_score"] = df["technical_skills_score"].clip(30.0, 100.0)
    df["soft_skills_score"] = df["soft_skills_score"].clip(30.0, 100.0)
    df["aptitude_score"] = df["aptitude_score"].clip(30.0, 100.0)
    df["english_score"] = df["english_score"].clip(30.0, 100.0)
    df["ssc_percentage"] = df["ssc_percentage"].clip(50.0, 100.0)
    df["puc_percentage"] = df["puc_percentage"].clip(50.0, 100.0)
    df["student_id"] = df["student_id"].astype(int)
    df["placed_within_6_months"] = df["placed_within_6_months"].astype(int)
    return df


def save_clean_data(df, path=CLEAN_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def main():
    df = load_raw_data()
    df_clean = clean_data(df)
    save_clean_data(df_clean)
    print(f"Raw data loaded with {len(df):,} records.")
    print(f"Clean dataset saved to {CLEAN_PATH}.")


if __name__ == "__main__":
    main()
