from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CLEAN_PATH = DATA_DIR / "student_placement_clean.csv"
FEATURE_PATH = DATA_DIR / "student_placement_features.csv"


def load_clean_data(path=CLEAN_PATH):
    return pd.read_csv(path)


def engineer_features(df):
    df = df.copy()
    df["academic_index"] = (
        df["cgpa"] * 0.35
        + df["puc_percentage"] * 0.18 / 10
        + df["ssc_percentage"] * 0.12 / 10
        + df["aptitude_score"] * 0.25 / 10
        + df["english_score"] * 0.10 / 10
    )
    df["experience_index"] = (
        df["internship_months"] * 0.30
        + df["projects_count"] * 0.20
        + df["mentoring_sessions_attended"] * 0.18
        + df["hours_studied_per_week"] * 0.12
        + df["extra_curricular"] * 0.10
    )
    df["skill_balance"] = (
        df["technical_skills_score"] * 0.55 + df["soft_skills_score"] * 0.45
    )
    df["attendance_flag"] = (df["attendance_rate"] >= 85).astype(int)
    df["high_tier"] = df["college_tier"].isin(["Tier 1"]).astype(int)
    stem_branches = ["Computer Science", "Information Technology", "Electronics", "Electrical", "Mechanical", "Civil"]
    df["stem_branch"] = df["branch"].isin(stem_branches).astype(int)
    df["extra_activities"] = (df["extra_curricular"] >= 3).astype(int)
    df["work_ratio"] = df["internship_months"] / (df["projects_count"] + 1)
    df["study_intensity"] = df["hours_studied_per_week"] * df["attendance_rate"] / 100
    df["age_bucket"] = pd.cut(
        df["age"],
        bins=[16, 19, 21, 23, 26],
        labels=["18-19", "20-21", "22-23", "24-26"],
        include_lowest=True,
    ).astype(str)
    df["degree_level"] = df["degree"].replace({"B.Tech": "Technical", "B.Sc": "Science", "BCA": "Computing", "BBA": "Business"})

    feature_columns = [
        "student_id",
        "gender",
        "age",
        "age_bucket",
        "college_tier",
        "degree",
        "degree_level",
        "branch",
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
        "academic_index",
        "experience_index",
        "skill_balance",
        "attendance_flag",
        "high_tier",
        "stem_branch",
        "extra_activities",
        "work_ratio",
        "study_intensity",
        "placed_within_6_months",
    ]
    return df[feature_columns]


def save_features(df, path=FEATURE_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def main():
    df_clean = load_clean_data()
    df_features = engineer_features(df_clean)
    save_features(df_features)
    print(f"Engineered dataset saved to {FEATURE_PATH} with {len(df_features.columns)} columns.")


if __name__ == "__main__":
    main()
