import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 1200


def generate_dataset(n=N):
    hours_studied = np.clip(RNG.normal(15, 7, n), 0, 40)
    attendance_pct = np.clip(RNG.normal(80, 12, n), 40, 100)
    previous_score = np.clip(RNG.normal(65, 15, n), 0, 100)
    sleep_hours = np.clip(RNG.normal(7, 1.3, n), 4, 10)
    extracurricular = RNG.integers(0, 5, n)
    parental_support = RNG.integers(0, 3, n)
    internet_access = RNG.binomial(1, 0.85, n)
    study_group = RNG.binomial(1, 0.4, n)

    # Underlying "true" relationship (nonlinear-ish, with noise)
    final_score = (
        10  # intercept
        + 0.55 * hours_studied
        + 0.22 * attendance_pct
        + 0.20 * previous_score
        + 1.2 * sleep_hours
        + 1.0 * extracurricular
        + 2.0 * parental_support
        + 1.5 * internet_access
        + 1.8 * study_group
        - 0.015 * (hours_studied - 20) ** 2  # diminishing returns / burnout
        + RNG.normal(0, 9, n)
    )

    final_score = np.clip(final_score, 0, 100)
    passed = (final_score >= 50).astype(int)

    df = pd.DataFrame(
        {
            "hours_studied": hours_studied.round(1),
            "attendance_pct": attendance_pct.round(1),
            "previous_score": previous_score.round(1),
            "sleep_hours": sleep_hours.round(1),
            "extracurricular": extracurricular,
            "parental_support": parental_support,
            "internet_access": internet_access,
            "study_group": study_group,
            "final_score": final_score.round(1),
            "passed": passed,
        }
    )
    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_path = "data/student_data.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    print(df.describe())
