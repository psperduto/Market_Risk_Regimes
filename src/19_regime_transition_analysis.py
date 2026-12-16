"""
19 — Empirical Regime Transition Dynamics

Analyze historical threshold crossings and persistence
of filtered Student-t HMM regime classifications.

This is descriptive analysis, not transition forecasting.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/processed/spy_student_t_hmm_filtered.parquet"
PARAMS = ROOT / "data/processed/spy_student_t_hmm_parameters.csv"
TRANSITIONS = ROOT / "data/processed/spy_student_t_hmm_transitions.csv"

OUTPUT = ROOT / "results"
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(INPUT)

df["session_date"] = pd.to_datetime(df["session_date"])
df = df.sort_values("session_date").reset_index(drop=True)

df["p_high"] = df["t_p_high_filtered"]
df["regime"] = np.where(df["p_high"] >= 0.5, 1, 0)

P = pd.read_csv(TRANSITIONS, index_col=0)
P = P.loc[["Low", "High"], ["Low", "High"]].to_numpy()

print("=" * 70)
print("EMPIRICAL REGIME TRANSITION DYNAMICS")
print("=" * 70)

print(f"\nObservations: {len(df):,}")
print(
    f"Period: {df['session_date'].min().date()} "
    f"to {df['session_date'].max().date()}"
)

# --------------------------------------------------
# 1. Empirical classification transitions
# --------------------------------------------------

previous = df["regime"].shift(1)

valid = previous.notna()

transition_counts = pd.crosstab(
    previous[valid].astype(int),
    df.loc[valid, "regime"]
)

transition_counts = transition_counts.reindex(
    index=[0, 1],
    columns=[0, 1],
    fill_value=0
)

transition_rates = transition_counts.div(
    transition_counts.sum(axis=1),
    axis=0
)

transition_counts.index = ["Low", "High"]
transition_counts.columns = ["Low", "High"]

transition_rates.index = ["Low", "High"]
transition_rates.columns = ["Low", "High"]

print("\n" + "=" * 70)
print("EMPIRICAL CLASSIFICATION TRANSITION COUNTS")
print("=" * 70)

print(transition_counts.to_string())

print("\nEMPIRICAL CLASSIFICATION TRANSITION RATES")
print(transition_rates.round(5).to_string())

print("\nFITTED LATENT TRANSITION MATRIX")
print(np.round(P, 6))

transition_counts.to_csv(
    OUTPUT / "classification_transition_counts.csv"
)

transition_rates.to_csv(
    OUTPUT / "classification_transition_rates.csv"
)

# --------------------------------------------------
# 2. Identify classification changes
# --------------------------------------------------

df["previous_regime"] = df["regime"].shift(1)

df["classification_change"] = (
    df["regime"] != df["previous_regime"]
)

df.loc[0, "classification_change"] = False

changes = df[df["classification_change"]].copy()

changes["transition_type"] = np.where(
    changes["regime"] == 1,
    "Low to High",
    "High to Low"
)

changes["previous_p_high"] = (
    df["p_high"].shift(1).loc[changes.index].to_numpy()
)

changes["probability_change"] = (
    changes["p_high"] - changes["previous_p_high"]
)

print("\n" + "=" * 70)
print("CLASSIFICATION CHANGES")
print("=" * 70)

print(f"Total changes: {len(changes)}")

print(
    changes["transition_type"]
    .value_counts()
    .to_string()
)

# --------------------------------------------------
# 3. Probability behavior at crossings
# --------------------------------------------------

crossing_summary = (
    changes.groupby("transition_type")
    .agg(
        count=("transition_type", "size"),
        mean_previous_probability=("previous_p_high", "mean"),
        mean_new_probability=("p_high", "mean"),
        median_probability_change=("probability_change", "median"),
        mean_absolute_probability_change=(
            "probability_change",
            lambda x: x.abs().mean()
        ),
        mean_daily_return=("log_return", "mean"),
        mean_absolute_daily_return=(
            "log_return",
            lambda x: x.abs().mean()
        )
    )
)

print("\n" + "=" * 70)
print("PROBABILITY BEHAVIOR AT CLASSIFICATION CROSSINGS")
print("=" * 70)

print(crossing_summary.round(5).to_string())

crossing_summary.to_csv(
    OUTPUT / "classification_crossing_summary.csv"
)

# --------------------------------------------------
# 4. Episode duration analysis
# --------------------------------------------------

df["episode_id"] = (
    df["regime"] != df["regime"].shift()
).cumsum()

episodes = (
    df.groupby("episode_id")
    .agg(
        regime=("regime", "first"),
        start_date=("session_date", "first"),
        end_date=("session_date", "last"),
        duration=("regime", "size"),
        mean_high_probability=("p_high", "mean"),
        min_high_probability=("p_high", "min"),
        max_high_probability=("p_high", "max")
    )
    .reset_index(drop=True)
)

episodes["regime_name"] = np.where(
    episodes["regime"] == 1,
    "High",
    "Low"
)

# The first and last episodes can be truncated
# by the available sample boundaries.
episodes["boundary_censored"] = False

episodes.loc[
    [episodes.index[0], episodes.index[-1]],
    "boundary_censored"
] = True

duration_summary = (
    episodes.groupby("regime_name")["duration"]
    .describe()
)

print("\n" + "=" * 70)
print("EMPIRICAL CLASSIFICATION EPISODE DURATIONS")
print("=" * 70)

print(duration_summary.round(3).to_string())

print("\nFITTED LATENT EXPECTED DURATIONS")

for j, name in enumerate(["Low", "High"]):

    expected = 1 / (1 - P[j, j])

    print(f"{name}: {expected:.3f} trading days")

episodes.to_csv(
    OUTPUT / "classification_episodes.csv",
    index=False
)

duration_summary.to_csv(
    OUTPUT / "classification_duration_summary.csv"
)

# --------------------------------------------------
# 5. Short episodes and immediate reversals
# --------------------------------------------------

complete = episodes[
    ~episodes["boundary_censored"]
].copy()

short_summary = (
    complete.groupby("regime_name")
    .agg(
        episodes=("duration", "size"),
        one_day_episodes=(
            "duration",
            lambda x: int((x == 1).sum())
        ),
        episodes_le_3_days=(
            "duration",
            lambda x: int((x <= 3).sum())
        ),
        episodes_le_5_days=(
            "duration",
            lambda x: int((x <= 5).sum())
        ),
        median_duration=("duration", "median")
    )
)

print("\n" + "=" * 70)
print("SHORT CLASSIFICATION EPISODES")
print("=" * 70)

print(short_summary.to_string())

short_summary.to_csv(
    OUTPUT / "short_classification_episodes.csv"
)

# --------------------------------------------------
# 6. Probability paths around crossings
# --------------------------------------------------

WINDOW = 5
event_rows = []

for event_id, (idx, event) in enumerate(changes.iterrows()):

    for offset in range(-WINDOW, WINDOW + 1):

        j = idx + offset

        if j < 0 or j >= len(df):
            continue

        event_rows.append({
            "event_id": event_id,
            "transition_type": event["transition_type"],
            "event_date": event["session_date"],
            "relative_day": offset,
            "p_high": df.loc[j, "p_high"],
            "log_return": df.loc[j, "log_return"]
        })

event_study = pd.DataFrame(event_rows)

# Require complete 11-day windows for comparison.
complete_events = (
    event_study.groupby("event_id")["relative_day"]
    .nunique()
)

complete_ids = complete_events[
    complete_events == 2 * WINDOW + 1
].index

event_study = event_study[
    event_study["event_id"].isin(complete_ids)
].copy()

event_summary = (
    event_study.groupby(
        ["transition_type", "relative_day"]
    )
    .agg(
        events=("p_high", "size"),
        mean_p_high=("p_high", "mean"),
        median_p_high=("p_high", "median"),
        mean_abs_return=(
            "log_return",
            lambda x: x.abs().mean()
        )
    )
    .reset_index()
)

print("\n" + "=" * 70)
print("AVERAGE PROBABILITY PATH AROUND CLASSIFICATION CHANGES")
print("=" * 70)

print(event_summary.round(4).to_string(index=False))

event_study.to_csv(
    OUTPUT / "classification_event_study.csv",
    index=False
)

event_summary.to_csv(
    OUTPUT / "classification_event_summary.csv",
    index=False
)

# --------------------------------------------------
# 7. Annual classification change counts
# --------------------------------------------------

changes["year"] = changes["session_date"].dt.year

annual_changes = pd.crosstab(
    changes["year"],
    changes["transition_type"]
)

annual_changes["total_changes"] = (
    annual_changes.sum(axis=1)
)

print("\n" + "=" * 70)
print("ANNUAL CLASSIFICATION CHANGES")
print("=" * 70)

print(annual_changes.to_string())

annual_changes.to_csv(
    OUTPUT / "annual_classification_changes.csv"
)

# --------------------------------------------------
# 8. Save crossing observations
# --------------------------------------------------

changes[
    [
        "session_date",
        "transition_type",
        "log_return",
        "previous_p_high",
        "p_high",
        "probability_change"
    ]
].to_csv(
    OUTPUT / "classification_crossing_dates.csv",
    index=False
)

print("\nSaved transition analysis files to:")
print(OUTPUT)
