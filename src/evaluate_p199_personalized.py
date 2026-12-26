import numpy as np
import pandas as pd
from pathlib import Path

RAW = Path("data/raw")
REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)

students = pd.read_csv(RAW / "p199_students.csv")
courses = pd.read_csv(RAW / "p199_courses.csv")
data = pd.read_csv(RAW / "p199_interactions.csv")

data["interaction_date"] = pd.to_datetime(data["interaction_date"])
data = data.sort_values(["student_id", "interaction_date"])

# Chronological leave-one-out split
counts = data.groupby("student_id").size()
eligible = counts[counts >= 2].index
working = data[data.student_id.isin(eligible)].copy()

test = working.groupby("student_id").tail(1).copy()
train = working.drop(test.index).copy()

# Relevance definition
test["relevant"] = (
    (test["rating_1_to_5"] >= 4) &
    (test["progress_pct"] >= 60)
)

# Historical student-level preference using training data only
train["level_utility"] = (
    0.6 * train["rating_1_to_5"] / 5 +
    0.4 * train["progress_pct"] / 100
)

history = train.merge(
    courses[["course_id", "subject", "level", "tags"]],
    on="course_id",
    how="left"
)

level_profile = history.groupby(
    ["student_id", "level"]
)["level_utility"].mean()

level_profile = level_profile.groupby(level=0).transform(
    lambda x: (x - x.min()) / (x.max() - x.min())
    if x.max() > x.min() else x * 0
)

level_profile = level_profile.to_dict()

popularity = history.groupby("course_id")[
    "level_utility"
].mean().to_dict()

interest_map = students.set_index("student_id")["interest"].to_dict()

course_subject = courses.set_index("course_id")["subject"].to_dict()
course_level = courses.set_index("course_id")["level"].to_dict()

train_users = train.groupby("student_id")["course_id"].apply(set).to_dict()

def normalize(values):
    values = np.asarray(values, dtype=float)
    low, high = values.min(), values.max()
    if high == low:
        return np.zeros(len(values))
    return (values - low) / (high - low)

rank_rows = []

for row in test[test["relevant"]].itertuples():
    user = row.student_id
    actual = row.course_id
    interest = interest_map.get(user, "")

    seen = train_users.get(user, set())
    candidates = [
        cid for cid in courses.course_id
        if cid not in seen
    ]

    if actual not in candidates:
        continue

    subject_scores = [
        1.0 if course_subject.get(cid) == interest else 0.0
        for cid in candidates
    ]

    level_scores = [
        level_profile.get((user, course_level.get(cid)), 0.0)
        for cid in candidates
    ]

    pop_scores = [
        popularity.get(cid, 0.0)
        for cid in candidates
    ]

    subject_norm = normalize(subject_scores)
    level_norm = normalize(level_scores)
    pop_norm = normalize(pop_scores)

    models = {
        "Subject_Baseline": subject_norm,
        "Personalized_Level": (
            0.75 * subject_norm +
            0.20 * level_norm +
            0.05 * pop_norm
        ),
        "Personalized_No_Popularity": (
            0.80 * subject_norm +
            0.20 * level_norm
        )
    }

    for model, scores in models.items():
        order = np.lexsort((
            np.array(candidates, dtype=str),
            -pop_norm,
            -scores
        ))

        ranked = [candidates[i] for i in order]
        rank = ranked.index(actual) + 1

        ndcg = 1 / np.log2(rank + 1)

        rank_rows.append({
            "student_id": user,
            "model": model,
            "actual_course": actual,
            "rank": rank,
            "ndcg_at_10": ndcg if rank <= 10 else 0
        })

ranking = pd.DataFrame(rank_rows)

summary = (
    ranking.groupby("model")
    .agg(
        evaluated_users=("student_id", "nunique"),
        NDCG_at_10=("ndcg_at_10", "mean"),
        mean_rank=("rank", "mean")
    )
    .reset_index()
)

summary.to_csv(
    REPORTS / "p199_personalized_comparison.csv",
    index=False
)

ranking.to_csv(
    REPORTS / "p199_personalized_ranking_details.csv",
    index=False
)

print("\nPERSONALIZED P199 EVALUATION")
print("Total interactions:", len(data))
print("Training interactions:", len(train))
print("Held-out interactions:", len(test))
print("Eligible students:", len(eligible))
print("Relevant held-out interactions:", int(test.relevant.sum()))
print("Evaluated users:", ranking.student_id.nunique() if not ranking.empty else 0)

print("\nMODEL RESULTS")
print(summary.to_string(index=False))

print("\nSaved reports/p199_personalized_comparison.csv")
print("Saved reports/p199_personalized_ranking_details.csv")
