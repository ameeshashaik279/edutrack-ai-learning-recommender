import numpy as np
import pandas as pd
from pathlib import Path
from surprise import Dataset, Reader, SVD

RAW = Path("data/raw")
REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)

students = pd.read_csv(RAW / "p199_students.csv")
courses = pd.read_csv(RAW / "p199_courses.csv")
data = pd.read_csv(RAW / "p199_interactions.csv")

data["interaction_date"] = pd.to_datetime(data["interaction_date"])
data["rating_1_to_5"] = pd.to_numeric(data["rating_1_to_5"])
data["progress_pct"] = pd.to_numeric(data["progress_pct"])

data = data.sort_values(["student_id", "interaction_date"])

# Last interaction per student is held out.
counts = data.groupby("student_id").size()
eligible = counts[counts >= 2].index
working = data[data.student_id.isin(eligible)].copy()

test = working.groupby("student_id").tail(1).copy()
train = working.drop(test.index).copy()

# Relevant held-out interaction: rating >= 4 and progress >= 60.
test["relevant"] = (
    (test["rating_1_to_5"] >= 4) &
    (test["progress_pct"] >= 60)
)

train_users = train.groupby("student_id")["course_id"].apply(set).to_dict()

# Popularity score from training interactions only.
train["utility"] = (
    0.6 * train["rating_1_to_5"] / 5 +
    0.4 * train["progress_pct"] / 100
)
popularity = train.groupby("course_id")["utility"].mean().to_dict()

# Train collaborative filtering using training ratings only.
reader = Reader(rating_scale=(1, 5))
surprise_data = Dataset.load_from_df(
    train[["student_id", "course_id", "rating_1_to_5"]],
    reader
)
training_set = surprise_data.build_full_trainset()
svd = SVD(n_factors=30, n_epochs=30, random_state=42)
svd.fit(training_set)

interest_map = students.set_index("student_id")["interest"].to_dict()
course_subject = courses.set_index("course_id")["subject"].to_dict()

def normalize(values):
    values = np.asarray(values, dtype=float)
    low, high = values.min(), values.max()
    if high == low:
        return np.zeros(len(values))
    return (values - low) / (high - low)

results = []
rank_rows = []

for row in test[test["relevant"]].itertuples():
    user = row.student_id
    actual = row.course_id
    seen = train_users.get(user, set())

    candidates = [
        cid for cid in courses.course_id
        if cid not in seen
    ]

    if actual not in candidates:
        continue

    pop_scores = [popularity.get(cid, 0) for cid in candidates]
    svd_scores = [
        svd.predict(user, cid).est for cid in candidates
    ]

    interest = interest_map.get(user, "")
    content_scores = [
        1.0 if course_subject.get(cid) == interest else 0.0
        for cid in candidates
    ]

    pop_norm = normalize(pop_scores)
    svd_norm = normalize(svd_scores)
    content_norm = normalize(content_scores)

    model_scores = {
        "Popularity": pop_norm,
        "SVD": svd_norm,
        "Content": content_norm,
        "Hybrid": (
            0.35 * pop_norm +
            0.40 * svd_norm +
            0.25 * content_norm
        )
    }

    for model, scores in model_scores.items():
        order = np.lexsort((np.array(candidates, dtype=str), -pop_norm, -scores))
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

summary.to_csv(REPORTS / "p199_model_comparison.csv", index=False)
ranking.to_csv(REPORTS / "p199_ranking_details.csv", index=False)

print("\nCHRONOLOGICAL P199 EVALUATION")
print("Total interactions:", len(data))
print("Training interactions:", len(train))
print("Held-out interactions:", len(test))
print("Students eligible for split:", len(eligible))
print("Relevant held-out interactions:", int(test.relevant.sum()))
print("Evaluated users:", ranking.student_id.nunique() if not ranking.empty else 0)
print("\nMODEL RESULTS")
print(summary.to_string(index=False))
print("\nSaved reports/p199_model_comparison.csv")
print("Saved reports/p199_ranking_details.csv")

