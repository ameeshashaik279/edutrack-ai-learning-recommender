import pandas as pd
from pathlib import Path

STUDENTS = "data/raw/p199_students.csv"
COURSES = "data/raw/p199_courses.csv"
INTERACTIONS = "data/raw/p199_interactions.csv"

students = pd.read_csv(STUDENTS)
courses = pd.read_csv(COURSES)
interactions = pd.read_csv(INTERACTIONS)

def recommend_cold_start(student_id, top_n=5):
    student = students.loc[students.student_id == student_id]

    if student.empty:
        raise ValueError("Student ID not found")

    interest = student.iloc[0]["interest"]

    recommendations = courses[
        courses["subject"] == interest
    ].copy()

    recommendations["score"] = 1.0

    return recommendations.head(top_n)

cold_students = students[
    students["cold_start"].astype(str).str.lower().isin(["true", "1", "yes"])
]

results = []

for _, student in cold_students.iterrows():
    recs = recommend_cold_start(student["student_id"])

    results.append({
        "student_id": student["student_id"],
        "interest": student["interest"],
        "recommendations": len(recs),
        "correct_subject": bool(
            (recs["subject"] == student["interest"]).all()
        )
    })

evaluation = pd.DataFrame(results)

Path("reports").mkdir(exist_ok=True)
evaluation.to_csv(
    "reports/week7_cold_start_evaluation.csv",
    index=False
)

print("Cold-start students:", len(cold_students))
print("Students evaluated:", len(evaluation))
print("Average recommendations:", round(evaluation["recommendations"].mean(), 2))
print("Subject match rate:", round(evaluation["correct_subject"].mean() * 100, 2), "%")
print("Evaluation saved: reports/week7_cold_start_evaluation.csv")
