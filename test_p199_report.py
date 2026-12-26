import pandas as pd
from src.p199_interest_recommender import recommend

students = pd.read_csv("data/raw/p199_students.csv")
rows = []

for _, student in students.iterrows():
    try:
        result = recommend(student["student_id"], 5)
        rows.append({
            "student_id": student["student_id"],
            "interest": student["interest"],
            "cold_start": student["cold_start"],
            "recommendations": len(result),
            "status": "SUCCESS" if len(result) else "NO_CONTENT"
        })
    except Exception:
        rows.append({
            "student_id": student["student_id"],
            "interest": student["interest"],
            "cold_start": student["cold_start"],
            "recommendations": 0,
            "status": "ERROR"
        })

report = pd.DataFrame(rows)
report.to_csv("reports/p199_recommendation_test.csv", index=False)
print(report.groupby(["interest", "status"]).size().to_string())
print("\nSaved: reports/p199_recommendation_test.csv")
