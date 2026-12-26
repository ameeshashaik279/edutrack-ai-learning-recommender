import pandas as pd
from src.p199_interest_recommender import recommend

students = pd.read_csv("data/raw/p199_students.csv")

success = 0
no_content = 0
errors = 0

for _, row in students.iterrows():
    try:
        result = recommend(row["student_id"], 5)
        if len(result) > 0:
            success += 1
        else:
            no_content += 1
    except Exception:
        errors += 1

print("\n===== FINAL TEST =====")
print("Total students:", len(students))
print("Success:", success)
print("No content:", no_content)
print("Errors:", errors)
