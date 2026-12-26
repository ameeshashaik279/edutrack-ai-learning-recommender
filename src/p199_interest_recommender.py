import pandas as pd

STUDENTS = "data/raw/p199_students.csv"
ENGAGEMENT = "data/raw/aiml_content_engagement.csv"

INTEREST_MAP = {
    "Maths": ["Mathematics"],
    "Science": ["Chemistry", "Physics"],
    "Python": ["Python Programming"],
    "English": ["English Grammar"],
    "Data": ["Data Science"],
    "Design": ["Design Thinking"],
    "Finance": ["Finance"],
    "Cloud": []
}

def recommend(student_id, top_n=5):
    students = pd.read_csv(STUDENTS)
    engagement = pd.read_csv(ENGAGEMENT)

    student = students[students.student_id == student_id]

    if student.empty:
        raise ValueError("Student ID not found")

    interest = student.iloc[0]["interest"]
    subjects = INTEREST_MAP.get(interest, [])

    if not subjects:
        print(f"No directly mapped content available for interest: {interest}")
        return pd.DataFrame()

    catalogue = (
        engagement[engagement.subject.isin(subjects)]
        .groupby(["subject", "content_type"])
        .agg(
            avg_engagement=("engagement_score", "mean"),
            completion_rate=("completed", "mean"),
            interactions=("engagement_id", "count")
        )
        .reset_index()
        .sort_values(
            ["avg_engagement", "completion_rate", "interactions"],
            ascending=False
        )
        .head(top_n)
    )

    print(f"\nStudent: {student_id}")
    print(f"Interest: {interest}")
    print(f"Cold start: {student.iloc[0]['cold_start']}")
    print("\nRecommendations:")
    print(catalogue.to_string(index=False))
    return catalogue

if __name__ == "__main__":
    recommend("STU0001", 5)
