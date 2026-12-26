import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="EduTrack LMS",
    page_icon="??",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[1]
students = pd.read_csv(ROOT / "data/raw/p199_students.csv")
courses = pd.read_csv(ROOT / "data/raw/p199_courses.csv")
interactions = pd.read_csv(ROOT / "data/raw/p199_interactions.csv")

st.title("?? EduTrack – AI Learning Recommendation System")
st.caption("Personalized learning recommendations for students")

student_id = st.selectbox(
    "Select Student",
    students["student_id"].tolist()
)

student = students[students.student_id == student_id].iloc[0]
student_history = interactions[
    interactions.student_id == student_id
]

seen_courses = student_history.course_id.unique().tolist()

st.subheader("Student Profile")
c1, c2, c3 = st.columns(3)
c1.metric("Student ID", student_id)
c2.metric("Interest", student["interest"])
c3.metric("Completed Interactions", len(student_history))

st.subheader("Recommended Courses")

available = courses[
    (~courses.course_id.isin(seen_courses)) &
    (courses.subject == student["interest"])
].copy()

if available.empty:
    st.info("No new courses available for this student's interest.")
else:
    available["Popularity"] = available.course_id.map(
        interactions.groupby("course_id")["rating_1_to_5"].mean()
    ).fillna(0)

    available = available.sort_values(
        ["level", "Popularity"],
        ascending=[True, False]
    )

    for _, course in available.head(10).iterrows():
        with st.container(border=True):
            st.markdown(f"**{course['title']}**")
            st.write(
                f"Course ID: {course['course_id']} | "
                f"Subject: {course['subject']} | "
                f"Level: {course['level']}"
            )
            st.caption(f"Average rating: {course['Popularity']:.2f}/5")

st.subheader("Learning History")

if student_history.empty:
    st.info("No interaction history available.")
else:
    history = student_history.merge(
        courses[["course_id", "title", "subject", "level"]],
        on="course_id",
        how="left"
    )
    st.dataframe(
        history[[
            "course_id", "title", "subject",
            "level", "progress_pct", "rating_1_to_5"
        ]],
        use_container_width=True
    )

st.subheader("Dataset Overview")
a, b, c = st.columns(3)
a.metric("Total Students", len(students))
b.metric("Total Courses", len(courses))
c.metric("Total Interactions", len(interactions))

