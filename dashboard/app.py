
from pathlib import Path

import time



import pandas as pd
import streamlit as st


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="EduTrack LMS | Week 8",
    page_icon="📚",
    layout="wide"
)

# dashboard/app.py nunchi project root ki
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    courses = pd.read_csv(DATA_DIR / "p199_courses.csv")
    interactions = pd.read_csv(DATA_DIR / "p199_interactions.csv")
    students = pd.read_csv(DATA_DIR / "p199_students.csv")

    courses["course_id"] = courses["course_id"].astype(str)
    interactions["course_id"] = interactions["course_id"].astype(str)
    interactions["student_id"] = interactions["student_id"].astype(str)
    students["student_id"] = students["student_id"].astype(str)

    interactions["interaction_date"] = pd.to_datetime(
        interactions["interaction_date"], errors="coerce"
    )
    interactions["progress_pct"] = pd.to_numeric(
        interactions["progress_pct"], errors="coerce"
    )
    interactions["rating_1_to_5"] = pd.to_numeric(
        interactions["rating_1_to_5"], errors="coerce"
    )

    courses = courses.dropna(subset=["course_id", "subject"])
    students = students.dropna(subset=["student_id"])
    interactions = interactions.dropna(
        subset=["student_id", "course_id", "interaction_date"]
    )

    interactions = interactions[
        interactions["student_id"].isin(students["student_id"])
        & interactions["course_id"].isin(courses["course_id"])
    ]

    return courses, interactions, students


try:
    courses, interactions, students = load_data()
except FileNotFoundError as error:
    st.error(f"Required dataset file was not found: {error}")
    st.info(
        "Check that the three p199 CSV files are inside "
        "the project's data/raw folder."
    )
    st.stop()
except Exception as error:
    st.error(f"Unable to load project datasets: {error}")
    st.stop()


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("📚 EduTrack LMS")

page = st.sidebar.radio(
    "Navigation",
    [
        "Student Recommendations",
        "A/B Test Design",
        "Dataset Overview"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Week 8 | A/B Test Design")


# --------------------------------------------------
# STUDENT RECOMMENDATIONS
# --------------------------------------------------

if page == "Student Recommendations":

    st.title("🎓 EduTrack Student Recommendations")
    st.write(
        "Explore course recommendations based on student interests "
        "and historical course popularity."
    )

    student_ids = sorted(students["student_id"].unique())

    if not student_ids:
        st.warning("No student records available.")
        st.stop()

    selected_student = st.selectbox(
        "Select Student ID",
        student_ids
    )

    student_row = students[
        students["student_id"] == selected_student
    ].iloc[0]

    student_interest = str(student_row["interest"])

    st.subheader("Student Profile")

    col1, col2 = st.columns(2)

    col1.metric("Student ID", selected_student)
    col2.metric("Interest", student_interest)
    recommendation_start = time.perf_counter()

    student_interactions = interactions[
        interactions["student_id"] == selected_student
    ]

    completed_course_ids = set(
        student_interactions["course_id"].unique()
    )

    course_popularity = (
        interactions.groupby("course_id")
        .size()
        .reset_index(name="interaction_count")
    )

    recommendation_data = courses.merge(
        course_popularity,
        on="course_id",
        how="left"
    )

    recommendation_data["interaction_count"] = (
        recommendation_data["interaction_count"]
        .fillna(0)
        .astype(int)
    )

    recommendation_data = recommendation_data[
        ~recommendation_data["course_id"].isin(completed_course_ids)
    ]
    recommendation_seconds = time.perf_counter() - recommendation_start
    st.metric("Recommendation Processing Time", f"{recommendation_seconds:.4f} seconds")

    if recommendation_data.empty:
        st.info("No new courses available for this student.")
    else:
        # Subject-interest recommendations
        interest_matches = recommendation_data[
            recommendation_data["subject"].str.lower()
            == student_interest.lower()
        ].copy()

        # Popularity recommendations
        popularity_recommendations = (
            recommendation_data.sort_values(
                "interaction_count",
                ascending=False
            ).head(10)
        )

        st.subheader("Subject-Interest Recommendations")

        if interest_matches.empty:
            st.info(
                "No exact subject match found. "
                "Showing popular courses instead."
            )
        else:
            st.dataframe(
                interest_matches.sort_values(
                    "interaction_count",
                    ascending=False
                ).head(10),
                use_container_width=True,
                hide_index=True
            )

        st.subheader("Popularity-Based Recommendations")

        st.dataframe(
            popularity_recommendations,
            use_container_width=True,
            hide_index=True
        )


# --------------------------------------------------
# A/B TEST DESIGN
# --------------------------------------------------

elif page == "A/B Test Design":

    st.title("🧪 EduTrack A/B Test Design")

    st.write(
        "Proposed experiment comparing popularity-based "
        "recommendations with subject-interest recommendations."
    )

    st.subheader("Experiment Hypothesis")

    st.info(
        "Subject-interest recommendations (Treatment B) will "
        "increase the 14-day active student rate compared with "
        "popularity-based recommendations (Control A)."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Control Group A")
        st.write("Popularity-based recommendations")
        st.write("50% of eligible students")

    with col2:
        st.markdown("### Treatment Group B")
        st.write("Subject-interest-based recommendations")
        st.write("50% of eligible students")

    st.divider()

    st.subheader("Experiment Configuration")

    config = pd.DataFrame({
        "Design Element": [
            "Randomization Unit",
            "Allocation",
            "Primary Metric",
            "Guardrail Metric",
            "Proposed Duration",
            "Minimum Detectable Effect",
            "Significance Level",
            "Statistical Power"
        ],
        "Plan": [
            "Student",
            "50% Control / 50% Treatment",
            "14-day active student rate",
            "Course completion rate",
            "14 days",
            "5 percentage points",
            "0.05",
            "80%"
        ]
    })

    st.dataframe(config, use_container_width=True, hide_index=True)

    st.divider()

    # Historical 14-day baseline
    st.subheader("Historical Baseline")

    total_students = students["student_id"].nunique()

    valid_dates = interactions["interaction_date"].dropna()

    if total_students > 0 and not valid_dates.empty:

        end_date = valid_dates.max().normalize()
        start_date = end_date - pd.Timedelta(days=13)

        recent_interactions = interactions[
            (interactions["interaction_date"] >= start_date)
            & (interactions["interaction_date"] < end_date + pd.Timedelta(days=1))
        ]

        active_students = recent_interactions["student_id"].nunique()

        interaction_rate = (
            active_students / total_students * 100
        )

        total_interactions = len(recent_interactions)

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Students", f"{total_students:,}")
        col2.metric("Active Students", f"{active_students:,}")
        col3.metric("14-Day Interaction Rate", f"{interaction_rate:.2f}%")
        col4.metric("Total Interactions", f"{total_interactions:,}")

        st.caption(
            f"Historical observation window: "
            f"{start_date.date()} to {end_date.date()}"
        )

        st.caption(
            "This is a historical interaction rate, not a verified "
            "enrolment conversion rate."
        )

    else:
        st.warning("Unable to calculate the historical baseline.")

    st.divider()

    st.subheader("Offline Recommendation Baselines")

    offline_metrics = pd.DataFrame({
        "Recommendation Method": [
            "Popularity Baseline",
            "Subject-Content Baseline"
        ],
        "NDCG@10": [
            0.139,
            0.574
        ],
        "Source": [
            "Earlier Week 4 evaluation",
            "Earlier Week 4 evaluation"
        ]
    })

    st.dataframe(
        offline_metrics,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "These NDCG@10 values are prior offline evaluation results. "
        "They are not results of the proposed live A/B test."
    )

    st.divider()

    st.subheader("Sample Size and Feasibility")

    p_control = 0.1975
    p_treatment = 0.2475

    required_per_group = 1086
    required_total = required_per_group * 2
    available_students = total_students
    shortfall = max(0, required_total - available_students)

    col1, col2, col3 = st.columns(3)

    col1.metric("Required Sample", f"{required_total:,}")
    col2.metric("Available Students", f"{available_students:,}")
    col3.metric("Sample Shortfall", f"{shortfall:,}")

    st.write(
        "Planning assumptions: control rate 19.75%, "
        "treatment rate 24.75%, alpha 0.05, and power 80%."
    )

    if available_students < required_total:
        st.warning(
            "The available dataset has fewer students than the "
            "estimated required sample. The proposed experiment "
            "does not currently meet the 80% power requirement."
        )
    else:
        st.success(
            "The available student count meets the estimated "
            "sample-size requirement."
        )

    st.divider()

    st.subheader("Decision Rule")

    st.write(
        "Adopt Treatment B only if the primary metric improves "
        "with statistical significance and the course completion "
        "guardrail does not worsen."
    )

    st.warning(
        "Status: Design documented only. No randomized assignment "
        "or live A/B test has been conducted."
    )


# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

elif page == "Dataset Overview":

    st.title("📊 EduTrack Dataset Overview")

    st.write("Summary of the three project datasets.")

    col1, col2, col3 = st.columns(3)

    col1.metric("Courses", f"{len(courses):,}")
    col2.metric("Interactions", f"{len(interactions):,}")
    col3.metric("Students", f"{len(students):,}")

    st.divider()

    st.subheader("Courses Dataset")
    st.dataframe(
        courses.head(10),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Interactions Dataset")
    st.dataframe(
        interactions.head(10),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Students Dataset")
    st.dataframe(
        students.head(10),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Course Distribution by Subject")

    subject_counts = (
        courses["subject"]
        .value_counts()
        .rename_axis("Subject")
        .reset_index(name="Course Count")
    )

    st.bar_chart(
        subject_counts.set_index("Subject")
    )

    st.subheader("Most Popular Courses")

    popular_courses = (
        interactions.groupby("course_id")
        .size()
        .reset_index(name="Interaction Count")
        .merge(courses, on="course_id", how="left")
        .sort_values("Interaction Count", ascending=False)
        .head(10)
    )

    st.dataframe(
        popular_courses,
        use_container_width=True,
        hide_index=True
    )

    st.success("Dataset overview loaded successfully.")
