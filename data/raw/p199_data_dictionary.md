# Data dictionary: EduTrack LMS

All data is synthetic (seeded generator), created for training. Names, companies and figures are fictional.

## Files
- `p199_courses.csv`
- `p199_students.csv`
- `p199_interactions.csv`

## courses (80 rows)
| Column | Type | Example | Links to |
|---|---|---|---|
| course_id | text | CRS0001 |  |
| subject | text | Maths |  |
| level | integer | 1 |  |
| title | text | Maths level 1 course 1 |  |
| tags | text | maths, level1 |  |

## students (2000 rows)
| Column | Type | Example | Links to |
|---|---|---|---|
| student_id | text | STU0001 |  |
| interest | text | Maths |  |
| cold_start | integer | 0 |  |

## interactions (10726 rows)
| Column | Type | Example | Links to |
|---|---|---|---|
| student_id | text | STU0001 |  |
| course_id | text | CRS0013 |  |
| interaction_date | date | 2026-10-16 |  |
| progress_pct | text | 100 |  |
| rating_1_to_5 | text | 5 |  |

## Where to look for each brief question
| Question | Data |
|---|---|
| Student-course interactions | interactions |
| Content fallback | courses.subject, level, tags |
