# Week 7 — Cold-Start Content-Based Fallback

## Objective
Handle students with no interaction history using a content-based fallback.

## Dataset
- Students: 2,000
- Cold-start students: 100
- Courses: 80
- Subjects: 8
- Courses per subject: 10

## Method
1. Identify students marked as cold-start.
2. Read each student's declared interest.
3. Match the interest with the course subject.
4. Recommend up to five matching courses.
5. Save evaluation results for all cold-start students.

## Evaluation Results

| Metric | Result |
|---|---:|
| Cold-start students evaluated | 100 |
| Students receiving recommendations | 100 |
| Average recommendations per student | 5 |
| Subject match rate | 100% |
| Total recommendations generated | 500 |

## Limitations
The 100% subject match rate measures interest-to-subject alignment only.
It does not establish actual relevance, ranking quality, or learner satisfaction.
No interaction-based held-out relevance evaluation is possible for students
with no interaction history. Further user feedback and outcome validation
are required.

## Acceptance Check
Content-based fallback successfully generates recommendations for all
100 identified cold-start students.

## Files
- src/evaluate_week7_cold_start.py
- reports/week7_cold_start_evaluation.csv
- reports/week7_cold_start_report.md
