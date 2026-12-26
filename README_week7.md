# Week 7: Cold-Start Content-Based Fallback

## Objective
Recommend courses to students without previous interaction history.

## Dataset
- Students: 2,000
- Cold-start students: 100
- Courses: 80
- Subjects: 8

## Method
Match each cold-start student's declared interest with course subjects and recommend up to five matching courses.

## Evaluation Results

| Metric | Result |
|---|---:|
| Cold-start students evaluated | 100 |
| Students receiving recommendations | 100 |
| Average recommendations | 5 |
| Subject match rate | 100% |
| Total recommendations | 500 |

## Run
python src/evaluate_week7_cold_start.py

## Output
reports/week7_cold_start_evaluation.csv

## Limitations
Subject matching measures interest alignment, not actual ranking quality or learner satisfaction. Further relevance testing is required.

## Acceptance Check
Recommendations were generated for all 100 identified cold-start students.
