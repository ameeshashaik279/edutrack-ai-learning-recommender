
# EduTrack LMS — Week 8: A/B Test Design

## Objective
Design an A/B experiment to compare popularity-based and subject-interest-based course recommendations.

## Dataset
- Courses: 80
- Students: 2,000
- Interactions: 10,726
- Subjects: 8
- Missing values: 0
- Duplicate rows: 0

## Experiment Design

**Hypothesis:** Subject-interest recommendations will increase 14-day student engagement compared with popularity-based recommendations.

| Component | Design |
|---|---|
| Control (A) | Popularity-based recommendations |
| Treatment (B) | Subject-interest-based recommendations |
| Randomization | Student-level |
| Allocation | 50% / 50% |
| Primary metric | 14-day active student rate |
| Guardrail | Course completion rate |
| Proposed duration | 14 days |

## Historical Baseline

Observation period: 17–30 November 2026.

| Metric | Baseline |
|---|---:|
| Total students | 2,000 |
| Active students | 395 |
| 14-day interaction rate | 19.75% |
| Total interactions | 435 |
| Popularity NDCG@10 | 0.139 |
| Subject-content NDCG@10 | 0.574 |

Note: The 19.75% figure is a historical interaction rate, not a verified enrolment conversion rate.

## Sample Size and Feasibility

- Control baseline: 19.75%
- Proposed treatment target: 24.75%
- Minimum detectable effect: 5 percentage points
- Significance level: 5%
- Statistical power: 80%
- Required sample: 1,086 students per group (2,172 total)
- Available students: 2,000

The current dataset is 172 students short of the estimated sample requirement. A larger sample or revised experiment assumptions are needed before launch.

## Decision Rule

Adopt treatment only if the primary metric improves with statistical significance and the course-completion guardrail does not worsen.

## Limitations

- This is an experiment plan, not a completed live randomized A/B test.
- Historical activity does not establish causal impact.
- The offline NDCG values are recommendation-ranking metrics, not online engagement results.
- The sample-size estimate is based on proposed assumptions.

## Deliverables

- `notebooks/week8/week8_ab_test_design.ipynb`
- `reports/week8/week8_baseline_metrics.csv`
- `reports/week8/README_week8.md`
- `dashboard/week8/app.py`
