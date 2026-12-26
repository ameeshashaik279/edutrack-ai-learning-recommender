# P199 Chronological Recommendation Evaluation

## 1. Dataset Overview

- Students in dataset: 2,000
- Total interactions: 10,726
- Courses in catalog: 80
- Students eligible for chronological evaluation: 1,897
- Training interactions: 8,826
- Held-out interactions: 1,897
- Relevant held-out interactions: 1,186
- Evaluated users: 1,186

## 2. Evaluation Method

A chronological leave-one-interaction-out evaluation was used.
For each eligible student, the latest interaction was held out
and earlier interactions were used for training.

A held-out interaction was considered relevant when:
- Rating was at least 4 out of 5.
- Course progress was at least 60%.

Candidate courses excluded courses already seen by the student
during training.

The ranking metric was NDCG@10. With one relevant held-out
course per evaluated user, the metric reflects the rank of
that single relevant course.

## 3. Model Results

| Model | Evaluated Users | NDCG@10 | Mean Rank |
|---|---:|---:|---:|
| Content-Based | 1,186 | 0.4584 | 9.62 |
| Hybrid | 1,186 | 0.3490 | 14.30 |
| SVD | 1,186 | 0.0561 | 37.11 |
| Popularity | 1,186 | 0.0556 | 37.12 |

## 4. Best Performing Model

Content-Based recommendation achieved the highest NDCG@10
of 0.4584 and the lowest mean rank of 9.62.

The current hybrid configuration did not outperform the
content-based baseline.

## 5. Acceptance Target

Target NDCG@10: 0.55

Observed best NDCG@10: 0.4584

Status: Target not achieved.

## 6. Limitations

- The evaluation uses one held-out interaction per student.
- Relevance is defined using rating and progress thresholds.
- The dataset is synthetic.
- Content matching currently uses student interest and course subject.
- Equal model scores are resolved deterministically using
  popularity and course ID as tie-breakers.
- Results should not be directly compared with the separate
  Week 4 engagement dataset evaluation.

## 7. Conclusion

Content-Based recommendation is the strongest baseline on
the P199 dataset under the current evaluation protocol.
Further improvements are required before the NDCG@10
acceptance target of 0.55 can be considered achieved.

Generated files:
- reports/p199_model_comparison.csv
- reports/p199_ranking_details.csv
