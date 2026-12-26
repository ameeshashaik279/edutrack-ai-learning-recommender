# EduTrack Week 4 - Model Evaluation and Validation

## 1. Objective
Evaluate recommendation models using chronological train-test data and assess the NDCG@10 acceptance criterion of 0.55.

## 2. Dataset and Evaluation
- Eligible students: 117
- Training interactions: 141
- Testing interactions: 117
- Evaluation students: 25
- Catalog items: 52
- Split strategy: Chronological, latest interaction held out.

## 3. Model Comparison

| Model | Mean NDCG@10 |
|---|---:|
| Popularity | 0.1207 |
| SVD | 0.0561 |
| Content-Based | 0.1083 |
| Hybrid | 0.0806 |

Best-performing model: Popularity (0.1207).

Target NDCG@10: 0.55.
Status: Not achieved.

## 4. Subject-wise Engagement Analysis
- Finance: 0.5941 (highest)
- Data Science: 0.5855
- Mathematics: 0.5806
- Physics: 0.4918 (lowest)

## 5. Content-type Engagement Analysis
- Live Session: 0.5693 (highest)
- Assignment: 0.5671
- Reading: 0.5508
- Practice Problem: 0.5400
- Quiz: 0.5351
- Video: 0.5080 (lowest)

These are engagement statistics, not direct model prediction errors.

## 6. Limitations
- Only 25 students were evaluable in the latest hybrid evaluation.
- Interaction history is sparse.
- The dataset has no distinct course-level identifiers.
- The relevance threshold requires further validation.
- The current NDCG@10 score is below the acceptance target.
- Subject and content-type engagement averages do not establish recommendation accuracy.

## 7. Improvement Plan
- Collect more student-course interaction data.
- Validate relevance thresholds.
- Investigate ranking performance and cold-start behavior.
- Tune model parameters using training/validation data.
- Repeat evaluation on a consistent held-out test set.
- Compare evaluation and serving configurations.

## 8. Conclusion
The hybrid evaluation pipeline, four-model comparison, and engagement analysis have been completed. Popularity achieved the highest mean NDCG@10 of 0.1207 among the evaluated models. The target of 0.55 has not yet been achieved. Further model improvements and validation are required before acceptance.

## 9. Hybrid Weight Tuning and Final Test

### Validation
- Best popularity weight: 0.70
- Best SVD weight: 0.20
- Best content-based weight: 0.10
- Validation NDCG@10: 0.6577
- Evaluated validation users: 4

### Final Held-out Test Results

| Model | NDCG@10 |
|---|---:|
| Popularity | 0.1207 |
| SVD | 0.0561 |
| Content-Based | 0.1083 |
| Tuned Hybrid | 0.1059 |

- Final test users: 25
- Tuned hybrid weights: 0.70 / 0.20 / 0.10
- Best final test model: Popularity (0.1207)
- Acceptance target: 0.55
- Final status: Not achieved.

### Interpretation
The tuned hybrid model achieved 0.6577 NDCG@10 on validation, but this result was based on only four evaluable users. On the held-out test set of 25 users, tuned Hybrid achieved 0.1059, below the Popularity baseline of 0.1207. The validation result did not generalize to the final test set.

The acceptance criterion of 0.55 remains unmet. More interaction data, improved relevance labels, and further model investigation are required. No claim of acceptance is made.
