# P199 Personalized Evaluation Report

## Evaluation
- Method: Chronological leave-one-out
- Relevant interaction: Rating >= 4 and progress >= 60
- Evaluated users: 1,186
- Personalization features use training history only.

## Results

| Model | NDCG@10 | Mean Rank |
|---|---:|---:|
| Personalized Level | 0.470571 | 9.751265 |
| Personalized No Popularity | 0.470260 | 9.743676 |
| Subject Baseline | 0.458381 | 9.620573 |

## Conclusion
The Personalized Level model achieved the highest NDCG@10
of 0.470571, improving over the subject baseline by 0.012190.

The acceptance target of NDCG@10 >= 0.55 was not achieved.

Results are from a synthetic dataset and a single held-out
relevant interaction per evaluated student. These results
should not be interpreted as proof of production performance.
