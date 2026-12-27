\# Week 10 – EduTrack Model Retraining Pipeline



\## 1. Objective



Build and execute an end-to-end collaborative filtering model retraining pipeline for EduTrack LMS using Singular Value Decomposition (SVD).



The pipeline includes:

\- Data preparation

\- Duplicate interaction aggregation

\- Chronological train-test splitting

\- SVD model training

\- Held-out evaluation

\- MLflow experiment tracking

\- Model and metric artifact generation



\## 2. Dataset



Source dataset: `data/raw/aiml\_content\_engagement.csv`



\- 600 raw engagement records

\- 459 unique interaction students

\- 60 unique learning items

\- 482 training interactions

\- 117 held-out interactions



The rating is derived from engagement score:



`rating = 1 + (engagement\_score \* 4)`



Duplicate student-item interactions are aggregated using their average rating.



The separate `p199\_students.csv` profile dataset contains 2,000 students and 8 interest categories. Exact student ID overlap with the engagement dataset is zero. Therefore, profile and interaction records are not joined.



\## 3. Model



Algorithm: Singular Value Decomposition (SVD)



Configuration:

\- n\_factors: 20

\- n\_epochs: 30

\- reg\_all: 0.05

\- random\_state: 42



The model is trained using the training interactions. The latest interaction for each eligible student is held out for evaluation.



\## 4. Evaluation Results



| Metric | Result |

|---|---:|

| RMSE | 1.0880 |

| MAE | 0.9268 |

| Precision@10 | 0.0030 |

| Recall@10 | 0.0303 |

| Ranking users | 33 |

| Training interactions | 482 |

| Held-out interactions | 117 |



\## 5. Evaluation Interpretation



The rating prediction metrics provide a baseline for SVD performance.



Precision@10 and Recall@10 are low, indicating that recommendation ranking quality needs improvement.



The ranking evaluation covers 33 users with relevant held-out interactions. Results should be interpreted cautiously because the interaction dataset is sparse.



\## 6. Generated Artifacts



\- `week10\_svd\_model.pkl` – Trained SVD model

\- `week10\_metrics.csv` – Evaluation metrics

\- `week10\_data\_summary.csv` – Dataset summary



\## 7. MLflow Tracking



Experiment name:



`EduTrack\_Week10\_Retraining`



Run name:



`Week10\_SVD\_Retrain`



Logged parameters and metrics include model configuration, RMSE, MAE, Precision@10 and Recall@10.



\## 8. How to Run



From the project root directory:



```bash

python src/retrain\_week10.py




9\. Limitations

\- The interaction dataset contains only 600 raw records.

\- Student-item interactions are sparse.

\- Only 33 users contributed relevant held-out interactions to ranking evaluation.

\- Profile data cannot be directly joined to engagement data because exact student IDs do not overlap.

\- Ranking metrics are low and require further optimization.

\- Evaluation results are offline results, not live LMS performance.




10\. Conclusion

The Week 10 model retraining pipeline was successfully executed.



The SVD model was trained, evaluated on held-out interactions, tracked using MLflow, and saved with its evaluation reports.



The pipeline establishes a reproducible baseline for future collaborative filtering improvements.

