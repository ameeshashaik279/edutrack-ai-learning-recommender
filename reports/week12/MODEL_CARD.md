\# EduTrack LMS – Model Card



\## 1. Model Overview

\- \*\*Project:\*\* EduTrack AI Learning Recommender

\- \*\*Model:\*\* Collaborative Filtering using Singular Value Decomposition (SVD)

\- \*\*Version:\*\* 1.0

\- \*\*Purpose:\*\* Recommend learning content using historical student engagement patterns.

\- \*\*Framework:\*\* Python, Pandas, Scikit-Surprise



\## 2. Intended Use

The model is designed to:

\- Generate personalized learning content recommendations.

\- Identify content with higher historical engagement.

\- Support learning resource discovery.



It is a prototype and should not be treated as a production-ready recommendation system.



\## 3. Dataset Information

\*\*Engagement dataset:\*\* `aiml\_content\_engagement.csv`

\- 600 raw engagement records.

\- 459 unique students.

\- 60 unique learning items.

\- 482 training interactions.

\- 117 held-out interactions.



\*\*Student profile dataset:\*\* `p199\_students.csv`

\- 2,000 student records.

\- 8 interest categories.

\- Columns: student\_id, interest, cold\_start.



The exact student ID overlap between the profile and engagement datasets is zero. Therefore, these datasets were not joined.



\## 4. Data Preparation

\- Engagement scores were converted into ratings using:



&#x20; `rating = 1 + (engagement\_score \* 4)`



\- Duplicate student-item interactions were aggregated using average ratings.

\- Chronological train-test splitting was applied.

\- The latest eligible interaction for each student was held out.



\## 5. Model Configuration

Algorithm: SVD



| Parameter | Value |

|---|---:|

| n\_factors | 20 |

| n\_epochs | 30 |

| reg\_all | 0.05 |

| random\_state | 42 |



\## 6. Evaluation Results



| Metric | Result |

|---|---:|

| RMSE | 1.0880 |

| MAE | 0.9268 |

| Precision@10 | 0.0030 |

| Recall@10 | 0.0303 |

| Ranking evaluation users | 33 |

| Training interactions | 482 |

| Held-out interactions | 117 |



These are offline evaluation results from Week 10.



\*\*Interpretation:\*\* Rating prediction metrics provide a baseline. Precision@10 and Recall@10 are low, indicating that recommendation ranking quality needs improvement.



The Week 4 test NDCG@10 result was 0.570. This is a separate evaluation and should not be interpreted as the Week 10 SVD result.



\## 7. Bias and Fairness Audit

Available attributes include student interest and cold-start status.



The datasets do not contain demographic attributes such as age, gender, or location. Therefore, demographic fairness comparisons could not be performed.



Interest-based recommendation behavior can be examined, but this does not establish demographic fairness.



\## 8. Limitations

\- The interaction dataset contains only 600 raw records.

\- Student-item interactions are sparse.

\- Ranking evaluation covers only 33 users.

\- Profile and engagement datasets cannot be joined because exact student ID overlap is zero.

\- Precision@10 and Recall@10 are low.

\- Cold-start subject matching is not validated against actual user relevance.

\- No live A/B experiment has been conducted.

\- Offline metrics do not guarantee real-world LMS performance.



\## 9. Deployment Guide



\### Install dependencies

```bash

pip install -r requirements.txt

```



\### Run the Streamlit dashboard

```bash

streamlit run dashboard/app.py

```



\### Run the FastAPI service

```bash

uvicorn api.app:app --reload

```



\### API endpoints

\- `/` – API welcome message

\- `/health` – Health status

\- `/recommendations/{student\_id}?top\_n=5` – Recommendations



\*\*Data requirement:\*\* The local CSV datasets must be available at the paths expected by the recommendation code. They are not committed to the public GitHub repository.



\## 10. Monitoring and Future Improvements

\- Increase the volume of student engagement data.

\- Improve recommendation ranking performance.

\- Establish a valid profile-to-engagement data mapping.

\- Conduct fairness evaluation when suitable demographic data and permissions are available.

\- Run a live A/B test before production deployment.

\- Monitor recommendation quality and API performance.



\## 11. Conclusion

The EduTrack project provides a working recommendation prototype with an SVD retraining pipeline, FastAPI integration, Streamlit dashboard, and automated CI tests.



The model establishes a baseline for further development. Ranking quality, data integration, and fairness evaluation remain important areas for improvement.



