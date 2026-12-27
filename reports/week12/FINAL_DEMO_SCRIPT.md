\# EduTrack LMS – 5-Minute Final Demo



\## 0:00–0:30 | Introduction

Hello everyone. Today I am presenting EduTrack, an AI-powered learning recommendation prototype.



The objective is to help students discover relevant learning content using engagement patterns and recommendation techniques.



\## 0:30–1:30 | Streamlit Dashboard

Open the EduTrack Streamlit dashboard.



Show:

\- Student Recommendations page.

\- Student recommendation output.

\- Recommendation processing time.

\- Dataset Overview page.



Explain that the dashboard provides an interface for exploring student engagement and learning recommendations.



\## 1:30–2:15 | Recommendation Approach

Explain the recommendation approaches:

\- Subject-interest-based content matching.

\- Collaborative filtering using SVD.

\- Cold-start fallback based on available student interests.



Mention that cold-start subject matching demonstrates alignment, not proven recommendation relevance.



\## 2:15–3:00 | A/B Testing Design

Open the A/B Test Design page.



Explain:

\- Control group: popularity-based recommendations.

\- Treatment group: subject-interest recommendations.

\- Primary metric: 14-day active student rate.

\- Guardrail: course completion rate.



Clarify that this is a documented experiment design, not a completed live experiment.



\## 3:00–3:45 | API Integration

Show the FastAPI service and its endpoints:

\- Home endpoint.

\- Health endpoint.

\- Student recommendation endpoint.



Explain that FastAPI provides a service interface for requesting recommendations.



\## 3:45–4:30 | Model Evaluation

Show the Week 10 model evaluation report.



Key metrics:

\- RMSE: 1.0880

\- MAE: 0.9268

\- Precision@10: 0.0030

\- Recall@10: 0.0303



Explain that ranking quality needs further improvement and the results are offline evaluation metrics.



\## 4:30–5:00 | CI and Conclusion

Show the GitHub repository and successful GitHub Actions workflow.



Explain that automated tests run through GitHub Actions.



Conclude:



EduTrack currently provides a recommendation prototype with a Streamlit dashboard, FastAPI integration, an SVD retraining pipeline, and automated CI testing.



Future improvements include better ranking quality, valid data integration, larger datasets, fairness evaluation, and live A/B testing.



Thank you.



