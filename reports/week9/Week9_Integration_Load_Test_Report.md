# EduTrack LMS – Week 9 Integration and Load Testing

## 1. Objective
Integrate the existing personalized recommendation model into a FastAPI serving layer, validate API functionality through integration tests, and measure performance under 50 concurrent requests.

## 2. Serving Layer
- Framework: FastAPI
- ASGI server: Uvicorn
- Endpoint: GET /
- Health endpoint: GET /health
- Recommendation endpoint: GET /recommendations/{student_id}
- Recommendation limit: 1–20 (default: 5)
- Existing recommender: src/p199_interest_recommender.py

## 3. Integration Testing

Test file: tests/test_api_week9.py

| Test | Result |
|---|---|
| Home endpoint | PASSED |
| Health endpoint | PASSED |
| Valid student recommendations | PASSED |
| Invalid student returns HTTP 404 | PASSED |
| top_n validation | PASSED |

Total tests: 5  
Passed: 5  
Failed: 0  
Execution time: 1.08 seconds

## 4. Load Testing

Test file: tests/load_test_week9.py

Configuration:
- Total requests: 50
- Concurrent requests: 50
- Endpoint: /recommendations/STU0001?top_n=5

### Observed Results

| Metric | Result |
|---|---:|
| Total requests | 50 |
| Concurrent requests | 50 |
| Successful requests | 50 |
| Failed requests | 0 |
| Success rate | 100% |
| Total test duration | 1.184 seconds |
| Average latency | 1013.58 ms |
| Median latency | 1003.10 ms |
| P95 latency | 1113.77 ms |
| Minimum latency | 871.52 ms |
| Maximum latency | 1116.70 ms |
| Throughput | 42.24 requests/second |

## 5. Observations
- All 50 concurrent requests completed successfully.
- No failed requests were observed during the successful load-test run.
- Average response latency was approximately 1.01 seconds.
- Observed throughput was 42.24 requests per second.
- The recommendation endpoint successfully returned personalized recommendations for the tested student.

## 6. Limitations
- Testing was performed locally on a development machine.
- Results represent one 50-request concurrent test run.
- Production infrastructure, network conditions, and larger-scale workloads were not evaluated.
- Results should not be interpreted as production capacity guarantees.

## 7. Conclusion
The existing EduTrack recommendation logic was successfully integrated into a FastAPI serving layer. All five integration tests passed. The API also handled 50 concurrent requests with a 100% observed success rate and throughput of 42.24 requests per second in the local test environment.

## 8. Deliverables
- api/app.py
- tests/test_api_week9.py
- tests/load_test_week9.py
- reports/week9/Week9_Integration_Load_Test_Report.md
