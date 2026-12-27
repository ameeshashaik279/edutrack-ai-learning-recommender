# EduTrack LMS - Week 9 Integration and Testing

## Overview
Integrated the existing recommendation model with FastAPI.

## Technologies
- Python
- FastAPI
- Uvicorn
- Pytest
- HTTPX

## Start API
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000

## API Documentation
http://127.0.0.1:8000/docs

## Run Integration Tests
python -m pytest tests/test_api_week9.py -v

Result: 5 tests passed.

## Run Load Test
python tests/load_test_week9.py

## Load Test Results
- Total requests: 50
- Concurrent requests: 50
- Successful requests: 50
- Failed requests: 0
- Average latency: 1013.58 ms
- Median latency: 1003.10 ms
- P95 latency: 1113.77 ms
- Throughput: 42.24 requests/second

## Limitations
Testing was performed once on a local development machine. These results are not production capacity guarantees.

## Deliverables
- api/app.py
- tests/test_api_week9.py
- tests/load_test_week9.py
- reports/week9/Week9_Integration_Load_Test_Report.md
- README_week9.md
