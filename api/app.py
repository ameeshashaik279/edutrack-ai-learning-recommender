from fastapi import FastAPI, HTTPException, Query
from src.p199_interest_recommender import recommend

app = FastAPI(
    title="EduTrack Recommendation API",
    description="API serving personalized learning recommendations",
    version="1.0.0"
)


@app.get("/")
def home():
    return {"message": "EduTrack Recommendation API is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/recommendations/{student_id}")
def get_recommendations(
    student_id: str,
    top_n: int = Query(default=5, ge=1, le=20)
):
    try:
        results = recommend(student_id, top_n)

        return {
            "student_id": student_id,
            "count": len(results),
            "recommendations": results.to_dict(orient="records")
        }

    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error))

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))
