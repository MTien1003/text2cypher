from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, List

from src.core.factory import get_pipeline

app = FastAPI(title="Text2Cypher API", version="1.0.0")

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    question: str
    cypher: str
    results: List[Dict[str, Any]]


@app.post("/api/v1/generate_and_execute", response_model=QueryResponse)
def generate_and_execute(request: QueryRequest):
    """API endpoint xử lý câu hỏi, sinh Cypher và thực thi qua Unified Pipeline."""
    try:
        pipeline = get_pipeline()
        result = pipeline.run(request.question)
        
        if not result["is_valid"]:
            raise HTTPException(status_code=400, detail="Could not generate valid Cypher.")
            
        return QueryResponse(
            question=request.question,
            cypher=result["cypher"],
            results=result["results"]
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
