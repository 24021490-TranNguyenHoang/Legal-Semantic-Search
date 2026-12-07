from functools import lru_cache
import os
import sys
from typing import Literal, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
)
from src.config import get_config
from src.search.legal_retriever import LegalRetriever
from src.search.subset_bm25_v6_retriever import SubsetBM25V6Retriever

cfg = get_config()

app = FastAPI(
    title="Vietnamese Legal Semantic Search API",
    version="1.1",
    description=(
        "API tra cứu ngữ nghĩa văn bản pháp luật giao thông đường bộ"
        " (LegalRetriever & SubsetBM25V6Retriever)"
    ),
)


@lru_cache(maxsize=1)
def get_retriever() -> LegalRetriever:
    return LegalRetriever()


@lru_cache(maxsize=1)
def get_bm25_v6_retriever() -> SubsetBM25V6Retriever:
    return SubsetBM25V6Retriever()


class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=3, ge=1, le=20)
    vehicle_type: Optional[str] = Field(
        default=None,
        description=(
            "Tùy chọn lọc phương tiện: xe_may, oto, xe_dap, chuyen_dung, di_bo"
        ),
    )
    engine: Literal["hybrid", "bm25_v6"] = Field(
        default="hybrid",
        description="Chế độ tìm kiếm: 'hybrid' (mặc định) hoặc 'bm25_v6'",
    )


@app.get("/")
def root():
    return {
        "message": "Legal Semantic Search API is running successfully!",
        "collection": cfg.collection_name,
        "engine": "LegalRetriever",
    }


@app.post("/api/v1/search")
def search_legal_docs(request: SearchRequest):
    clean_query = request.query.strip()
    if not clean_query:
        raise HTTPException(
            status_code=400, detail="Query không được để trống."
        )

    try:
        if request.engine == "bm25_v6":
            v6 = get_bm25_v6_retriever()
            helper = LegalRetriever.__new__(LegalRetriever)
            analysis = helper.analyze_query(clean_query)
            if request.vehicle_type:
                analysis["vehicle_key"] = request.vehicle_type
            results = v6.search(
                query=clean_query,
                top_k=request.top_k,
                analysis=analysis,
            )
        else:
            retriever = get_retriever()
            analysis, results = retriever.search(
                query=clean_query,
                top_k=request.top_k,
                vehicle_override=request.vehicle_type,
            )

        return {
            "status": "success",
            "engine": request.engine,
            "query": clean_query,
            "analysis": analysis,
            "results": results,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app", host=cfg.api_host, port=cfg.api_port, reload=True
    )
