import sys
import os

from fastapi import FastAPI, HTTPException
from git import List
from pydantic import BaseModel
from dotenv import load_dotenv

from .service import PLNRAGService

load_dotenv()

app = FastAPI(title="NL2PLN RAG Service")

MODULE_PATH = os.getenv("NL2PLN_MODULE_PATH", "src/nl2plnModuleJan2026.json")

try:
    rag_service = PLNRAGService(module_path=MODULE_PATH)
except Exception as e:
    print(f"CRITICAL: Could not start RAG Service. {e}")
    rag_service = None

class IngestReq(BaseModel):
    texts: List[str]

class QueryReq(BaseModel):
    query: str


@app.post("/ingest")
async def ingest_endpoint(req: IngestReq):
    if not rag_service:
        raise HTTPException(500, "Service not initialized")
    
    if not req.texts:
        raise HTTPException(400, "List cannot be empty")

    try:
        results = await rag_service.ingest_batch(req.texts)
        return {
            "status": "success", 
            "processed_count": len(results),
            "results": results
        }
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/query")
async def query_endpoint(req: QueryReq):
    if not rag_service:
        raise HTTPException(500, "Service not initialized")
    
    try:
        result = rag_service.query(req.query)
        return result
    except Exception as e:
        raise HTTPException(500, str(e))

@app.delete("/reset")
async def reset_endpoint():
    """Clears the Vector DB history"""
    if rag_service:
        rag_service.reset_db()
    return {"status": "reset complete"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)