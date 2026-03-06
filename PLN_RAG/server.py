import sys
import os
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

try:
    from service import PLNRAGService
except ImportError:
    # Fallback for relative import if run differently
    from .service import PLNRAGService

load_dotenv()

app = FastAPI(title="NL2PLN RAG Service")

MODULE_PATH = os.getenv("NL2PLN_MODULE_PATH", "src/nl2plnModuleJan2026.json")
METTA_FILE_PATH = os.getenv("METTA_FILE_PATH", "atomspace_storage.metta")

rag_service = None

@app.on_event("startup")
async def startup_event():
    global rag_service
    try:
        rag_service = PLNRAGService(module_path=MODULE_PATH, metta_file_path=METTA_FILE_PATH)
    except Exception as e:
        print(f"CRITICAL: Could not start RAG Service. {e}")

class IngestReq(BaseModel):
    texts: List[str]

class QueryReq(BaseModel):
    query: str
class QueryResponse(BaseModel):
    answer: str
    pln_query: str
    raw_proof: str
    retrieved_contexts: List[str]

@app.post("/ingest")
async def ingest_endpoint(req: IngestReq):
    if not rag_service:
        raise HTTPException(500, "Service not initialized")
    
    if not req.texts:
        raise HTTPException(400, "List cannot be empty")

    try:
        # Await the batch process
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
        result = await rag_service.query(req.query)
        return result
    except Exception as e:
        raise HTTPException(500, str(e))

@app.delete("/reset")
async def reset_endpoint():
    if rag_service:
        rag_service.reset_db()
    return {"status": "reset complete"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)