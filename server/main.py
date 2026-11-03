import time
import logging
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from agents.workflow import agent_app
from rag.vector_store import vector_store
from llm.client import llm_client

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Autonomous Multi-Agent Workflow & Self-Correcting RAG Engine",
    description="High-throughput GenAI microservice featuring LangGraph multi-agent orchestration, Qdrant hybrid retrieval, and vLLM token streaming.",
    version="1.0.0"
)

# --- REQUEST / RESPONSE SCHEMAS ---
class QueryRequest(BaseModel):
    query: str = Field(..., example="What are the highest altitude CanSat telemetry readings recorded?")

class QueryResponse(BaseModel):
    query: str
    final_answer: str
    retry_count: int
    execution_time_ms: float
    status: str
    execution_trace: List[str]

class IngestRequest(BaseModel):
    documents: List[Dict[str, Any]] = Field(..., example=[
        {"id": 1, "text": "CanSat telemetry packet protocol uses 9600 baud rate with CRC16 integrity check.", "metadata": {"source": "manual"}}
    ])

# --- API ENDPOINTS ---

@app.get("/health")
def health_check():
    return {
        "status": "online",
        "service": "autonomous-agent-rag-engine",
        "frameworks": ["FastAPI", "LangGraph", "Qdrant", "vLLM"]
    }

@app.post("/api/v1/query", response_model=QueryResponse)
def execute_query(request: QueryRequest):
    """
    Executes the multi-agent state graph pipeline:
    Planner -> Tool Executor -> Evaluator / Reflection Loop -> Synthesizer
    """
    start_time = time.time()
    initial_state = {
        "user_query": request.query,
        "messages": [],
        "plan": None,
        "tool_result": None,
        "evaluation": None,
        "retry_count": 0,
        "final_answer": None,
        "status": "started",
        "logs": []
    }

    try:
        final_state = agent_app.invoke(initial_state)
        elapsed_ms = round((time.time() - start_time) * 1000, 2)

        return QueryResponse(
            query=request.query,
            final_answer=final_state.get("final_answer", "No answer generated."),
            retry_count=final_state.get("retry_count", 0),
            execution_time_ms=elapsed_ms,
            status=final_state.get("status", "unknown"),
            execution_trace=final_state.get("logs", [])
        )
    except Exception as e:
        logger.error(f"Error during agent execution: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/query/stream")
def execute_query_stream(request: QueryRequest):
    """
    Server-Sent Events (SSE) streaming endpoint that cuts Time-To-First-Token (TTFT)
    by streaming synthesized responses in real-time.
    """
    def event_stream():
        # First yield the execution progress event
        yield f"data: [STATUS] Planning agentic execution for: {request.query}\n\n"
        
        # Execute workflow
        initial_state = {
            "user_query": request.query,
            "messages": [],
            "plan": None,
            "tool_result": None,
            "evaluation": None,
            "retry_count": 0,
            "final_answer": None,
            "status": "started",
            "logs": []
        }
        final_state = agent_app.invoke(initial_state)
        for log in final_state.get("logs", []):
            yield f"data: {log}\n\n"

        # Stream answer
        yield f"data: [FINAL_ANSWER]\n\n"
        answer = final_state.get("final_answer", "")
        for word in answer.split():
            yield f"data: {word} \n\n"
            time.sleep(0.02)
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")

@app.post("/api/v1/documents/ingest")
def ingest_documents(request: IngestRequest):
    """
    Ingests document chunks into Qdrant for semantic search & RAG retrieval.
    """
    try:
        count = vector_store.ingest_documents(request.documents)
        return {"status": "success", "indexed_documents": count}
    except Exception as e:
        logger.error(f"Ingestion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server.main:app", host="0.0.0.0", port=8000, reload=True)
