import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from app.agent_service import VeriFlowAgentEngine
from src.sandbox_executor import execute_sandboxed_python

class SolveRequest(BaseModel):
    problem: str = Field(..., min_length=5, description="Quantitative or analytical problem to solve via sandboxed code execution")
    enable_self_repair: bool = Field(default=True, description="Trigger 1-step trace-guided self-repair on sandbox failure")

class SandboxRequest(BaseModel):
    code: str = Field(..., min_length=1, description="Python snippet to validate and execute inside the AST security sandbox")

engine: VeriFlowAgentEngine | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    cfg_path = os.getenv("VERIFLOW_CONFIG_PATH", "configs/llmops_router.yaml")
    adapter_dir = os.getenv("VERIFLOW_ADAPTER_DIR", "checkpoints/veriflow_lora_adapter")
    db_path = os.getenv("VERIFLOW_DB_PATH", "veriflow_telemetry.db")
    mock_flag = os.getenv("VERIFLOW_MOCK_LLM", "false").lower() == "true"
    engine = VeriFlowAgentEngine(
        config_path=cfg_path,
        adapter_dir=adapter_dir,
        db_path=db_path,
        use_mock_llm=mock_flag,
    )
    yield

app = FastAPI(
    title="VeriFlow Agentic LLMOps Engine",
    description="Rejection-Sampled LoRA Agent + AST Security Sandbox + Entropy-Aware Escalation Router & SQLite Observability",
    version="1.0.0",
    lifespan=lifespan,
)

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "mock_mode": engine.use_mock if engine else True,
        "entropy_threshold": engine.entropy_threshold if engine else None,
    }

@app.get("/metrics")
def metrics():
    if engine is None:
        raise HTTPException(status_code=503, detail="VeriFlow engine not initialized")
    return engine.telemetry.get_summary()

@app.post("/solve")
def solve_problem(req: SolveRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="VeriFlow engine not initialized")
    return engine.solve(req.problem, enable_self_repair=req.enable_self_repair)

@app.post("/sandbox/execute")
def run_sandbox_audit(req: SandboxRequest):
    return execute_sandboxed_python(req.code)
