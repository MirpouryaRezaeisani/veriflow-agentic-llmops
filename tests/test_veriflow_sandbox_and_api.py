from fastapi.testclient import TestClient
from src.sandbox_executor import execute_sandboxed_python
from app.main import app

def test_ast_sandbox_security_blocks():
    # 1) Disallowed import
    r_imp = execute_sandboxed_python("<tool_code>\nimport os\nresult = 1\n</tool_code>")
    assert r_imp["success"] is False
    assert "SecurityViolation" in r_imp["error"]

    # 2) Dunder class traversal escape attempt
    r_dunder = execute_sandboxed_python("x = ().__class__.__base__\nresult = 1")
    assert r_dunder["success"] is False
    assert "SecurityViolation" in r_dunder["error"]

    # 3) Missing `result` variable
    r_miss = execute_sandboxed_python("a = 5 + 3")
    assert r_miss["success"] is False
    assert "MissingVariable" in r_miss["error"]

    # 4) Valid safe math execution
    r_ok = execute_sandboxed_python("<tool_code>\ntotal = sum(i * 2 for i in range(1, 5))\nresult = total\n</tool_code>")
    assert r_ok["success"] is True
    assert r_ok["result"] == 20.0

def test_veriflow_api_routing_repair_and_telemetry(tmp_path, monkeypatch):
    db_file = tmp_path / "test_telemetry.db"
    monkeypatch.setenv("VERIFLOW_CONFIG_PATH", "configs/llmops_router.yaml")
    monkeypatch.setenv("VERIFLOW_DB_PATH", str(db_file))
    monkeypatch.setenv("VERIFLOW_MOCK_LLM", "true")

    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "healthy"

        # 1) Confident low-entropy solve
        r1 = client.post("/solve", json={"problem": "If 6 items cost 4 dollars each, what is the total?"})
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["sandbox_success"] is True
        assert b1["answer"] == 24.0
        assert b1["requires_escalation"] is False
        assert b1["routing_tier"] == "rft_lora_sandbox"

        # 2) Trace-guided self-repair loop
        r2 = client.post("/solve", json={"problem": "Trigger a repair scenario for division error."})
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["self_repaired"] is True
        assert b2["sandbox_success"] is True
        assert b2["answer"] == 42.0

        # 3) High-entropy escalation trigger
        r3 = client.post("/solve", json={"problem": "Solve this ambiguous high-uncertainty question."})
        assert r3.status_code == 200
        b3 = r3.json()
        assert b3["requires_escalation"] is True
        assert b3["routing_tier"] == "escalated_high_entropy"

        # 4) Direct sandbox audit endpoint blocking exploit
        r_sec = client.post("/sandbox/execute", json={"code": "import sys\nresult = 0"})
        assert r_sec.status_code == 200
        assert r_sec.json()["success"] is False
        assert "SecurityViolation" in r_sec.json()["error"]

        # 5) Persistent SQLite observability metrics
        r_met = client.get("/metrics")
        assert r_met.status_code == 200
        m = r_met.json()
        assert m["total_requests"] == 3
        assert m["sandbox_exec_valid_rate_pct"] == 100.0
        assert m["self_repair_rate_pct"] > 0.0
        assert m["high_entropy_escalation_rate_pct"] > 0.0
