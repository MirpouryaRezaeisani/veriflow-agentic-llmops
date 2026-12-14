import os
import sqlite3
import time
import numpy as np

class TelemetryStore:
    """Lightweight SQLite observability store for LLMOps latency, entropy, sandbox & routing telemetry."""
    def __init__(self, db_path: str = "veriflow_telemetry.db"):
        self.db_path = db_path
        db_dir = os.path.dirname(db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        self._init_schema()

    def _init_schema(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS inference_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    routing_tier TEXT NOT NULL,
                    token_entropy REAL NOT NULL,
                    sandbox_success INTEGER NOT NULL,
                    security_blocked INTEGER NOT NULL,
                    self_repaired INTEGER NOT NULL,
                    requires_escalation INTEGER NOT NULL,
                    generated_tokens INTEGER NOT NULL,
                    latency_ms REAL NOT NULL
                )
            """)
            conn.commit()

    def log_event(
        self,
        routing_tier: str,
        token_entropy: float,
        sandbox_success: bool,
        security_blocked: bool,
        self_repaired: bool,
        requires_escalation: bool,
        generated_tokens: int,
        latency_ms: float,
    ):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO inference_logs (
                    timestamp, routing_tier, token_entropy, sandbox_success,
                    security_blocked, self_repaired, requires_escalation,
                    generated_tokens, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    routing_tier,
                    float(token_entropy),
                    int(sandbox_success),
                    int(security_blocked),
                    int(self_repaired),
                    int(requires_escalation),
                    int(generated_tokens),
                    float(latency_ms),
                ),
            )
            conn.commit()

    def get_summary(self) -> dict:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT routing_tier, token_entropy, sandbox_success, security_blocked,
                       self_repaired, requires_escalation, generated_tokens, latency_ms
                FROM inference_logs
                """
            ).fetchall()

        total = len(rows)
        if total == 0:
            return {
                "total_requests": 0,
                "sandbox_exec_valid_rate_pct": 0.0,
                "security_block_count": 0,
                "self_repair_rate_pct": 0.0,
                "high_entropy_escalation_rate_pct": 0.0,
                "mean_token_entropy": 0.0,
                "avg_generated_tokens": 0.0,
                "p50_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
            }

        entropies = np.array([r[1] for r in rows], dtype=float)
        sb_ok = np.array([r[2] for r in rows], dtype=float)
        sec_blk = int(sum(r[3] for r in rows))
        repaired = np.array([r[4] for r in rows], dtype=float)
        escalated = np.array([r[5] for r in rows], dtype=float)
        tokens = np.array([r[6] for r in rows], dtype=float)
        lats = np.array([r[7] for r in rows], dtype=float)

        return {
            "total_requests": total,
            "sandbox_exec_valid_rate_pct": round(float(sb_ok.mean() * 100.0), 2),
            "security_block_count": sec_blk,
            "self_repair_rate_pct": round(float(repaired.mean() * 100.0), 2),
            "high_entropy_escalation_rate_pct": round(float(escalated.mean() * 100.0), 2),
            "mean_token_entropy": round(float(entropies.mean()), 4),
            "avg_generated_tokens": round(float(tokens.mean()), 1),
            "p50_latency_ms": round(float(np.percentile(lats, 50)), 2),
            "p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
        }
