import os
import time
import yaml
import numpy as np
from src.sandbox_executor import execute_sandboxed_python
from app.telemetry_db import TelemetryStore

SYSTEM_PROMPT_TOOL = (
    "You are a precise quantitative reasoning engine. Write self-contained Python code inside "
    "<tool_code>...</tool_code> tags that solves the problem and stores the final numeric answer "
    "in a variable named `result`. Do not import external modules."
)

class VeriFlowAgentEngine:
    def __init__(
        self,
        config_path: str = "configs/llmops_router.yaml",
        adapter_dir: str = "checkpoints/veriflow_lora_adapter",
        db_path: str = "veriflow_telemetry.db",
        use_mock_llm: bool = False,
    ):
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)

        self.use_mock = use_mock_llm
        self.entropy_threshold = float(self.cfg["router"]["entropy_escalation_threshold"])
        self.telemetry = TelemetryStore(db_path=db_path)
        self.model = None
        self.tokenizer = None

        if not self.use_mock:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
            from peft import PeftModel

            base_id = self.cfg["model"]["base_model_id"]
            self.tokenizer = AutoTokenizer.from_pretrained(base_id)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            base_model = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype, device_map="auto")
            if os.path.isdir(adapter_dir):
                self.model = PeftModel.from_pretrained(base_model, adapter_dir)
            else:
                self.model = base_model
            self.model.eval()

    def _generate_with_entropy(self, user_prompt: str, is_repair: bool = False) -> tuple[str, float, int]:
        if self.use_mock:
            q_low = user_prompt.lower()
            if "ambiguous" in q_low:
                code = "<tool_code>\nresult = 10 + 15\n</tool_code>"
                return code, 0.62, 18
            if "repair" in q_low and not is_repair:
                code = "<tool_code>\nx = 10 / 0\nresult = x\n</tool_code>"
                return code, 0.24, 22
            if is_repair:
                code = "<tool_code>\nresult = 42\n</tool_code>"
                return code, 0.15, 14
            code = "<tool_code>\nitems = 6\nprice = 4\nresult = items * price\n</tool_code>"
            return code, 0.14, 24

        import torch
        msgs = [{"role": "system", "content": SYSTEM_PROMPT_TOOL}, {"role": "user", "content": user_prompt}]
        prompt_str = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = self.tokenizer([prompt_str], return_tensors="pt").to(self.model.device)
        in_len = enc["input_ids"].shape[1]

        with torch.no_grad():
            gen = self.model.generate(
                **enc,
                max_new_tokens=160,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        seq = gen.sequences[0, in_len:]
        step_ents = []
        for logits in gen.scores:
            probs = torch.softmax(logits[0].float(), dim=-1)
            ent = -(probs * torch.log(torch.clamp(probs, min=1e-12))).sum().item()
            step_ents.append(ent)

        n_toks = max(int(seq.shape[0]), 1)
        mean_ent = round(float(np.mean(step_ents[:n_toks])), 4) if step_ents else 0.0
        text = self.tokenizer.decode(seq, skip_special_tokens=True)
        return text, mean_ent, n_toks

    def solve(self, problem: str, enable_self_repair: bool = True) -> dict:
        t0 = time.perf_counter()
        raw_out, entropy, n_toks = self._generate_with_entropy(problem, is_repair=False)
        exec_res = execute_sandboxed_python(raw_out)

        repaired = False
        routing_tier = "rft_lora_sandbox"
        security_blocked = bool(exec_res["error"] and "SecurityViolation" in exec_res["error"])

        if not exec_res["success"] and enable_self_repair and not security_blocked:
            repair_prompt = (
                f"Problem: {problem}\n\nPrevious attempt:\n<tool_code>\n{exec_res['code']}\n</tool_code>\n"
                f"Sandbox Error: {exec_res['error']}\nFix the Python code inside <tool_code>...</tool_code> and store the answer in `result`."
            )
            rep_out, rep_ent, rep_toks = self._generate_with_entropy(repair_prompt, is_repair=True)
            rep_res = execute_sandboxed_python(rep_out)
            n_toks += rep_toks
            repaired = True
            routing_tier = "rft_lora_self_repair"
            if rep_res["success"]:
                exec_res = rep_res
                entropy = rep_ent
            else:
                exec_res = rep_res
                security_blocked = bool(rep_res["error"] and "SecurityViolation" in rep_res["error"])

        requires_escalation = bool((not exec_res["success"]) or (entropy > self.entropy_threshold))
        if requires_escalation:
            routing_tier = "escalated_high_entropy" if exec_res["success"] else "escalated_exec_failure"

        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.telemetry.log_event(
            routing_tier=routing_tier,
            token_entropy=entropy,
            sandbox_success=exec_res["success"],
            security_blocked=security_blocked,
            self_repaired=repaired,
            requires_escalation=requires_escalation,
            generated_tokens=n_toks,
            latency_ms=lat_ms,
        )

        return {
            "problem": problem,
            "answer": exec_res["result"],
            "sandbox_success": exec_res["success"],
            "sandbox_error": exec_res["error"],
            "executed_code": exec_res["code"],
            "routing_tier": routing_tier,
            "self_repaired": repaired,
            "token_entropy": entropy,
            "entropy_threshold": self.entropy_threshold,
            "requires_escalation": requires_escalation,
            "generated_tokens": n_toks,
            "latency_ms": lat_ms,
        }
