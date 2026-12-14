import gc
import os
import re
import json
import time
import yaml
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from scipy.stats import binomtest
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from src.sandbox_executor import execute_sandboxed_python

SYSTEM_PROMPT_TOOL = (
    "You are a precise quantitative reasoning engine. Write self-contained Python code inside "
    "<tool_code>...</tool_code> tags that solves the problem and stores the final numeric answer "
    "in a variable named `result`. Do not import external modules."
)

SYSTEM_PROMPT_DIRECT = (
    "Solve the math problem concisely and end your response with `#### <number>`."
)

def parse_gold_number(answer_str: str) -> float:
    m = re.search(r"####\s*([-+]?[\d,]*\.?\d+)", answer_str)
    return float(m.group(1).replace(",", "")) if m else float("nan")

def parse_direct_number(text: str) -> float | None:
    m = re.search(r"####\s*([-+]?[\d,]*\.?\d+)", text)
    if m:
        return float(m.group(1).replace(",", ""))
    nums = re.findall(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", text)
    if nums:
        return float(nums[-1].replace(",", ""))
    return None

def is_numeric_match(pred: float | None, gold: float, tol: float = 1e-2) -> bool:
    if pred is None or np.isnan(pred) or np.isnan(gold):
        return False
    return abs(pred - gold) <= tol * max(1.0, abs(gold))

def bootstrap_ci(arr, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(arr, dtype=float)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(arr.mean()), 2), round(float(lo), 2), round(float(hi), 2)

def mcnemar_exact(hit_a, hit_b):
    a = np.asarray(hit_a, dtype=bool)
    b = np.asarray(hit_b, dtype=bool)
    n10 = int(np.sum(a & ~b))
    n01 = int(np.sum(~a & b))
    disc = n10 + n01
    pval = float(binomtest(n10, disc, 0.5).pvalue) if disc > 0 else 1.0
    return {"a_only": n10, "b_only": n01, "discordant": disc, "p_value": round(pval, 6), "significant_0_05": bool(pval < 0.05)}

def clear_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

@torch.no_grad()
def batched_generate_with_entropy(model, tokenizer, prompts: list[str], batch_size: int = 16, max_new_tokens: int = 160):
    model.eval()
    outputs_text, entropies, latencies_ms, token_counts = [], [], [], []
    tokenizer.padding_side = "left"

    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
        in_len = enc["input_ids"].shape[1]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=tokenizer.pad_token_id,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        batch_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = batch_ms / len(batch)

        seq = gen.sequences[:, in_len:]
        step_entropies = []
        for step_logits in gen.scores:
            probs = torch.softmax(step_logits.float(), dim=-1)
            ent = -(probs * torch.log(torch.clamp(probs, min=1e-12))).sum(dim=-1)
            step_entropies.append(ent.cpu().numpy())
        ent_mat = np.stack(step_entropies, axis=1)

        for b_idx in range(len(batch)):
            toks = seq[b_idx]
            valid_mask = (toks != tokenizer.pad_token_id).cpu().numpy()
            n_toks = max(int(valid_mask.sum()), 1)
            mean_ent = float(ent_mat[b_idx, :n_toks].mean())
            txt = tokenizer.decode(toks, skip_special_tokens=True)

            outputs_text.append(txt)
            entropies.append(round(mean_ent, 4))
            latencies_ms.append(round(per_item_ms, 2))
            token_counts.append(n_toks)

        del enc, gen, seq, step_entropies, ent_mat
        clear_gpu_memory()

    return outputs_text, entropies, latencies_ms, token_counts

class SFTCodeDataset(Dataset):
    def __init__(self, pairs: list[tuple[str, str]], tokenizer, max_len: int = 320):
        self.samples = []
        tokenizer.padding_side = "right"
        for prompt_str, target_str in pairs:
            full_text = prompt_str + target_str + tokenizer.eos_token
            p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
            f_ids = tokenizer(full_text, truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"]
            labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[min(len(p_ids), len(f_ids)):]
            self.samples.append((torch.tensor(f_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def collate_sft(batch, pad_id: int):
    max_l = max(x[0].size(0) for x in batch)
    inp_ids, lbls, masks = [], [], []
    for ids, lab in batch:
        pad_len = max_l - ids.size(0)
        inp_ids.append(torch.cat([ids, torch.full((pad_len,), pad_id, dtype=torch.long)]))
        lbls.append(torch.cat([lab, torch.full((pad_len,), -100, dtype=torch.long)]))
        masks.append(torch.cat([torch.ones(ids.size(0), dtype=torch.long), torch.zeros(pad_len, dtype=torch.long)]))
    return {"input_ids": torch.stack(inp_ids), "labels": torch.stack(lbls), "attention_mask": torch.stack(masks)}

def build_chat_prompt(tokenizer, system_msg: str, user_msg: str) -> str:
    msgs = [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def main():
    with open("configs/llmops_router.yaml") as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    model_id = cfg["model"]["base_model_id"]
    print(f"Loading base LLM: {model_id} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float16,
        device_map="auto",
    )

    ds_train = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=cfg["seed"]).select(range(cfg["training"]["rft_pool_size"]))
    ds_test = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=cfg["seed"]).select(range(cfg["training"]["eval_size"]))

    print("Mining verified Python tool trajectories via Rejection Sampling...", flush=True)
    rft_prompts = [build_chat_prompt(tokenizer, SYSTEM_PROMPT_TOOL, row["question"]) for row in ds_train]
    rft_outputs, _, _, _ = batched_generate_with_entropy(base_model, tokenizer, rft_prompts, batch_size=16, max_new_tokens=160)

    verified_pairs = []
    for row, prompt_str, out_str in zip(ds_train, rft_prompts, rft_outputs):
        gold = parse_gold_number(row["answer"])
        exec_res = execute_sandboxed_python(out_str)
        if exec_res["success"] and is_numeric_match(exec_res["result"], gold):
            clean_target = f"<tool_code>\n{exec_res['code']}\n</tool_code>"
            verified_pairs.append((prompt_str, clean_target))

    print(f"Rejection Sampling yield: {len(verified_pairs)}/{len(ds_train)} verified executable trajectories", flush=True)

    test_questions = [r["question"] for r in ds_test]
    test_golds = [parse_gold_number(r["answer"]) for r in ds_test]

    prompts_direct = [build_chat_prompt(tokenizer, SYSTEM_PROMPT_DIRECT, q) for q in test_questions]
    out_direct, ent_direct, lat_direct, tok_direct = batched_generate_with_entropy(base_model, tokenizer, prompts_direct, batch_size=16, max_new_tokens=160)
    hits_direct = [100.0 if is_numeric_match(parse_direct_number(o), g) else 0.0 for o, g in zip(out_direct, test_golds)]

    prompts_tool = [build_chat_prompt(tokenizer, SYSTEM_PROMPT_TOOL, q) for q in test_questions]
    out_base_tool, ent_base_tool, lat_base_tool, tok_base_tool = batched_generate_with_entropy(base_model, tokenizer, prompts_tool, batch_size=16, max_new_tokens=160)
    hits_base_tool, exec_ok_base = [], []
    for o, g in zip(out_base_tool, test_golds):
        res = execute_sandboxed_python(o)
        exec_ok_base.append(100.0 if res["success"] else 0.0)
        hits_base_tool.append(100.0 if (res["success"] and is_numeric_match(res["result"], g)) else 0.0)

    clear_gpu_memory()

    print("Training LoRA adapter on verified tool-use trajectories...", flush=True)
    lora_cfg = LoraConfig(
        r=cfg["model"]["lora_r"],
        lora_alpha=cfg["model"]["lora_alpha"],
        lora_dropout=cfg["model"]["lora_dropout"],
        target_modules=cfg["model"]["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    for p in peft_model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    peft_model.config.use_cache = False
    peft_model.enable_input_require_grads()
    peft_model.gradient_checkpointing_enable()
    peft_model.print_trainable_parameters()

    micro_bs = 2
    accum_steps = max(1, cfg["training"]["batch_size"] // micro_bs)
    sft_ds = SFTCodeDataset(verified_pairs, tokenizer, max_len=cfg["training"]["max_seq_len"])
    loader = DataLoader(sft_ds, batch_size=micro_bs, shuffle=True, collate_fn=lambda b: collate_sft(b, tokenizer.pad_token_id))
    optimizer = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=cfg["training"]["lr"], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")

    peft_model.train()
    for ep in range(cfg["training"]["epochs"]):
        ep_loss = 0.0
        optimizer.zero_grad()
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(peft_model.device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = peft_model(**batch).loss / accum_steps
            scaler.scale(loss).backward()
            ep_loss += float(loss.item()) * accum_steps

            if step % accum_steps == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

        print(f"  Epoch {ep+1}/{cfg['training']['epochs']} | Train Loss: {ep_loss / max(len(loader), 1):.4f}", flush=True)

    adapter_dir = "checkpoints/veriflow_lora_adapter"
    peft_model.save_pretrained(adapter_dir)

    peft_model.gradient_checkpointing_disable()
    peft_model.config.use_cache = True
    del optimizer, scaler, loader
    clear_gpu_memory()

    out_lora, ent_lora, lat_lora, tok_lora = batched_generate_with_entropy(peft_model, tokenizer, prompts_tool, batch_size=16, max_new_tokens=160)
    hits_lora, exec_ok_lora = [], []
    repair_indices, repair_prompts = [], []

    for idx, (q, o, g) in enumerate(zip(test_questions, out_lora, test_golds)):
        res = execute_sandboxed_python(o)
        exec_ok_lora.append(100.0 if res["success"] else 0.0)
        hits_lora.append(100.0 if (res["success"] and is_numeric_match(res["result"], g)) else 0.0)
        if not res["success"]:
            repair_indices.append(idx)
            repair_user = (
                f"Problem: {q}\n\nPrevious attempt:\n<tool_code>\n{res['code']}\n</tool_code>\n"
                f"Sandbox Error: {res['error']}\nFix the Python code inside <tool_code>...</tool_code> and store the answer in `result`."
            )
            repair_prompts.append(build_chat_prompt(tokenizer, SYSTEM_PROMPT_TOOL, repair_user))

    hits_repair = list(hits_lora)
    exec_ok_repair = list(exec_ok_lora)
    lat_repair = list(lat_lora)
    tok_repair = list(tok_lora)

    if repair_prompts:
        rep_outs, _, rep_lats, rep_toks = batched_generate_with_entropy(peft_model, tokenizer, repair_prompts, batch_size=16, max_new_tokens=160)
        for idx, ro, rlat, rtok in zip(repair_indices, rep_outs, rep_lats, rep_toks):
            r_res = execute_sandboxed_python(ro)
            lat_repair[idx] = round(lat_repair[idx] + rlat, 2)
            tok_repair[idx] = tok_repair[idx] + rtok
            if r_res["success"]:
                exec_ok_repair[idx] = 100.0
                hits_repair[idx] = 100.0 if is_numeric_match(r_res["result"], test_golds[idx]) else 0.0

    variants = [
        ("Base Zero-Shot (Direct CoT)", hits_direct, [0.0]*len(hits_direct), ent_direct, lat_direct, tok_direct),
        ("Base Zero-Shot + AST Sandbox", hits_base_tool, exec_ok_base, ent_base_tool, lat_base_tool, tok_base_tool),
        ("RFT-LoRA + AST Sandbox", hits_lora, exec_ok_lora, ent_lora, lat_lora, tok_lora),
        ("RFT-LoRA + Sandbox + Self-Repair", hits_repair, exec_ok_repair, ent_lora, lat_repair, tok_repair),
    ]

    rows = []
    for name, h_arr, ex_arr, ent_arr, lat_arr, tok_arr in variants:
        acc, lo, hi = bootstrap_ci(h_arr)
        rows.append({
            "System_Variant": name,
            "Accuracy (%)": acc,
            "95% Bootstrap CI": f"[{lo}, {hi}]",
            "Code_Exec_Valid (%)": round(float(np.mean(ex_arr)), 1),
            "Mean_Token_Entropy": round(float(np.mean(ent_arr)), 4),
            "Avg_Tokens": round(float(np.mean(tok_arr)), 1),
            "P50_Latency (ms)": round(float(np.percentile(lat_arr, 50)), 1),
            "P95_Latency (ms)": round(float(np.percentile(lat_arr, 95)), 1),
        })

    df_res = pd.DataFrame(rows)
    df_res.to_csv("results/rft_lora_ablation.csv", index=False)

    mcnemar_tests = {
        "DirectCoT_vs_BaseSandbox": mcnemar_exact(np.array(hits_direct) > 0, np.array(hits_base_tool) > 0),
        "BaseSandbox_vs_RFT_LoRA": mcnemar_exact(np.array(hits_base_tool) > 0, np.array(hits_lora) > 0),
        "RFT_LoRA_vs_SelfRepair": mcnemar_exact(np.array(hits_lora) > 0, np.array(hits_repair) > 0),
    }

    per_query_telemetry = {
        "questions": test_questions,
        "golds": test_golds,
        "hits_direct": hits_direct,
        "hits_base_tool": hits_base_tool,
        "hits_lora": hits_lora,
        "hits_repair": hits_repair,
        "ent_direct": ent_direct,
        "ent_lora": ent_lora,
        "lat_direct": lat_direct,
        "lat_lora": lat_lora,
        "lat_repair": lat_repair,
        "tok_direct": tok_direct,
        "tok_lora": tok_lora,
        "tok_repair": tok_repair,
    }

    with open("results/phase1_rft_lora_ablation.json", "w") as f:
        json.dump({
            "rft_verified_count": len(verified_pairs),
            "rft_pool_size": len(ds_train),
            "ablation_rows": rows,
            "mcnemar_tests": mcnemar_tests,
            "telemetry": per_query_telemetry,
        }, f, indent=2)

    print("\n=== Table 1: Rejection-Sampled LoRA & Sandboxed Execution Ablation (GSM8K, N=100) ===")
    print(df_res.to_markdown(index=False))

    print("\n=== Table 2: Paired Exact McNemar Significance Tests ===")
    print(pd.DataFrame([{"Comparison": k, **v} for k, v in mcnemar_tests.items()]).to_markdown(index=False))

if __name__ == "__main__":
    main()
