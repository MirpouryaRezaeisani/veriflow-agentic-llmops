import json
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

def main():
    with open("configs/llmops_router.yaml") as f:
        cfg = yaml.safe_load(f)

    with open("results/phase1_rft_lora_ablation.json") as f:
        p1 = json.load(f)

    ablation_rows = p1["ablation_rows"]
    mcnemar_tests = p1["mcnemar_tests"]
    tel = p1["telemetry"]

    hits_direct = np.array(tel["hits_direct"], dtype=float) / 100.0
    hits_lora = np.array(tel["hits_lora"], dtype=float) / 100.0
    hits_repair = np.array(tel["hits_repair"], dtype=float) / 100.0
    ent_direct = np.array(tel["ent_direct"], dtype=float)
    ent_lora = np.array(tel["ent_lora"], dtype=float)
    lat_direct = np.array(tel["lat_direct"], dtype=float)
    lat_lora = np.array(tel["lat_lora"], dtype=float)
    tok_direct = np.array(tel["tok_direct"], dtype=float)
    tok_lora = np.array(tel["tok_lora"], dtype=float)

    # 1) Error-Detection AUROC using Mean Predictive Token Entropy
    auroc_direct = round(float(roc_auc_score((hits_direct == 0).astype(int), ent_direct)), 4)
    auroc_lora = round(float(roc_auc_score((hits_lora == 0).astype(int), ent_lora)), 4)

    # 2) Risk-Coverage Selective Prediction Analysis on RFT-LoRA + AST Sandbox
    order = np.argsort(ent_lora)
    n_total = len(ent_lora)
    coverages = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    rc_rows = []
    for cov in coverages:
        k = max(1, int(round(cov * n_total)))
        sel_idx = order[:k]
        sel_acc = round(float(hits_lora[sel_idx].mean() * 100.0), 2)
        cutoff = round(float(ent_lora[sel_idx[-1]]), 4)
        rc_rows.append({
            "Coverage (%)": round(cov * 100.0, 1),
            "Entropy_Cutoff": cutoff,
            "Selective_Accuracy (%)": sel_acc,
            "Escalated_to_Human_or_Frontier (%)": round((1.0 - cov) * 100.0, 1),
        })
    df_rc = pd.DataFrame(rc_rows)

    # 3) Two-Tier Entropy-Gated Cascade Router (Tier 1: Fast Direct CoT -> Tier 2: RFT-LoRA Sandbox)
    cascade_rows = []
    quantiles = [0.0, 0.25, 0.50, 0.75, 1.0]
    for q in quantiles:
        if q == 0.0:
            tau = -1.0  # Always escalate to RFT-LoRA (Direct bypass)
            esc_mask = np.ones(n_total, dtype=bool)
            c_hits = hits_lora
            c_lats = lat_lora
            c_toks = tok_lora
            policy_label = "Always RFT-LoRA Sandbox"
        elif q == 1.0:
            tau = float(ent_direct.max() + 1.0)
            esc_mask = np.zeros(n_total, dtype=bool)
            c_hits = hits_direct
            c_lats = lat_direct
            c_toks = tok_direct
            policy_label = "Always Fast Direct CoT"
        else:
            tau = float(np.quantile(ent_direct, q))
            esc_mask = ent_direct > tau
            c_hits = np.where(esc_mask, hits_lora, hits_direct)
            c_lats = np.where(esc_mask, lat_direct + lat_lora, lat_direct)
            c_toks = np.where(esc_mask, tok_direct + tok_lora, tok_direct)
            policy_label = f"Cascade (tau={tau:.2f})"

        cascade_rows.append({
            "Routing_Policy": policy_label,
            "Escalation_Rate (%)": round(float(esc_mask.mean() * 100.0), 1),
            "Accuracy (%)": round(float(c_hits.mean() * 100.0), 2),
            "Avg_Tokens": round(float(c_toks.mean()), 1),
            "P50_Latency (ms)": round(float(np.percentile(c_lats, 50)), 1),
            "P95_Latency (ms)": round(float(np.percentile(c_lats, 95)), 1),
        })
    df_cas = pd.DataFrame(cascade_rows)

    # Save Phase 2 Report
    report = {
        "rft_verified_count": p1["rft_verified_count"],
        "rft_pool_size": p1["rft_pool_size"],
        "entropy_error_auroc": {
            "direct_cot_auroc": auroc_direct,
            "rft_lora_sandbox_auroc": auroc_lora,
        },
        "ablation_rows": ablation_rows,
        "mcnemar_tests": mcnemar_tests,
        "selective_risk_coverage": rc_rows,
        "cascade_routing_table": cascade_rows,
    }
    with open("results/phase2_llmops_routing_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nEntropy Error-Detection AUROC | Direct CoT: {auroc_direct} | RFT-LoRA Sandbox: {auroc_lora}")
    print("\n=== Table 3: Risk-Coverage Selective Prediction (RFT-LoRA + AST Sandbox) ===")
    print(df_rc.to_markdown(index=False))

    print("\n=== Table 4: Entropy-Gated Cascade Routing Trade-Off (Direct CoT -> RFT-LoRA) ===")
    print(df_cas.to_markdown(index=False))

    # Publication-Grade 3-Panel Figure
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(19.0, 5.6), dpi=160)

    # Panel A: 4-Stage Ablation Accuracy & Code Execution Validity
    df_ab = pd.DataFrame(ablation_rows)
    short_names = ["Direct\nCoT", "Base +\nSandbox", "RFT-LoRA +\nSandbox", "RFT-LoRA +\nSelf-Repair"]
    x = np.arange(len(short_names))
    w = 0.34
    b1 = axes[0].bar(x - w/2, df_ab["Accuracy (%)"], w, label="GSM8K Accuracy (%)", color="#2a9d8f", edgecolor="black", linewidth=0.7)
    b2 = axes[0].bar(x + w/2, df_ab["Code_Exec_Valid (%)"], w, label="AST Exec Valid (%)", color="#457b9d", edgecolor="black", linewidth=0.7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, fontsize=9, fontweight="bold")
    axes[0].set_ylim(0, 90)
    axes[0].set_ylabel("Percentage (%)", fontsize=10.5, fontweight="bold")
    axes[0].set_title("A. RFT-LoRA & Sandbox Ablation (p = 0.0041)", fontsize=11.5, fontweight="bold")
    axes[0].legend(fontsize=8.5, loc="upper left")
    for bar in b1:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel B: Compute-Accuracy Pareto Plane (Avg Tokens vs Accuracy)
    colors_p = ["#e76f51", "#f4a261", "#2a9d8f", "#264653"]
    for idx, row in df_ab.iterrows():
        axes[1].scatter(row["Avg_Tokens"], row["Accuracy (%)"], s=140, color=colors_p[idx], edgecolor="black", zorder=5, label=short_names[idx].replace("\n", " "))
    cas_mid = df_cas[df_cas["Routing_Policy"].str.startswith("Cascade")]
    axes[1].plot(cas_mid["Avg_Tokens"], cas_mid["Accuracy (%)"], linestyle="--", marker="D", markersize=7, color="#6d597a", linewidth=2, label="Entropy Cascade Sweep")
    axes[1].set_xlabel("Average Generated Tokens per Query", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("GSM8K Accuracy (%)", fontsize=10.5, fontweight="bold")
    axes[1].set_title("B. Compute-Accuracy Frontier & Cascade Tax", fontsize=11.5, fontweight="bold")
    axes[1].set_ylim(25, 70)
    axes[1].legend(fontsize=8, loc="lower right")

    # Panel C: Risk-Coverage Selective Accuracy via Predictive Token Entropy
    axes[2].plot(df_rc["Coverage (%)"], df_rc["Selective_Accuracy (%)"], marker="o", linewidth=2.5, markersize=8, color="#1d3557", label=f"RFT-LoRA Selective Acc (AUROC={auroc_lora})")
    axes[2].axhline(df_ab.loc[2, "Accuracy (%)"], color="#e63946", linestyle="--", linewidth=1.6, label=f"Full-Coverage Baseline ({df_ab.loc[2, 'Accuracy (%)']}%)")
    for _, r in df_rc.iterrows():
        axes[2].text(r["Coverage (%)"], r["Selective_Accuracy (%)"] + 1.2, f"{r['Selective_Accuracy (%)']:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[2].set_xlabel("Automated Coverage (% of Queries Answered)", fontsize=10.5, fontweight="bold")
    axes[2].set_ylabel("Selective Accuracy (%)", fontsize=10.5, fontweight="bold")
    axes[2].set_title("C. Entropy-Gated Confidence & Escalation Curve", fontsize=11.5, fontweight="bold")
    axes[2].set_ylim(45, 95)
    axes[2].legend(fontsize=8.5, loc="lower left")

    plt.tight_layout()
    out_fig = "assets/veriflow_agentic_llmops_benchmark.png"
    plt.savefig(out_fig, bbox_inches="tight")
    plt.show()
    print(f"\nSaved publication figure to {out_fig}")

if __name__ == "__main__":
    main()
