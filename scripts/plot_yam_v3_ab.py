"""Plot FLOPs-matched Loom-YAM v3 K=2 MQA A/B curves (Control first-need vs Experiment post-loop).

Produces a clean 3-panel publication figure:
  - Panel A: Held-out val_loss (overall & t>=256 global MQA) vs tokens seen (M)
  - Panel B: Position-split val_loss gap (post_loop - control) for t<256 (local SWA) vs t>=256 vs t>=1024
  - Panel C: LR sweep summary + final passkey retrieval NLL / exact accuracy
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

try:
  import qualia
except ImportError:
  qualia = None

LOG_DIR = Path("results") if Path("results/ab_control_summary.json").exists() else Path("yam_v3_ab/logs")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _load_eval_series(jsonl_path: Path) -> list[dict]:
  rows = []
  for ln in jsonl_path.read_text().splitlines():
    obj = json.loads(ln)
    if "eval" in obj:
      rows.append(obj["eval"])
  return rows


def main():
  ctrl_ev = _load_eval_series(LOG_DIR / "ab_control.jsonl")
  post_ev = _load_eval_series(LOG_DIR / "ab_post_loop.jsonl")
  ctrl_sum = json.loads((LOG_DIR / "ab_control_summary.json").read_text())
  post_sum = json.loads((LOG_DIR / "ab_post_loop_summary.json").read_text())

  plt.rcParams.update({
      "font.family": "DejaVu Sans",
      "axes.spines.top": False,
      "axes.spines.right": False,
      "axes.grid": True,
      "grid.alpha": 0.25,
      "grid.linestyle": "--",
  })
  fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 4.7), constrained_layout=True)

  tc = [r["tokens_m"] for r in ctrl_ev]
  tp = [r["tokens_m"] for r in post_ev]

  # Panel A: Held-out val_loss curves
  ax1.plot(tc, [r["val_ge256"] for r in ctrl_ev], color="#475569", marker="o", lw=2.2, ms=4.5, label="Control [0,1,2,3,6,6] t≥256")
  ax1.plot(tp, [r["val_ge256"] for r in post_ev], color="#2563EB", marker="s", lw=2.4, ms=4.8, label="Post-Loop [6,6,6,6,6,6] t≥256")
  ax1.plot(tc, [r["val_lt256"] for r in ctrl_ev], color="#94A3B8", ls="--", lw=1.4, label="Control t<256 (SWA only)")
  ax1.plot(tp, [r["val_lt256"] for r in post_ev], color="#60A5FA", ls="--", lw=1.4, label="Post-Loop t<256 (SWA only)")
  ax1.set_xlabel("Tokens Seen (M)", fontsize=9.5, fontweight="bold")
  ax1.set_ylabel("Held-Out Cross-Entropy Loss (nats)", fontsize=9.5, fontweight="bold")
  ax1.set_title("A. Held-Out Validation Loss (Fixed Section-6 Val)", fontsize=10.2, fontweight="bold", pad=8)
  ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E2E8F0", fontsize=7.8, loc="upper right")

  # Panel B: Delta (Post-Loop - Control) by position band over training (< 0 means Post-Loop wins!)
  n_common = min(len(ctrl_ev), len(post_ev))
  xs = [ctrl_ev[i]["tokens_m"] for i in range(n_common)]
  d_lt = [post_ev[i]["val_lt256"] - ctrl_ev[i]["val_lt256"] for i in range(n_common)]
  d_ge = [post_ev[i]["val_ge256"] - ctrl_ev[i]["val_ge256"] for i in range(n_common)]
  d_1k = [post_ev[i]["val_ge1024"] - ctrl_ev[i]["val_ge1024"] for i in range(n_common)]
  ax2.axhline(0.0, color="#0F172A", lw=1.1, ls=":")
  ax2.plot(xs, d_lt, color="#94A3B8", marker="o", ls="--", lw=1.6, ms=4.0, label="Δ t<256 (SWA sanity)")
  ax2.plot(xs, d_ge, color="#2563EB", marker="s", lw=2.3, ms=5.0, label="Δ t≥256 (Global MQA)")
  ax2.plot(xs, d_1k, color="#059669", marker="^", lw=2.0, ms=4.8, label="Δ t≥1024 (Long-range)")
  ax2.set_xlabel("Tokens Seen (M)", fontsize=9.5, fontweight="bold")
  ax2.set_ylabel("Δ Val Loss: Post-Loop − Control (nats)", fontsize=9.5, fontweight="bold")
  ax2.set_title("B. Global MQA Advantage (<0 = Post-Loop Wins)", fontsize=10.2, fontweight="bold", pad=8)
  ax2.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E2E8F0", fontsize=8.0, loc="best")

  # Panel C: Paired n=512 (1.05M tok) delta (Post-Loop - Control) ± SE with two-sided p-values
  paired_path = LOG_DIR / "ab_paired_eval_512.json"
  if paired_path.exists():
    pr = {r["band"]: r for r in json.loads(paired_path.read_text())}
    bands = ["lt256", "all", "ge256", "ge1024"]
    labels = ["Local\n(t<256)", "All\n(0–2048)", "Global\n(t≥256)", "Long\n(t≥1024)"]
    deltas = [pr[b]["delta_post_minus_ctrl"] * 1000.0 for b in bands]  # in millinats (1e-3 nats)
    ses = [pr[b]["paired_se"] * 1000.0 for b in bands]
    pvals = [pr[b]["p_value"] for b in bands]
    cols = ["#94A3B8", "#60A5FA", "#2563EB", "#059669"]
    x = np.arange(len(bands))
    ax3.axhline(0.0, color="#0F172A", lw=1.1, ls=":")
    bars = ax3.bar(x, deltas, yerr=ses, capsize=4, width=0.56, color=cols, edgecolor="#1E293B", linewidth=0.6)
    ylo = min(d - s for d, s in zip(deltas, ses)) - 1.6
    yhi = max(d + s for d, s in zip(deltas, ses)) + 1.8
    ax3.set_ylim(ylo, yhi)
    for bar, d, s, pv in zip(bars, deltas, ses, pvals):
      p_str = f"p={pv:.3f}" if pv >= 0.001 else "p<0.001"
      star = "**" if pv < 0.01 else ("*" if pv < 0.05 else "")
      y_txt = (d - s - 0.25) if d < 0 else (d + s + 0.20)
      va = "top" if d < 0 else "bottom"
      ax3.text(bar.get_x() + bar.get_width() / 2, y_txt, f"{d:+.2f}m{star}\n({p_str})", ha="center", va=va, fontsize=7.8, fontweight="bold" if star else "normal")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8.5)
    ax3.set_ylabel("Δ Val Loss: Post-Loop − Control (millinats)", fontsize=9.2, fontweight="bold")
    pk_acc_c = pr["passkey_n64_acc"]["control_loss"] * 100.0
    pk_acc_p = pr["passkey_n64_acc"]["post_loop_loss"] * 100.0
    pk_nll_c = pr["passkey_n64_nll"]["control_loss"]
    pk_nll_p = pr["passkey_n64_nll"]["post_loop_loss"]
    ax3.set_title(
        f"C. Paired Held-Out Test (n=512, 1.05M tok)\nPasskey (n=64): {pk_acc_c:.1f}% vs {pk_acc_p:.1f}% (NLL {pk_nll_c:.2f} vs {pk_nll_p:.2f})",
        fontsize=9.4, fontweight="bold", pad=8,
    )
  else:
    metrics = ["val_all", "val_lt256", "val_ge256", "val_ge1024"]
    labels = ["All\n(0–2048)", "Local\n(<256)", "Global\n(≥256)", "Long\n(≥1024)"]
    x = np.arange(len(metrics))
    w = 0.35
    c_vals = [ctrl_sum[m] for m in metrics]
    p_vals = [post_sum[m] for m in metrics]
    ax3.bar(x - w / 2, c_vals, w, color="#64748B", label="Control [0,1,2,3,6,6]")
    ax3.bar(x + w / 2, p_vals, w, color="#2563EB", label="Post-Loop [6,6,6,6,6,6]")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8.5)
    ax3.set_ylabel("Final Held-Out Loss (nats)", fontsize=9.5, fontweight="bold")
    ax3.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E2E8F0", fontsize=7.8, loc="upper right")

  out_png = FIG_DIR / "yam_v3_k2_mqa_ab.png"
  out_svg = FIG_DIR / "yam_v3_k2_mqa_ab.svg"
  fig.savefig(out_png, dpi=220, bbox_inches="tight", facecolor="white")
  if qualia is not None:
    qualia.save_figure(fig, str(out_svg))
  else:
    fig.savefig(out_svg, bbox_inches="tight", facecolor="white")
  plt.close(fig)
  print(f"Saved A/B figure -> {out_png} & {out_svg}", flush=True)


if __name__ == "__main__":
  main()
