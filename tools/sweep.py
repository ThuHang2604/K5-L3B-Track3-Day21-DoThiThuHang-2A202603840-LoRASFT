#!/usr/bin/env python3
"""Bonus · micro-sweep: change ONE thing at a time from the default (r=16, α=32, lr 2e-4, all-linear).

    python tools/sweep.py --limit 20                 # r 4/64, lr 5e-5/5e-4, attention-only; reuses adapters/n21-lora
    python tools/sweep.py --limit 20 --only r4 lr5e-4

Each run: train (same data, same seed, α = 2r so α/r stays 2) → adapted · tool · zero on the first N dev tasks, k=3.
Writes results/sweep.json and results/sweep.md (file names do not start with base-/adapted-, so verify.py ignores them).
The default run is re-evaluated on the same slice so every row is comparable.
"""
import argparse
import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from labkit import data, evaluate  # noqa: E402
from labkit.generate import HFBackend  # noqa: E402
from labkit.train import Config, train  # noqa: E402

# name → (r, alpha, lr, target). One change per row versus "default".
# attn-qv-r64: q_proj,v_proj only, r raised to 64 so trainable params (~9.2M) are close to all-linear r=16 (~10.1M).
PLAN = {
    "default": (16, 32, 2e-4, "all-linear"),
    "r4": (4, 8, 2e-4, "all-linear"),
    "r64": (64, 128, 2e-4, "all-linear"),
    "lr5e-5": (16, 32, 5e-5, "all-linear"),
    "lr5e-4": (16, 32, 5e-4, "all-linear"),
    "attn-qv": (16, 32, 2e-4, "q_proj,v_proj"),
    "attn-qv-r64": (64, 128, 2e-4, "q_proj,v_proj"),
}

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=20)
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--only", nargs="+", choices=list(PLAN))
ap.add_argument("--default-adapter", default="adapters/n21-lora", help="reuse the main run instead of retraining it")
ap.add_argument("--batch", type=int, default=16)
a = ap.parse_args()

dev = [t for t in data.load_tasks() if t["split"] == "dev" and t["contract"] == "tool"][: a.limit]
out_json = ROOT / "results" / "sweep.json"
prev = json.loads(out_json.read_text()) if out_json.exists() else {"runs": []}
done = {r["name"]: r for r in prev["runs"]}

for name in a.only or PLAN:
    r, alpha, lr, target = PLAN[name]
    adir = ROOT / a.default_adapter if name == "default" else ROOT / f"adapters/sweep-{name}"
    if not (adir / "adapter_config.json").exists():
        tm = target if target == "all-linear" else target.split(",")
        cfg = Config(contracts=("tool",), r=r, alpha=alpha, lr=lr, target_modules=tm, out=str(adir.relative_to(ROOT)))
        print(f"\n== train {name}: r={r} α={alpha} lr={lr} target={target} ==", flush=True)
        train(cfg)
        gc.collect()
    meta = json.loads((adir / "train_meta.json").read_text())
    print(f"\n== eval {name} on {len(dev)} dev tasks, k={a.k} ==", flush=True)
    be = HFBackend(adapter=str(adir))
    res = evaluate.run(be, dev, "tool", mode="zero", k=a.k, temperature=a.temperature, batch_size=a.batch, label="live")
    evaluate.save(res, f"sweep-{name}")
    del be
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    log = meta.get("loss_log") or []
    done[name] = {"name": name, "r": r, "alpha": alpha, "lr": lr, "target": target,
                  "trainable_params": meta["trainable_params"], "rows": meta["dataset"]["rows"],
                  "wall_min": round(meta["wall_s"] / 60, 1), "final_loss": log[-1]["loss"] if log else None,
                  "pass_k": res["pass_k"], "pass1": res["pass1"], "tokens_per_solved": res["tokens_per_solved"],
                  "task_ids": res["task_ids"]}
    out = {"n_tasks": len(dev), "k": a.k, "temperature": a.temperature,
           "runs": [done[n] for n in PLAN if n in done]}
    out_json.write_text(json.dumps(out, indent=1), encoding="utf-8")

out = json.loads(out_json.read_text())
assert len({tuple(r["task_ids"]) for r in out["runs"]}) == 1, "every sweep run must use the same task IDs"
md = ["| run | r | α | lr | target | params | pass^k | pass@1 | loss cuối |", "|---|---|---|---|---|---|---|---|---|"]
md += [f"| {r['name']} | {r['r']} | {r['alpha']} | {r['lr']} | {r['target']} | {r['trainable_params']:,} | "
       f"{r['pass_k']:.2f} | {r['pass1']:.2f} | {r['final_loss']} |" for r in out["runs"]]
(ROOT / "results" / "sweep.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
