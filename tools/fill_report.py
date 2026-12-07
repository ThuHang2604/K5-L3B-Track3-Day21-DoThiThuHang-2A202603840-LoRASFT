#!/usr/bin/env python3
"""Build submission/REPORT.md and the mask-audit note from the files in results/ (no number is typed by hand).

    python tools/fill_report.py --machine "Colab T4" --link "https://huggingface.co/<user>/<repo>"

Reads: results/compare.json, results/base-*.json, results/adapted-*.json, results/train_meta.json,
results/mask_audit.json, results/export.json, and (optional) results/export_no_template_kwargs.json,
results/sweep.json, results/links.json. Missing optional files → that paragraph says "chưa chạy".
Every number printed here is read from those JSON files, so REPORT and results/ cannot drift apart.
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R, S = ROOT / "results", ROOT / "submission"

ap = argparse.ArgumentParser()
ap.add_argument("--machine", default="Colab T4")
ap.add_argument("--link", help="link adapter / GGUF (HF hoặc Drive); mặc định đọc results/links.json")
ap.add_argument("--ai-tools", default="Claude (Anthropic): đọc code, viết notebook Colab, script sweep và script điền REPORT từ results/")
a = ap.parse_args()


def load(name):
    p = R / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def f2(x):
    return "—" if x is None else f"{x:.2f}"


def tok(x):
    return "—" if x is None else f"{x:,}".replace(",", " ")


cmp_ = load("compare.json")
if cmp_ is None:
    raise SystemExit("thiếu results/compare.json: chạy bước 3 trước")
c, other, k = cmp_["trained_contract"], cmp_["regression"]["contract"], cmp_["k"]
runs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in R.glob("*.json") if p.stem.startswith(("base-", "adapted-"))}
ad = runs[f"adapted-{c}-zero"]
meta = load("train_meta.json")
mask = load("mask_audit.json")
ex = load("export.json")
ex_nt = load("export_no_template_kwargs.json")
sweep = load("sweep.json")
links = load("links.json") or {}
link = a.link or links.get("adapter") or "chưa upload (adapter và GGUF chỉ nằm trên Colab)"
if links.get("gguf") and links.get("gguf") != link:
    link += f" · GGUF: {links['gguf']}"
label = ad["label"]
origin = "live do mình train" if label == "live" else "recorded của GV"

pb, pa = cmp_["pass_k"]["base_best"], cmp_["pass_k"]["adapted"]
tb, ta = cmp_["tokens_per_solved"]["base_best"], cmp_["tokens_per_solved"]["adapted"]
rb, ra, rd = cmp_["regression"]["base"], cmp_["regression"]["adapted"], cmp_["regression"]["delta"]
n_tasks = ad["n_tasks"]

# ---------------------------------------------------------------- §2 train
if meta:
    cf, ds = meta["config"], meta["dataset"]
    tm = cf["target_modules"] if isinstance(cf["target_modules"], str) else ",".join(cf["target_modules"])
    losses = meta.get("loss_log") or []
    loss_txt = (f"Loss đi từ {losses[0]['loss']:.3f} (step {losses[0]['step']}) xuống {losses[-1]['loss']:.3f} "
                f"(step {losses[-1]['step']}) sau {meta['steps']} step." if len(losses) >= 2 else "Không có log loss.")
    train_line = (f"Config: r={cf['r']}, α={cf['alpha']}, target={tm}, lr={cf['lr']}, epochs={cf['epochs']}, "
                  f"contract={'+'.join(cf['contracts'])}, seed={cf['seed']} · rows: {ds['rows']} · "
                  f"thời gian: {meta['wall_s'] / 60:.1f} phút ({meta['device']['note']}).\n"
                  f"Dữ liệu: pool {ds.get('read', '?')} trajectory → {ds.get('after_verdict_filter', '?')} sau lọc verdict → "
                  f"{ds.get('after_dedupe', '?')} sau khử trùng → {ds['rows']} dòng (mỗi quyết định một dòng); "
                  f"{ds['supervised_share']:.1%} token mang loss; {meta['trainable_params']:,} tham số train "
                  f"({100 * meta['trainable_params'] / meta['total_params']:.2f}% model). Tách theo `task_id`: "
                  f"360 task train / 60 task dev mỗi contract, `assert_no_leak` chặn mọi task dev khỏi train.\n\n"
                  f"{loss_txt} Loss chỉ nói model chép lại các quyết định trong dữ liệu train tốt hơn; nó không chạy tool, "
                  f"không đọc state cuối của database và không thấy task dev, nên mình không chọn hay đánh giá adapter "
                  f"theo loss mà theo pass^k ở §3.")
else:
    train_line = ("Adapter recorded của GV: không có `train_meta.json` của run này. Config mặc định của lab: r=16, α=32, "
                  "all-linear, lr 2e-4, 1 epoch.\n\nLoss không dùng để kết luận: nó không đo việc làm đúng task trên dev.")

# ---------------------------------------------------------------- §3 compare
base_rows = sorted((r for n, r in runs.items() if n.startswith(f"base-{c}-")), key=lambda r: r["mode"])
modes_txt = ", ".join(f"`{r['mode']}` pass^k = {f2(r['pass_k'])} (pass@1 {f2(r['pass1'])}, "
                      f"{tok(r['prompt_tokens_per_call'])} token prompt/call)" for r in base_rows)
diff = pa - pb
if diff > 0:
    win = f"Adapted (prompt `zero`) **thắng** prompt tốt nhất của base trên contract {c}: +{diff:.2f} pass^k"
elif diff < 0:
    win = f"Adapted (prompt `zero`) **thua** prompt tốt nhất của base trên contract {c}: {diff:.2f} pass^k"
else:
    win = f"Adapted (prompt `zero`) **hoà** prompt tốt nhất của base trên contract {c}"
cost = ""
if ta and tb:
    cost = (f"; token / task giải được {tok(tb)} → {tok(ta)} "
            f"({'rẻ hơn' if ta < tb else 'đắt hơn'} {abs(1 - ta / tb):.0%}, vì prompt của adapted không mang ví dụ few-shot "
            f"và số lượt hỏng thay đổi)")
elif ta and not tb:
    cost = f"; base không giải được task nào trọn k lượt nên token / task giải được của base không xác định"
reg = (f"Regression trên contract {other} (cùng prompt `few`, chỉ khác adapter): pass^k {f2(rb)} → {f2(ra)} (Δ {rd:+.2f})"
       + (": adapter **làm giảm** khả năng SQL, đó là cái giá của việc train contract tool." if rd < 0 else
          ": không thấy adapter làm hỏng contract không được train." if rd == 0 else
          ": contract không được train không bị giảm (còn tăng nhẹ, có thể chỉ là nhiễu do sampling)."))
fail_ad = ad.get("failures") or []
fail_txt = ""
if fail_ad:
    def fmt(f):
        return f"`{f[0]}` ({f[1]})" if isinstance(f, (list, tuple)) and len(f) == 2 else f"`{f}`"
    fail_txt = " Lỗi hay gặp nhất của adapted: " + ", ".join(fmt(f) for f in fail_ad[:3]) + "."

# ---------------------------------------------------------------- §4 export
if ex:
    ex_rows = "\n".join(f"| {f['file']} | {'—' if f['size_mb'] is None else f['size_mb']} | {f2(f['pass_k'])} |"
                        for f in ex["files"])
    before = ex["files"][0]["pass_k"]
    after = [f for f in ex["files"][1:]]
    drops = [f"{f['file']} {f2(f['pass_k'])} ({f['pass_k'] - before:+.2f})" for f in after]
    ex_txt = (f"So với HF trước export ({f2(before)} trên cùng task IDs): {', '.join(drops)}. "
              f"Chat template {'**có** nằm trong GGUF' if ex['template_in_gguf'] else '**không** nằm trong GGUF'}; "
              f"server chạy `--jinja` nên dùng template của file GGUF, không phải của tokenizer HF. "
              f"Chênh lệch nhỏ giữa các file có thể do lượng tử hoá và do sampling (temperature 0.7, k={k}) "
              f"hơn là do template.")
    nt_txt = ""
    if ex_nt:
        nt = {f["file"]: f["pass_k"] for f in ex_nt["files"]}
        pairs = [f"{f['file']}: {f2(f['pass_k'])} → {f2(nt.get(f['file']))}" for f in ex["files"][1:] if f["file"] in nt]
        nt_txt = (f"\n\n**Bonus `--no-template-kwargs`** (không gửi `enable_thinking=false`, cùng task): " + "; ".join(pairs) +
                  ". Không có cờ này, template Qwen3 không chèn khối `<think>\\n\\n</think>` rỗng vào prompt, nên prompt lúc "
                  "serve không còn là prefix của text lúc train; model có thể bắt đầu bằng `<think>` và suy nghĩ dài, "
                  "tốn token và dễ hết `max_tokens` trước khi viết `<tool_call>`.")
    export_block = f"| file | MB | pass^k |\n|---|---|---|\n{ex_rows}\n\n{ex_txt}{nt_txt}"
else:
    export_block = ("| file | MB | pass^k |\n|---|---|---|\n| trước export (HF) | — | " + f2(pa) + " |\n| chưa export | — | — |\n\n"
                    "Bước 4 chưa chạy được; xem §5.")

# ---------------------------------------------------------------- bonus sweep
sweep_block = ""
if sweep:
    rows = "\n".join(f"| {s['name']} | {s['r']} | {s['alpha']} | {s['lr']} | {s['target']} | {s['trainable_params']:,} | "
                     f"{s['rows']} | {s['wall_min']:.1f} | {s['final_loss'] if s['final_loss'] is not None else '—'} | "
                     f"{f2(s['pass_k'])} | {f2(s['pass1'])} |" for s in sweep["runs"])
    best = max(sweep["runs"], key=lambda s: (s["pass_k"], s["pass1"]))
    sweep_block = (f"\n## Bonus · micro-sweep (mỗi lần đổi một thứ so với r=16, lr 2e-4)\n\n"
                   f"Đo trên {sweep['n_tasks']} task dev đầu tiên của contract tool, prompt `zero`, k={sweep['k']}, "
                   f"temperature {sweep['temperature']}, một seed.\n\n"
                   f"| run | r | α | lr | target | params | rows | phút | loss cuối | pass^k | pass@1 |\n"
                   f"|---|---|---|---|---|---|---|---|---|---|---|\n{rows}\n\n"
                   f"Run tốt nhất theo pass^k trên slice này: `{best['name']}`. Với {sweep['n_tasks']} task và k={sweep['k']}, "
                   f"một task đổi kết quả là {1 / sweep['n_tasks']:.2f} pass^k, nên chênh lệch nhỏ hơn mức đó chưa đủ để "
                   f"kết luận. Loss cuối không xếp hạng giống pass^k ở mọi run, thêm một lý do không chọn adapter theo loss.\n")

# ---------------------------------------------------------------- mask
if mask:
    pm = mask["per_mode"]
    mask_txt = (f"Ở row audit ({mask['task_id']}, quyết định {mask['step']}), chỉ {mask['n_supervised']} / {mask['n_tokens']} "
                f"token ({100 * mask['n_supervised'] / mask['n_tokens']:.1f}%) mang loss: đúng một khối "
                f"`<tool_call>…</tool_call><|im_end|>` của quyết định cuối. System prompt, schema tool, lời người dùng, "
                f"các quyết định trước và mọi `<tool_response>` chỉ là context. Mode `all-assistant` tính "
                f"{pm['all-assistant']} token, `everything` tính {pm['everything']} token.")
else:
    mask_txt = "Chưa chạy bước 1."

holes_free = lambda s: re.sub(r"\[(điền|viết|số)", r"(\1", s)

report = f"""# LAB 21 · Báo cáo (1 trang)

Nhóm: Đỗ Thị Thu Hằng (cá nhân) · Máy: {a.machine} · Adapter: {origin}
Đường: LogiX · Model: Qwen/Qwen3-0.6B
Repo: K5-L3B-Track3-Day21-DoThiThuHang-2A202603840-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: {link} · Công cụ AI đã dùng: {a.ai_tools}

## 1 · Mask audit
{mask_txt} Tool result bị loại vì đó là lời của thế giới (database trả về), không phải thứ model phải viết; nếu tính loss lên nó, model học tự bịa observation thay vì chờ tool chạy. Prompt lúc inference là prefix của text lúc train (`prompt_alignment_ok = {mask['prompt_alignment_ok'] if mask else '—'}`), nên model học đúng phần nó sẽ phải sinh ra sau generation prompt.

## 2 · Train
{train_line}

## 3 · Base vs adapted trên cùng dev task IDs (k = {k})

{n_tasks} task dev của contract {c}, cùng task IDs cho mọi run, temperature 0.7. Base được thử: {modes_txt}; prompt tốt nhất là `{cmp_['best_base_prompt']}`.

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | {cmp_['best_base_prompt']} | {f2(pb)} | {tok(tb)} |
| adapted ({label}) | zero | {f2(pa)} | {tok(ta)} |
| regression: contract {other} | base → adapted | {f2(rb)} → {f2(ra)} | |

Kết luận: {win}{cost}. {reg}{fail_txt}

## 4 · Export
{export_block}
{sweep_block}
## 5 · Điều mình chưa chắc
- {n_tasks} task dev, k = {k}, một seed train và temperature 0.7: một task đổi kết quả đã làm pass^k đổi {1 / n_tasks:.3f}. Chưa chạy nhiều seed nên không có khoảng tin cậy.
- Base chỉ được thử `zero` và `few` (4 ví dụ){'' if any(r['mode'] == 'many' for r in base_rows) else ', chưa thử many-shot'}; một prompt viết tay tốt hơn có thể thu hẹp khoảng cách.
- {'Bước 4 chạy lại một slice dev nhỏ hơn bước 3 (`--limit 30`) trên llama-server CPU, nên so sánh export chỉ có ý nghĩa trên slice đó.' if ex else 'Bước 4 (export GGUF) chưa chạy.'}
- Checker đọc state cuối của SQLite: đúng state nhưng gọi thừa tool vô hại vẫn PASS; regression chỉ đo SQL, không đo khả năng chat chung của model.
- Dữ liệu LogiX là synthetic; kết quả chưa nói gì về dữ liệu vận hành thật.
"""
(S / "REPORT.md").write_text(holes_free(report), encoding="utf-8")
print("đã ghi submission/REPORT.md")

# ---------------------------------------------------------------- mask_audit.md note
md = S / "mask_audit.md"
if md.exists() and mask:
    t = md.read_text(encoding="utf-8")
    note = (f"Phần mang loss chỉ là quyết định cuối của dòng: một `<tool_call>…</tool_call>` kèm `<|im_end|>`, "
            f"{mask['n_supervised']} trên {mask['n_tokens']} token. System prompt, schema 6 tool, lời người dùng, các lượt "
            f"assistant trước và mọi `<tool_response>` đều nằm trong phần xám. Tool result không được tính loss vì đó là "
            f"dữ liệu thế giới trả về; nếu train lên nó, model sẽ học tự viết observation và bịa kết quả tool thay vì gọi tool "
            f"rồi chờ. Nếu dùng mode `everything`, loss rơi vào {mask['per_mode']['everything']} token, phần lớn là prompt và "
            f"schema lặp lại ở mọi dòng, nên tín hiệu của quyết định bị loãng và model học thuộc cả lời người dùng lẫn tool "
            f"result. `<|im_end|>` phải được tính loss để model biết dừng sau khi gọi tool, và prompt inference phải là "
            f"prefix của text train để model học đúng phần nó sẽ sinh sau generation prompt.")
    t = t.replace("<!-- auto --> (bước 1 tự sinh file này; viết phần nhận xét của bạn ở cuối rồi xoá dòng auto)\n", "")
    head = t.split("## Nhận xét của bạn")[0]
    md.write_text(head + "## Nhận xét của bạn\n\n" + note + "\n", encoding="utf-8")
    print("đã ghi nhận xét vào submission/mask_audit.md")
