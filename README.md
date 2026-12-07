# LAB 21 · Báo cáo (1 trang)
 
Nhóm: Đỗ Thị Thu Hằng (cá nhân) · Máy: Colab T4 · Adapter: live do mình train
Đường: LogiX · Model: Qwen/Qwen3-0.6B
Repo: K5-L3B-Track3-Day21-DoThiThuHang-2A202603840-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: chưa upload (adapter và GGUF chỉ nằm trên Colab) · Công cụ AI đã dùng: Claude (notebook, script), GitHub Copilot
 
## 1 · Mask audit
Ở row audit (A-0002, quyết định 3), chỉ 37 / 1194 token (3.1%) mang loss: đúng một khối `<tool_call>…</tool_call><|im_end|>` của quyết định cuối. System prompt, schema tool, lời người dùng, các quyết định trước và mọi `<tool_response>` chỉ là context. Mode `all-assistant` tính 106 token, `everything` tính 1194 token. Tool result bị loại vì đó là lời của thế giới (database trả về), không phải thứ model phải viết; nếu tính loss lên nó, model học tự bịa observation thay vì chờ tool chạy. Prompt lúc inference là prefix của text lúc train (`prompt_alignment_ok = True`), nên model học đúng phần nó sẽ phải sinh ra sau generation prompt.
 
## 2 · Train
Config: r=16, α=32, target=all-linear, lr=0.0002, epochs=1.0, contract=tool, seed=21 · rows: 1040 · thời gian: 11.0 phút (Tesla T4: compute 7.x < 8.0 → fp16 (bf16 would be emulated)).
Dữ liệu: pool 1058 trajectory → 782 sau lọc verdict → 727 sau khử trùng → 1040 dòng (mỗi quyết định một dòng); 3.1% token mang loss; 10,092,544 tham số train (1.67% model). Tách theo `task_id`: 360 task train / 60 task dev mỗi contract, `assert_no_leak` chặn mọi task dev khỏi train.
 
Loss đi từ 0.646 (step 5) xuống 0.005 (step 130) sau 130 step. Loss chỉ nói model chép lại các quyết định trong dữ liệu train tốt hơn; nó không chạy tool, không đọc state cuối của database và không thấy task dev, nên mình không chọn hay đánh giá adapter theo loss mà theo pass^k ở §3.
 
## 3 · Base vs adapted trên cùng dev task IDs (k = 3)
 
30 task dev của contract tool, cùng task IDs cho mọi run, temperature 0.7. Base được thử: `few` pass^k = 0.37 (pass@1 0.39, 1 924 token prompt/call), `zero` pass^k = 0.13 (pass@1 0.20, 948 token prompt/call); prompt tốt nhất là `few`.
 
| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | few | 0.37 | 10 599 |
| adapted (live) | zero | 0.97 | 3 006 |
| regression: contract sql | base → adapted | 0.13 → 0.07 | |
 
Kết luận: Adapted (prompt `zero`) **thắng** prompt tốt nhất của base trên contract tool: +0.60 pass^k; token / task giải được 10 599 → 3 006 (rẻ hơn 72%, vì prompt của adapted không mang ví dụ few-shot và số lượt hỏng thay đổi). Regression trên contract sql (cùng prompt `few`, chỉ khác adapter): pass^k 0.13 → 0.07 (Δ -0.07): giảm từ 4 xuống 2 task trên 30, cùng hướng với việc chỉ train contract tool, nhưng chênh lệch quá nhỏ để chắc chắn không phải do nhiễu sampling. Lỗi hay gặp nhất của adapted: `huỷ/từ chối mà không gọi get_shipment (không có căn cứ)` (1).
 
## 4 · Export
| file | MB | pass^k |
|---|---|---|
| adapted (HF, trước export · cùng task) | — | 1.00 |
| n21-f16.gguf | 1198.2 | 1.00 |
| n21-Q4_K_M.gguf | 396.7 | 0.85 |
 
So với HF trước export (1.00 trên cùng task IDs): n21-f16.gguf 1.00 (+0.00), n21-Q4_K_M.gguf 0.85 (-0.15). Chat template **có** nằm trong GGUF; server chạy `--jinja` nên dùng template của file GGUF, không phải của tokenizer HF. f16 giữ nguyên điểm, còn Q4_K_M mất 0.15 pass^k (khoảng 3 trên 20 task): phần lớn có thể do lượng tử hoá 4-bit làm sai một vài tool call, một phần do sampling (temperature 0.7, k=3).
 
## 5 · Điều mình chưa chắc
- 30 task dev, k = 3, một seed train và temperature 0.7: một task đổi kết quả đã làm pass^k đổi 0.033. Chưa chạy nhiều seed nên không có khoảng tin cậy.
- Base chỉ được thử `zero` và `few` (4 ví dụ), chưa thử many-shot; một prompt viết tay tốt hơn có thể thu hẹp khoảng cách.
- Bước 3 chỉ chạy 30 task dev đầu (`--limit 30`, `--batch 4`) vì lần chạy 60 task bị hết bộ nhớ GPU và không đủ thời gian chạy lại. Bước 4 chạy lại 20 task đầu (`--limit 20`, chỉ f16 và Q4_K_M, llama-server trên GPU) vì thời gian, nên so sánh export chỉ có ý nghĩa trên 20 task đó.
- Đã thử bonus `--no-template-kwargs` nhưng phải dừng: không gửi `enable_thinking=false` thì model mở `<think>` và suy nghĩ rất dài, không chạy xong trong thời gian lab, nên không có kết quả cho phần này.
- Checker đọc state cuối của SQLite: đúng state nhưng gọi thừa tool vô hại vẫn PASS; regression chỉ đo SQL, không đo khả năng chat chung của model.
- Dữ liệu LogiX là synthetic; kết quả chưa nói gì về dữ liệu vận hành thật.
 