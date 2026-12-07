# Mask audit · A-0002 · decision 3/4

Người dùng: Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
"customer_id": "C-002", "origin_hub": "CT1", "dest_city": "Cần Thơ", "status": "in_transit", "cold_chain": 0, "weight_kg": 1800, "promised_date": "2027-03-13", "vehicle_id": "XL-90"}
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>


```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | False |
| Prompt lúc inference là prefix của text training | True |
| Số token supervised theo mode | {'decision': 37, 'all-assistant': 106, 'everything': 1194} |
| Render cả trajectory: số lượt có prefix đúng | 1/4 |

## Nhận xét của bạn

Phần mang loss chỉ là quyết định cuối của dòng: một `<tool_call>…</tool_call>` kèm `<|im_end|>`, 37 trên 1194 token. System prompt, schema 6 tool, lời người dùng, các lượt assistant trước và mọi `<tool_response>` đều nằm trong phần xám. Tool result không được tính loss vì đó là dữ liệu thế giới trả về; nếu train lên nó, model sẽ học tự viết observation và bịa kết quả tool thay vì gọi tool rồi chờ. Nếu dùng mode `everything`, loss rơi vào 1194 token, phần lớn là prompt và schema lặp lại ở mọi dòng, nên tín hiệu của quyết định bị loãng và model học thuộc cả lời người dùng lẫn tool result. `<|im_end|>` phải được tính loss để model biết dừng sau khi gọi tool, và prompt inference phải là prefix của text train để model học đúng phần nó sẽ sinh sau generation prompt.
