# Day27 — Human-in-the-Loop Churn Risk Agent

A LangGraph workflow that evaluates a customer's churn risk, proposes an
action, and routes it either to auto-execution or to a human reviewer
(Streamlit) based on confidence scoring and hard policy rules. Every
decision — by the agent and by the human — is written to an audit trail.

```
Customer Data
      |
      v
Agent Reasoning (evaluate_customer)
      | proposed_action, confidence_score, reasoning
      v
Confidence Routing + Hard Rules (route_action, conditional edge)
      |
      +-----------------------------+
      |                             |
      | Rule 2: Auto-Execute        | Rule 1: Policy Override (proposed_action
      | (confidence >= 0.85)        | is high-risk, e.g. increase_credit_limit)
      |                             | Rule 3: Escalate/Suggest
      v                             | (confidence < 0.85, even if low-risk)
execute_low_risk_action             v
      |                       Interrupt Graph (interrupt_before)
      |                             |
      |                             v
      |                       Streamlit Review
      |                        /      |      \
      |                   Approve   Reject    Edit
      |                       |        |        |
      |                       +--------+--------+
      |                                |
      |                                v
      |                          Resume Graph
      |                                |
      +----------------->     execute_high_risk_action
                                       |
                                       v
                                  Audit Log
```

## Project structure

```
app.py             Streamlit UI: submit customer data, run the graph,
                    Approve/Reject/Edit panel, audit trail viewer.
graph.py            GraphState, agent reasoning node (evaluate_customer),
                    routing (route_action + decide_route), execute nodes,
                    graph compilation (MemorySaver +
                    interrupt_before=["execute_high_risk_action"]).
models.py           Pydantic AuditEntry + audit_log.json read/write helpers,
                    shared action lists and policy constants.
audit_log.json      Audit trail (grows as the app runs).
requirements.txt
```

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 1. Cài dependency

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

`requirements.txt` chỉ gồm 4 thư viện: `langgraph`, `langchain`, `streamlit`,
`pydantic`. Dự án **không gọi bất kỳ LLM API nào** — `evaluate_customer`
(agent reasoning) là một hàm rule-based mô phỏng output của một LLM, nên
không cần API key nào để chạy.

## 2. Cách chạy LangGraph workflow (không qua UI)

`graph.py` export sẵn 2 thứ để chạy/inspect workflow trực tiếp bằng Python,
không cần Streamlit — hữu ích khi debug hoặc viết test:

```python
from graph import graph  # compiled StateGraph, checkpointer = MemorySaver()

config = {"configurable": {"thread_id": "CUST-1001"}}

# 1) Chạy tới khi auto-execute xong, hoặc dừng lại chờ human review
graph.invoke(
    {
        "customer_id": "CUST-1001",
        "customer_data": {
            "toi": 900.0, "tenure_months": 2, "monthly_transactions": 1,
            "complaints_90d": 4, "days_since_last_login": 60,
            "competitor_offer_contact": True, "payment_failed_recently": True,
        },
    },
    config=config,
)

# 2) Xem trạng thái hiện tại - snapshot.next rỗng nghĩa là đã chạy xong,
#    không rỗng (vd. ('execute_high_risk_action',)) nghĩa là đang pause chờ người
snapshot = graph.get_state(config)
print(snapshot.values["proposed_action"], snapshot.values["confidence_score"])
print(snapshot.next)

# 3) Nếu đang pause: ghi quyết định của người, rồi resume
graph.update_state(config, {"human_decision": {"decision": "approve", "reviewer_id": "operator_01"}})
graph.invoke(None, config=config)
```

## 3. Cách chạy Streamlit UI

```bash
streamlit run app.py
```

Mở trình duyệt tại URL Streamlit in ra (mặc định `http://localhost:8501`).
Điền dữ liệu khách hàng ở form "1. Customer data" và bấm **Run agent
evaluation**.

## 4. Confidence threshold đang dùng

`CONFIDENCE_THRESHOLD = 0.85` (định nghĩa tại [models.py](models.py)).

- `confidence_score >= 0.85` **và** action không thuộc hard-rule high-risk
  list → auto-execute (`execute_low_risk_action`).
- `confidence_score < 0.85` → luôn escalate cho người, **kể cả khi action
  bản thân nó là low-risk** (Rule 3 - Escalate/Suggest).

## 5. Hard policy rule

`HIGH_RISK_ACTIONS = {"increase_credit_limit"}` (định nghĩa tại
[models.py](models.py)). Action nào nằm trong tập này **luôn luôn** bị route
sang human review, bất kể `confidence_score` cao đến đâu (kể cả `0.99`) —
xem `decide_route()` trong [graph.py](graph.py). Rule này được kiểm tra
**trước tiên**, trước cả confidence threshold, nên confidence không bao giờ
bypass được nó.

## 6. Approve, Reject, Edit hoạt động thế nào

Khi graph pause (`interrupt_before=["execute_high_risk_action"]`), Streamlit
hiện một **Action Card** (Customer ID, TOI, churn probability, confidence,
proposed action, reasoning) cùng 3 nút:

| Nút | Hành vi |
|---|---|
| **✅ Approve** | Thực thi đúng `proposed_action` của agent. |
| **❌ Reject** | Không thực thi gì cả (`final_action = "no_action"`). |
| **✏️ Edit** | Chọn action khác từ dropdown, thực thi action đã chỉnh sửa thay vì đề xuất ban đầu. |

Bấm bất kỳ nút nào sẽ:

1. `graph.update_state(config, {"human_decision": {...}})` — ghi quyết định
   (`decision`, `reviewer_id`, `edited_action` nếu có) vào checkpoint.
2. `graph.invoke(None, config=config)` — resume graph; `execute_high_risk_action`
   đọc `human_decision` để quyết định thực thi hay abort.
3. `st.rerun()` — Streamlit vẽ lại trang với kết quả cuối cùng.

## 7. Audit log lưu ở đâu

`audit_log.json` ở thư mục gốc dự án (đường dẫn tuyệt đối được resolve qua
`AUDIT_LOG_PATH` trong [models.py](models.py), luôn cùng thư mục với
`models.py` bất kể chạy từ đâu). Là một mảng JSON các `AuditEntry`
([models.py](models.py)); mỗi lần có quyết định (agent tự auto-approve, hoặc
người Approve/Reject/Edit) sẽ **append** một entry mới — không ghi đè lịch
sử cũ (`append_audit_entry` luôn đọc hết file, thêm entry, rồi ghi lại toàn
bộ danh sách). Mỗi entry gồm: `timestamp`, `agent_id`, `customer_id`,
`action`, `proposed_action`, `confidence`, `reasoning`, `route`,
`reviewer_id`, `decision`.

## 8. Bảo mật / secrets

Repo này **không chứa và không cần** bất kỳ API key, access token,
password, private key, hay file `.env` chứa credential thật nào — vì không
có tích hợp LLM/API bên ngoài nào (`evaluate_customer` là rule-based mock).
`.gitignore` đã loại trừ sẵn `.env`, `.env.*`, `*.pem`, `*.key` phòng trường
hợp sau này có ai thay `evaluate_customer` bằng một LLM call thật (ví dụ qua
`langchain`) và cần thêm key — key đó phải nằm trong biến môi trường /
`.env` cục bộ (không commit), không bao giờ hard-code trong `graph.py`.

## Design notes

- `evaluate_customer` là một hàm rule-based mô phỏng output của một LLM
  call — trả về đúng shape (`proposed_action` / `confidence_score` /
  `reasoning`) mà một agent reasoning step thật sẽ trả về, không cần API
  key. Cắm một LLM call thật (qua `langchain`) chỉ cần sửa node này.
- `route_action` là conditional edge nối thẳng từ `evaluate_customer` - đọc
  `proposed_action`/`confidence_score` từ state và áp 3 rule routing qua
  `decide_route`, một hàm thuần dùng chung với các execute node (nên lý do
  đằng sau mỗi route là single source of truth, không lặp logic).
- State được checkpoint theo `thread_id` qua `MemorySaver()`, nên mỗi lần
  submit khách hàng là một graph run độc lập, có thể resume - đây là cái
  cho phép mô hình rerun-toàn-bộ-script của Streamlit tạm dừng một run, chờ
  người, rồi resume lại sau.
