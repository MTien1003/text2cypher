# Luồng Hoạt Động — Text2Cypher Pipeline

## Tổng quan

```mermaid
flowchart TD
    A["👤 Người dùng nhập câu hỏi\n(app.py — Streamlit UI)"]
    B["⚙️ init_system()\n@st.cache_resource\ngọi get_pipeline()"]
    C["🏭 factory.py — get_pipeline()\nKhởi tạo toàn bộ components\nvà trả về AgenticPipeline"]
    D["🚀 pipeline.run(question, callbacks)"]
    E["1️⃣ NERExtractor.extract()\nsrc/retrieval/ner.py"]
    F["2️⃣ Neo4jManager.get_schema()\n+ SchemaFilter.filter()\nsrc/retrieval/schema_filter.py"]
    G["3️⃣ FewShotRetriever.get_similar_examples()\nsrc/retrieval/few_shot.py"]
    H["4️⃣ CypherGenerator.generate()\nsrc/generator/cypher_generator.py"]
    I{"5️⃣ CypherValidator.validate()\nsrc/validation/validator.py\nCypher hợp lệ?"}
    J["🔄 SelfCorrector.correct()\nsrc/validation/self_correction.py\n(tối đa 3 lần thử)"]
    K["6️⃣ Neo4jManager.execute_query()\nThực thi truy vấn lên Neo4j"]
    L["7️⃣ PipelineLogger.log()\nsrc/evaluation/logger.py\nLưu log .jsonl"]
    M["📊 Hiển thị kết quả\n(Streamlit UI — app.py)"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I -- "❌ Không hợp lệ\n(còn lượt thử)" --> J
    J --> I
    I -- "✅ Hợp lệ" --> K
    K --> L
    L --> M
```

---

## Chi tiết từng bước

### Bước 0 — Khởi động hệ thống (chỉ chạy 1 lần)

```
app.py  →  init_system()  →  factory.get_pipeline()
```

Khi Streamlit khởi động, hàm `init_system()` (được đánh dấu `@st.cache_resource`) gọi `get_pipeline()` từ `src/core/factory.py`.

`get_pipeline()` khởi tạo **một lần duy nhất** và cache lại toàn bộ:

| Component | Class | File |
|---|---|---|
| LLM | `ChatGoogleGenerativeAI` (gemini-2.5-flash-lite) | `factory.py` |
| Kết nối DB | `Neo4jManager` | `src/database/neo4j_manager.py` |
| Sinh Cypher | `CypherGenerator` | `src/generator/cypher_generator.py` |
| Trích xuất thực thể | `NERExtractor` | `src/retrieval/ner.py` |
| Lọc schema | `SchemaFilter` | `src/retrieval/schema_filter.py` |
| Tìm ví dụ mẫu | `FewShotRetriever` (FAISS) | `src/retrieval/few_shot.py` |
| Kiểm định | `CypherValidator` | `src/validation/validator.py` |
| Tự sửa lỗi | `SelfCorrector` | `src/validation/self_correction.py` |
| Ghi log | `PipelineLogger` | `src/evaluation/logger.py` |

---

### Bước 1 — Nhận câu hỏi từ người dùng

> **File:** `app.py`

Người dùng nhập câu hỏi vào `st.text_area` và nhấn nút **Thực thi**.

```python
result = pipeline.run(question, callbacks=callbacks)
```

Câu hỏi được truyền vào `AgenticPipeline.run()` cùng với các `callbacks` để cập nhật UI theo thời gian thực.

---

### Bước 2 — Trích xuất thực thể & quan hệ (NER)

> **File:** `src/retrieval/ner.py`

```
"Ai thích phim The Matrix?"
        ↓
NERExtractor.extract(question)
        ↓
Entities(nodes=["The Matrix"], relationships=["LIKES"])
```

- Gọi LLM với `with_structured_output(Entities)` để ép output thành JSON có cấu trúc.
- Tự động retry tối đa 3 lần nếu gặp lỗi quota 429.
- Nếu lỗi không thể phục hồi → fallback về `Entities(nodes=[], relationships=[])`.

---

### Bước 3 — Lọc Schema (Schema Filtering)

> **File:** `src/retrieval/schema_filter.py`

```
Schema đầy đủ (rất dài) + entities + câu hỏi
        ↓
SchemaFilter.filter()  →  LLM
        ↓
Schema rút gọn (chỉ chứa phần liên quan)
```

- Mục đích: giảm kích thước prompt, tiết kiệm token và tăng chính xác.
- Nếu lỗi → fallback về schema gốc.

---

### Bước 4 — Tìm ví dụ tương tự (Few-Shot Retrieval)

> **File:** `src/retrieval/few_shot.py`

```
Câu hỏi → FAISS Vector Search
        ↓
Top-3 ví dụ (câu hỏi + Cypher mẫu) gần nhất về ngữ nghĩa
```

- Sử dụng **Google Generative AI Embeddings** để nhúng câu hỏi.
- Index FAISS được cache lên ổ cứng (`vector_index/`) dựa trên hash dữ liệu để tránh gọi API lại.

---

### Bước 5 — Sinh mã Cypher (Generation)

> **File:** `src/generator/cypher_generator.py`

```
Schema rút gọn + 3 ví dụ mẫu + câu hỏi
        ↓  (Prompt → LLM)
CypherGenerator.generate()
        ↓
MATCH (u:User)-[:LIKES]->(m:Movie {title: 'The Matrix'}) RETURN u
```

- Sử dụng `ChatPromptTemplate` với system prompt chuyên gia Neo4j.
- Dùng Regex để loại bỏ markdown code block nếu LLM trả về.
- Retry tối đa 3 lần nếu rate limit 429.

---

### Bước 6 — Kiểm định & Tự sửa lỗi (Validation & Self-Correction)

> **Files:** `src/validation/validator.py`, `src/validation/self_correction.py`

```
Cypher sinh ra
    ↓
CypherValidator.validate()  →  EXPLAIN <cypher> (Neo4j)
    ↓
✅ Hợp lệ → tiếp tục
❌ Lỗi    → SelfCorrector.correct()  →  LLM sửa  →  validate lại
            (lặp tối đa 3 lần)
```

- `EXPLAIN` kiểm tra cú pháp và ontology mà **không thực thi** dữ liệu.
- Bảo mật: từ chối `DELETE`, `DROP`, `MERGE`, `SET`, `CREATE` để chống Cypher Injection.

---

### Bước 7 — Thực thi trên Neo4j

> **File:** `src/database/neo4j_manager.py`

```
final_cypher (đã hợp lệ)
        ↓
Neo4jManager.execute_query()
        ↓
[{"u": {"name": "Alice"}}, {"u": {"name": "Bob"}}]
```

Chỉ thực thi nếu `is_valid = True`.

---

### Bước 8 — Ghi Log & Hiển thị kết quả

- **`PipelineLogger.log()`** → ghi file `.jsonl` vào thư mục `logs/`
- **`app.py`** → hiển thị `st.dataframe(results)` lên giao diện

Log bao gồm: câu hỏi, cypher sinh ra, is_valid, execution_success, latency, số lần retry...
Dashboard (`pages/1_dashboard.py`) đọc các file log này để vẽ biểu đồ đánh giá.

---

## Sơ đồ các luồng dữ liệu chi tiết

```mermaid
flowchart LR
    subgraph Input
        Q["❓ question (str)"]
    end

    subgraph RAG_Pipeline["AgenticPipeline.run()"]
        direction TB
        NER["NERExtractor\n→ Entities"]
        SF["SchemaFilter\n→ schema_str"]
        FS["FewShotRetriever\n→ examples_str"]
        GEN["CypherGenerator\n→ cypher_str"]
        VAL["CypherValidator\n→ is_valid, error"]
        COR["SelfCorrector\n→ fixed_cypher"]
        EXE["Neo4jManager\n→ results"]
    end

    subgraph Output
        RES["📋 Dict kết quả\n{cypher, results,\nis_valid, latency...}"]
    end

    subgraph Storage
        NEO["🗄️ Neo4j Database"]
        LOG["📁 logs/*.jsonl"]
        VEC["📁 vector_index/\n(FAISS cache)"]
    end

    Q --> NER
    Q --> SF
    Q --> FS
    NER --> SF
    SF --> GEN
    FS --> GEN
    Q --> GEN
    GEN --> VAL
    VAL -- "invalid" --> COR
    COR --> VAL
    VAL -- "valid" --> EXE
    EXE --> RES
    EXE <--> NEO
    VAL <--> NEO
    RES --> LOG
    FS <--> VEC
```
