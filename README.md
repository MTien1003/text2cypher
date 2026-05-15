# 🕸️ Text2Cypher Agentic Pipeline

**Hệ thống AI tiên tiến chuyển đổi Ngôn ngữ tự nhiên (Tiếng Việt) thành truy vấn Đồ thị Neo4j (Cypher) với luồng đa tác tử (Multi-Agent) và tự động sửa lỗi (Self-Correction).**

---

## 🌟 Giới thiệu Dự án
Dự án **Text2Cypher** giải quyết bài toán truy xuất dữ liệu từ Cơ sở dữ liệu Đồ thị (Neo4j) bằng cách cho phép người dùng nhập các câu hỏi bằng Tiếng Việt thông thường. Thay vì chỉ sử dụng một Prompt duy nhất (Zero-shot) kém hiệu quả, hệ thống này áp dụng kiến trúc **Agentic RAG (Retrieval-Augmented Generation)** theo các tiêu chuẩn kỹ thuật phần mềm (Enterprise-grade) hiện đại nhất.

## 🏗️ Kiến trúc Hệ thống (Unified Pipeline)
Dự án được xây dựng với một Trình điều phối Trung tâm (`AgenticPipeline`) chạy qua 6 bước khép kín:
1. **NER Extraction:** Trích xuất thực thể (Node) và quan hệ (Relationship) từ câu hỏi.
2. **Schema Filtering:** Lọc và tối ưu hóa cấu trúc Database (Schema) để giảm nhiễu thông tin đưa vào LLM.
3. **Few-Shot Retrieval:** Tìm kiếm các ví dụ tương tự từ Vector Database (FAISS) làm ngữ cảnh mẫu.
4. **Cypher Generation:** Sử dụng Google Gemini 2.5 để sinh mã Cypher.
5. **Validation & Self-Correction:** Kiểm định an toàn mã Cypher (chặn các lệnh phá hoại như `DELETE`, `DROP`). Nếu phát hiện lỗi Syntax/Ontology, AI tự động phân tích mã lỗi và tiến hành sửa lại (tối đa 3 lần).
6. **Execution & Semantic Match:** Thực thi truy vấn an toàn trên Neo4j và hiển thị kết quả.

## 🚀 Công nghệ Sử dụng
- **Cốt lõi AI:** LangChain, Google Gemini API (`gemini-2.5-flash`).
- **Lưu trữ & Tối ưu:** 
  - Neo4j (Graph Database)
  - FAISS (Vector Database với cơ chế Persistence Caching)
  - SQLite (Global LLM Caching tiết kiệm API Quota).
- **Giao diện & API:** Streamlit (Frontend Interactive), FastAPI (Backend RESTful).
- **Đánh giá (Evaluation Harness):** Tính toán Exact Match, Google BLEU, Semantic Match Rate, Ontology Validity Rate với trực quan hóa bằng Plotly/Pandas.
- **Kiểm thử (Testing):** Pytest với kỹ thuật MagicMock (100% Pass 18/18 tests).

---

## 🛠️ Hướng dẫn Cài đặt & Chạy dự án

### 1. Yêu cầu hệ thống
- Python 3.10+
- Neo4j Database (Desktop hoặc AuraDB) đang chạy.

### 2. Thiết lập môi trường
Tạo môi trường ảo và cài đặt thư viện:
```bash
python -m venv venv
# Windows
.\venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Cấu hình biến môi trường (`.env`)
Tạo một file `.env` ở thư mục gốc của dự án và nhập các thông số sau:
```env
# Thông tin kết nối Neo4j
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password

# API Key của Google Gemini
GOOGLE_API_KEY=AIzaSy...
```

---

## 🖥️ Hướng dẫn Sử dụng

### 1. Chạy Giao diện Người dùng (Streamlit Web App)
Khởi chạy giao diện tương tác trực quan (Hiển thị từng bước suy luận của AI):
```bash
streamlit run app.py
```
> Truy cập tại: `http://localhost:8501`

### 2. Chạy Backend API (FastAPI)
Khởi chạy RESTful API cho ứng dụng hoặc tích hợp hệ thống khác:
```bash
uvicorn src.api.main:app --reload
```
> Swagger UI Document: `http://127.0.0.1:8000/docs`

### 3. Chạy Đánh giá Hệ thống (Benchmark / Evaluation)
Chạy tập dữ liệu kiểm thử qua Pipeline để xuất file báo cáo (JSON, CSV) và biểu đồ hiệu suất:
```bash
python scripts/run_evaluation.py
```
> Kết quả đánh giá sẽ được lưu trong thư mục `results/` và logs tại `logs/`.

### 4. Chạy Unit Tests
Kiểm tra tính toàn vẹn của mã nguồn (CI/CD Ready):
```bash
pytest tests/
```

---

## 🛡️ Điểm nhấn Kiến trúc Kỹ thuật (Technical Highlights)
- **Thiết kế Dependency Injection (DI):** Khởi tạo linh hoạt (Decoupled), dễ dàng nâng cấp hoặc thay thế model LLM (VD: Đổi sang GPT-4o) mà không cần viết lại toàn bộ mã nguồn.
- **Bảo mật Cypher Injection:** Quản lý vòng đời mã độc dựa trên Regex Filter thông minh ở tầng Validation.
- **Observer Pattern (Live UI Updates):** Cơ chế Callbacks nối trực tiếp từ tầng Logic AI ra tầng Streamlit UI giúp UI cập nhật mượt mà theo từng dòng suy luận mà không bị chặn (Blocking).
