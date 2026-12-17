# pyrefly: ignore [missing-import]
import streamlit as st
import pandas as pd
from langchain_core.globals import set_llm_cache
# pyrefly: ignore [missing-import]
from langchain_community.cache import SQLiteCache

# Kích hoạt LLM Caching toàn cục để tiết kiệm API Quota (Lưu vào file SQLite)
set_llm_cache(SQLiteCache(database_path="llm_cache.db"))

# Cấu hình trang
st.set_page_config(page_title="Text2Cypher", page_icon="🕸️", layout="wide")

# CSS Tuỳ chỉnh để giao diện trông chuyên nghiệp hơn
st.markdown("""
<style>
    .main-header {
        font-size: 3rem !important;
        font-weight: 800;
        color: #1E88E5;
        margin-bottom: 0px;
        text-align: center;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #555555;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">Hệ Thống Text2Cypher</p>', unsafe_allow_html=True)


# Khởi tạo Session State cho các module để tránh tải lại
@st.cache_resource
def init_system():
    from src.core.factory import get_pipeline
    return get_pipeline()

try:
    with st.spinner("Đang khởi tạo hệ thống và nạp Model LLM..."):
        pipeline = init_system()
except Exception as e:
    st.error(f"Lỗi khởi tạo hệ thống: Vui lòng cấu hình file .env đúng. Chi tiết: {e}")
    st.stop()

# Giao diện chính chia 2 cột
col_input, col_result = st.columns([1, 1.5], gap="large")

with col_input:
    st.subheader("📝 Input")
    st.info("Hãy nhập câu hỏi bằng Tiếng Việt mô tả yêu cầu trích xuất dữ liệu.")
    
    with st.form(key="query_form"):
        question_input = st.text_area("", placeholder="Ví dụ: Thuốc metformin được chỉ định điều trị những bệnh nào?", height=150, label_visibility="collapsed")
        submit_btn = st.form_submit_button("🚀 Thực thi", type="primary", use_container_width=True)

if submit_btn:
    if not question_input.strip():
        st.warning("Vui lòng nhập câu hỏi trước khi thực thi.")
    else:
        question = question_input.strip()
        
        with col_result:
            st.subheader("⚙️ Processing")
            
            # Sử dụng st.status để làm UI process mượt mà
            with st.status("Đang phân tích câu hỏi...", expanded=True) as status:
                
                # Định nghĩa các hàm Callbacks để update Streamlit UI từ Pipeline
                def on_ner(entities):
                    st.write("**1. Trích xuất Thực thể & Quan hệ (NER)**")
                    st.json(entities.model_dump())
                    
                def on_schema(filtered_schema):
                    st.write("**2. Tối ưu hóa Database Schema (Schema Filtering)**")
                    with st.expander("👁️ Xem Schema đã được rút gọn cho LLM", expanded=False):
                        st.code(filtered_schema, language="cypher")
                        
                def on_few_shot(few_shots):
                    st.write("**3. Truy xuất Ngữ cảnh mẫu (Few-shot Retrieval)**")
                    with st.expander("👁️ Xem các ví dụ mẫu tương tự", expanded=False):
                        st.text(few_shots)
                    status.update(label="Đang sinh mã và kiểm định ontology...", state="running")
                    
                def on_generate(cypher):
                    st.write("**4. AI Sinh mã Cypher (Generation)**")
                    st.code(cypher, language="cypher")
                    st.write("**5. Kiểm định (Validation) & Tự sửa lỗi (Self-Correction)**")
                    
                def on_correcting(error_msg, attempt, max_retries):
                    st.warning(f"⚠️ Phát hiện lỗi Ontology/Syntax: `{error_msg}`. AI đang tự động sửa (Lần {attempt}/{max_retries})...")
                    
                def on_corrected(new_cypher):
                    st.code(new_cypher, language="cypher")
                    
                callbacks = {
                    "on_ner": on_ner,
                    "on_schema": on_schema,
                    "on_few_shot": on_few_shot,
                    "on_generate": on_generate,
                    "on_correcting": on_correcting,
                    "on_corrected": on_corrected
                }
                
                # Chạy Unified Pipeline
                result = pipeline.run(question, callbacks=callbacks)
                
                if result["is_valid"]:
                    st.success("✅ Cypher hoàn toàn hợp lệ!")
                else:
                    st.error("❌ Không thể sinh Cypher hợp lệ sau nhiều lần thử.")
                    
                status.update(label="Đã hoàn thành toàn bộ Pipeline phân tích!", state="complete", expanded=False)

            st.subheader("📊 Neo4j Output")
            if result["execution_success"]:
                if result["results"]:
                    st.dataframe(pd.DataFrame(result["results"]), use_container_width=True)
                else:
                    st.info("Truy vấn thành công nhưng không có dữ liệu nào khớp với kết quả.")
            else:
                if not result["is_valid"]:
                    st.error("Đã bỏ qua thực thi do Cypher không an toàn/không hợp lệ.")
                else:
                    st.error("Lỗi khi thực thi Neo4j.")
                    
            st.caption(f"⏱️ Thời gian phản hồi tổng cộng: **{result['latency']:.2f} giây**")
