# pyrefly: ignore [missing-import]
import streamlit as st
import pandas as pd
import json
from pathlib import Path
# pyrefly: ignore [missing-import]
import plotly.express as px

st.set_page_config(page_title="Evaluation", page_icon="📈", layout="wide")

st.markdown("""
<style>
    .main-header {
        font-size: 3rem !important;
        font-weight: 700;
        color: #1E88E5;
        margin-bottom: 0px;
        text-align: center;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 1px 1px 5px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">Đánh giá Mô hình</p>', unsafe_allow_html=True)
st.divider()

log_dir = Path("logs")
if not log_dir.exists():
    st.warning("Chưa có dữ liệu log. Hãy chạy Pipeline Evaluation trước.")
else:
    log_files = list(log_dir.glob("*.jsonl"))
    if not log_files:
        st.info("Không tìm thấy file JSONL nào trong thư mục logs.")
    else:
        # Sắp xếp file theo thời gian mới nhất
        log_files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
        
        col_select, col_empty = st.columns([1, 2])
        with col_select:
            selected_file = st.selectbox("📂 Chọn phiên đánh giá (File Log):", [f.name for f in log_files])
        
        if selected_file:
            file_path = log_dir / selected_file
            data = []
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))
                        
            if data:
                df = pd.DataFrame(data)
                
                st.subheader("1. Chỉ số Tổng quan (Key Performance Indicators)")
                col1, col2, col3, col4 = st.columns(4)
                
                total_queries = len(df)
                validity_rate = df["is_valid"].mean() * 100 if "is_valid" in df.columns else 0
                exec_acc = df["execution_success"].mean() * 100 if "execution_success" in df.columns else 0
                # Chỉ tính trên các bản ghi có ground truth (có cột precision/recall/f1)
                precision = df["precision"].mean() * 100 if "precision" in df.columns else 0
                recall = df["recall"].mean() * 100 if "recall" in df.columns else 0
                f1 = df["f1"].mean() * 100 if "f1" in df.columns else 0
                avg_latency = df["latency"].mean() if "latency" in df.columns else 0
                
                col1, col2, col3, col4, col5, col6 = st.columns(6)
                
                col1.metric("Tổng số truy vấn (Queries)", total_queries)
                col2.metric("Tỷ lệ hợp lệ (Ontology)", f"{validity_rate:.1f}%")
                col3.metric("Tỷ lệ thực thi (Exec Acc)", f"{exec_acc:.1f}%")
                col4.metric("Precision", f"{precision:.1f}%")
                col5.metric("Recall", f"{recall:.1f}%")
                col6.metric("F1-score", f"{f1:.1f}%")
                
                st.divider()
                
                col_chart, col_time = st.columns([2, 1])
                
                with col_chart:
                    st.subheader("2. Biểu đồ Phân tích Chất lượng")
                    
                    # Vẽ biểu đồ bằng Plotly
                    metrics_data = {
                        "Chỉ số Metric": ["Ontology", "Execution", "Precision", "Recall", "F1-score"],
                        "Tỷ lệ thành công (%)": [validity_rate, exec_acc, precision, recall, f1]
                    }
                    df_metrics = pd.DataFrame(metrics_data)
                    
                    fig = px.bar(
                        df_metrics, 
                        x="Chỉ số Metric", 
                        y="Tỷ lệ thành công (%)", 
                        color="Chỉ số Metric", 
                        text_auto='.1f',
                        color_discrete_sequence=['#4CAF50', '#2196F3', '#FF9800', '#9C27B0', '#E91E63']
                    )
                    fig.update_layout(
                        showlegend=False, 
                        yaxis_range=[0, 105],
                        margin=dict(l=20, r=20, t=30, b=20)
                    )
                    fig.update_traces(textfont_size=14, textangle=0, textposition="outside", cliponaxis=False)
                    st.plotly_chart(fig, use_container_width=True)
                    
                with col_time:
                    st.subheader("3. Hiệu năng & Độ trễ")
                    st.metric("Độ trễ trung bình", f"{avg_latency:.2f} giây/câu")
                    
                    if "retries" in df.columns:
                        avg_retry = df["retries"].mean()
                        st.metric("Số lần Tự sửa lỗi trung bình", f"{avg_retry:.1f} lần/câu")
                    
                        
                st.divider()
                st.subheader("4. Trích xuất Dữ liệu Log (Logs Detail)")
                
                # Tùy chọn hiển thị dạng Dataframe cấu trúc đẹp
                display_cols = ["question", "generated_cypher", "is_valid", "execution_success", "precision", "recall", "f1", "num_pred_rows", "num_true_rows", "latency", "retries"]
                available_cols = [c for c in display_cols if c in df.columns]
                st.dataframe(df[available_cols], use_container_width=True)
                
                st.download_button(
                    label="⬇️ Tải xuống bản ghi cấu trúc CSV",
                    data=df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
                    file_name=f"{selected_file.split('.')[0]}_detailed_report.csv",
                    mime="text/csv",
                )
