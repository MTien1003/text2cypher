from typing import List, Dict, Optional
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from src.core.config import settings
from src.core.logger import get_logger

logger = get_logger(__name__)

class FewShotRetriever:
    """
    Tìm kiếm các ví dụ mẫu (Few-Shot) phù hợp từ Dataset bằng Vector DB (FAISS).
    """
    
    def __init__(self, examples: Optional[List[Dict[str, str]]] = None) -> None:
        """
        Khởi tạo VectorStore với các ví dụ.
        
        Args:
            examples (Optional[List[Dict[str, str]]]): Danh sách dict chứa câu hỏi và cypher mẫu.
        """
        try:
            import os
            import hashlib
            from pathlib import Path
            
            self.embeddings = GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-2", 
                google_api_key=settings.GOOGLE_API_KEY
            )
            self.vectorstore = None
            if examples and len(examples) > 0:
                index_dir = Path("vector_index")
                hash_file = index_dir / "hash.txt"
                
                # Tính mã băm (hash) để phát hiện sự thay đổi dữ liệu
                examples_str = str(examples).encode('utf-8')
                current_hash = hashlib.md5(examples_str).hexdigest()
                
                # Kiểm tra nếu index đã tồn tại và dữ liệu không thay đổi
                if index_dir.exists() and hash_file.exists():
                    with open(hash_file, "r") as f:
                        saved_hash = f.read().strip()
                    if saved_hash == current_hash:
                        logger.info("Đang tải FAISS Index từ ổ cứng (Tiết kiệm API & Thời gian)...")
                        self.vectorstore = FAISS.load_local(str(index_dir), self.embeddings, allow_dangerous_deserialization=True)
                        logger.info("Tải FAISS Index thành công.")
                        return
                        
                logger.info("Dữ liệu thay đổi hoặc chưa có Index, đang tiến hành nhúng (Embedding) mới...")
                docs = [
                    Document(page_content=ex["question"], metadata={"cypher": ex["cypher"]})
                    for ex in examples
                ]
                
                # Nạp từng doc để tránh lỗi Rate Limit của API
                self.vectorstore = FAISS.from_documents([docs[0]], self.embeddings)
                for doc in docs[1:]:
                    self.vectorstore.add_documents([doc])
                    
                # Tạo thư mục và lưu xuống ổ cứng
                index_dir.mkdir(parents=True, exist_ok=True)
                self.vectorstore.save_local(str(index_dir))
                with open(hash_file, "w") as f:
                    f.write(current_hash)
                    
                logger.info(f"Đã lưu FAISS Index mới xuống ổ cứng với {len(examples)} ví dụ.")
            else:
                logger.info("Khởi tạo FewShotRetriever mà không có dữ liệu mẫu.")
        except Exception as e:
            logger.warning(f"Không thể khởi tạo VectorStore (có thể do lỗi API/Quota): {e}")
            self.vectorstore = None
            
    def get_similar_examples(self, question: str, k: int = 3) -> str:
        """
        Tìm các ví dụ tương tự từ cơ sở dữ liệu vector.
        
        Args:
            question (str): Câu hỏi của người dùng.
            k (int): Số lượng ví dụ cần lấy.
            
        Returns:
            str: Chuỗi ví dụ đã format để truyền vào Prompt, hoặc thông báo nếu không có.
        """
        if not self.vectorstore:
            return "Không có ví dụ mẫu nào."
            
        try:
            """
            FAISS sẽ:
                - Embedding câu hỏi.
                - So sánh với các vector đã lưu.
                - Chọn k ví dụ gần nhất.
            """
            docs = self.vectorstore.similarity_search(question, k=k)
            if not docs:
                return "Không tìm thấy ví dụ mẫu phù hợp."
                
            examples_str = ""
            for i, doc in enumerate(docs):
                examples_str += f"Ví dụ {i+1}:\nCâu hỏi: {doc.page_content}\nCypher: {doc.metadata['cypher']}\n\n"
            
            logger.debug(f"Đã tìm thấy {len(docs)} ví dụ mẫu cho câu hỏi.")
            return examples_str
        except Exception as e:
            logger.error(f"Lỗi khi tìm kiếm ví dụ mẫu: {e}")
            return "Không thể tìm kiếm ví dụ mẫu do lỗi."
