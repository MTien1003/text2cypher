import sys
import os

# Đảm bảo import được module từ src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.database.neo4j_manager import Neo4jManager

def seed_database():
    try:
        print("Đang kết nối tới Neo4j...")
        manager = Neo4jManager()
        
        print("Xóa dữ liệu cũ...")
        manager.execute_query("MATCH (n) DETACH DELETE n")
        
        print("Đang chèn dữ liệu mẫu (Users & Movies)...")
        query = """
        CREATE (alice:User {name: 'Alice', age: 28, country: 'VN'})
        CREATE (bob:User {name: 'Bob', age: 32, country: 'US'})
        CREATE (charlie:User {name: 'Charlie', age: 25, country: 'VN'})
        
        CREATE (matrix:Movie {title: 'The Matrix', released: 1999})
        CREATE (inception:Movie {title: 'Inception', released: 2010})
        
        CREATE (alice)-[:KNOWS]->(bob)
        CREATE (alice)-[:KNOWS]->(charlie)
        
        CREATE (alice)-[:LIKES {rating: 5}]->(matrix)
        CREATE (bob)-[:LIKES {rating: 4}]->(matrix)
        CREATE (charlie)-[:LIKES {rating: 5}]->(inception)
        """
        manager.execute_query(query)
        
        print("Khởi tạo dữ liệu thành công!")
        
        # Refresh lại schema
        manager.graph.refresh_schema()
        print("\nSchema hiện tại:")
        print(manager.get_schema())
        
    except Exception as e:
        print(f"\n[LỖI] Không thể khởi tạo dữ liệu: {e}")
        print("Vui lòng kiểm tra lại thông tin kết nối trong file .env và đảm bảo Neo4j Desktop đang chạy.")

if __name__ == "__main__":
    seed_database()
