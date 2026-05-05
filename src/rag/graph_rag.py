from langchain_openai import ChatOpenAI
from src.core.graph_db import GraphManager

class GraphRAG:
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o-mini")
        self.gm = GraphManager()

    def query(self, question):
        # Extract entities
        extraction_prompt = f"Trích xuất các thực thể (Entity) chính từ câu hỏi sau (chỉ trả về tên thực thể, cách nhau bằng dấu phẩy): {question}"
        entities_str = self.llm.invoke(extraction_prompt).content
        entities = [e.strip() for e in entities_str.split(",")]
        
        # Get graph context
        graph_context = self.gm.get_3hop_context(entities)
        
        # Generate answer with better prompt
        prompt = f"""
        Bạn là một chuyên gia phân tích dữ liệu đồ thị. Dưới đây là các mối quan hệ được trích xuất từ Knowledge Graph:
        
        {graph_context}
        
        Dựa vào các mối quan hệ trên, hãy trả lời câu hỏi sau một cách chi tiết và chính xác. 
        Nếu thông tin từ đồ thị cho thấy các mối liên kết bắc cầu (ví dụ: A làm ở B, B bị C mua lại), hãy kết nối chúng để trả lời.
        
        Câu hỏi: {question}
        """
        return self.llm.invoke(prompt).content
    
    def close(self):
        self.gm.close()
