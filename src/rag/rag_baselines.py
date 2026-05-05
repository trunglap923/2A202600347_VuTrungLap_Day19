from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from src.core.config import CHROMA_DIR

class FlatRAG:
    def __init__(self, chunks):
        self.embeddings = OpenAIEmbeddings()
        self.llm = ChatOpenAI(model="gpt-4o-mini")
        docs = [Document(page_content=c, metadata={"source": "wikipedia"}) for c in chunks]
        self.vectorstore = Chroma.from_documents(docs, self.embeddings, persist_directory=CHROMA_DIR)

    def query(self, question):
        retrieved_docs = self.vectorstore.similarity_search(question, k=1)
        context = "\n".join([d.page_content for d in retrieved_docs])
        prompt = f"Dựa vào ngữ cảnh sau, trả lời câu hỏi:\nContext: {context}\nQuestion: {question}"
        return self.llm.invoke(prompt).content
