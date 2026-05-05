import os
import json
from src.core.extraction import get_chunks_from_corpus, extract_triples
from src.core.graph_db import GraphManager
from src.rag.rag_baselines import FlatRAG
from src.rag.graph_rag import GraphRAG
from src.evaluation.benchmark import run_benchmark
from src.core.config import CORPUS_FILE
from tqdm import tqdm

def main():
    # Ensure data directory exists
    if not os.path.exists("data"):
        os.makedirs("data")

    # 1. Prepare data
    print("--- Step 1: Extracting Triples ---")
    TRIPLES_CACHE = os.path.join("data", "triples.json")
    
    if os.path.exists(TRIPLES_CACHE):
        print(f"Loading triples from cache: {TRIPLES_CACHE}")
        with open(TRIPLES_CACHE, "r", encoding="utf-8") as f:
            all_triples = json.load(f)
    else:
        chunks = get_chunks_from_corpus(CORPUS_FILE)
        if not chunks:
            print("No chunks found. Make sure tech_company_corpus.txt is in the data folder.")
            return
            
        all_triples = []
        for chunk in tqdm(chunks, desc="Extracting"):
            all_triples.extend(extract_triples(chunk))
        
        # Save to cache
        with open(TRIPLES_CACHE, "w", encoding="utf-8") as f:
            json.dump(all_triples, f, ensure_ascii=False, indent=2)
        print(f"Triples saved to {TRIPLES_CACHE}")
    
    # 2. Build Graph
    print("\n--- Step 2: Building Knowledge Graph ---")
    from langchain_openai import OpenAIEmbeddings
    gm = GraphManager()
    gm.clear_all()
    gm.build_from_triples(all_triples, embeddings_model=OpenAIEmbeddings())
    gm.close()
    
    # 3. Setup RAGs
    print("\n--- Step 3: Setting up RAG Systems ---")
    # Need to redefine chunks if loading from cache
    if 'chunks' not in locals():
        chunks = get_chunks_from_corpus(CORPUS_FILE)
    flat_rag = FlatRAG(chunks)
    graph_rag = GraphRAG()
    
    # 4. Run Benchmark
    print("\n--- Step 4: Running Benchmark ---")
    questions = [
        "Sam Altman là ai và ông ấy có liên quan gì đến OpenAI?",
        "Công ty nào sở hữu DeepMind và trụ sở của công ty mẹ đó ở đâu?",
        "Microsoft đã đầu tư vào công ty nào để tích hợp GPT vào Bing?",
        "Sản phẩm AI của Baidu tên là gì và công ty này ở quốc gia nào?",
        "Nvidia cung cấp phần cứng gì cho các công ty đào tạo mô hình ngôn ngữ lớn?",
        "Elon Musk đã tham gia sáng lập những thực thể AI nào trong danh sách?",
        "FPT và Nvidia có mối quan hệ hợp tác như thế nào?",
        "Mô hình ngôn ngữ Claude của Anthropic được tạo ra bởi những người từ công ty nào?",
        "Sự khác biệt về sản phẩm AI giữa Google và Microsoft là gì?",
        "Alphabet Inc là công ty mẹ của những dịch vụ phổ biến nào?",
        "Apple đã tích hợp AI vào những sản phẩm phần cứng nào của họ?",
        "Mark Zuckerberg là CEO của công ty nào và họ đang phát triển mô hình AI mã nguồn mở gì?",
        "Trụ sở chính của Samsung Electronics nằm ở đâu?",
        "Tencent và Alibaba có những sản phẩm AI đối đầu nhau như thế nào?",
        "Mối quan hệ giữa Intel và các đối thủ sản xuất chip AI khác là gì?",
        "Ai là CEO hiện tại của Google và Alphabet?",
        "Hệ sinh thái AI của Amazon có tên là gì?",
        "Sự kiện quan trọng nào dẫn đến việc Sam Altman rời khỏi và quay lại OpenAI?",
        "Các công ty công nghệ Việt Nam nào trong danh sách đang đẩy mạnh AI?",
        "GraphRAG có ưu điểm gì so với Flat RAG trong việc trả lời các câu hỏi liên kết?"
    ]
    run_benchmark(flat_rag, graph_rag, questions)
    graph_rag.close()
    
    # 5. Evaluate Accuracy
    print("\n--- Step 5: Evaluating Accuracy & Generating Report ---")
    from src.evaluation.evaluator import evaluate_accuracy
    from src.core.config import BENCHMARK_FILE
    evaluate_accuracy(BENCHMARK_FILE)
    
    print("\nAll steps completed successfully! Your full report is ready in data/")

if __name__ == "__main__":
    main()
