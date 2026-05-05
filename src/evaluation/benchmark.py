import time
import pandas as pd
from tqdm import tqdm
from src.core.config import BENCHMARK_FILE
from langchain_community.callbacks import get_openai_callback

def run_benchmark(flat_rag, graph_rag, questions):
    results = []
    print("Running benchmark with metrics tracking...")
    
    # Cost calculation: GPT-4o-mini prices ($0.15/1M input, $0.60/1M output)
    # We'll just track tokens for now.
    
    for q in tqdm(questions, desc="Evaluating"):
        # Flat RAG Metrics
        start_time = time.time()
        with get_openai_callback() as cb:
            flat_ans = flat_rag.query(q)
            flat_latency = time.time() - start_time
            flat_tokens = cb.total_tokens
            flat_cost = (cb.prompt_tokens * 0.00015 / 1000) + (cb.completion_tokens * 0.0006 / 1000)

        # Graph RAG Metrics
        start_time = time.time()
        with get_openai_callback() as cb:
            graph_ans = graph_rag.query(q)
            graph_latency = time.time() - start_time
            graph_tokens = cb.total_tokens
            graph_cost = (cb.prompt_tokens * 0.00015 / 1000) + (cb.completion_tokens * 0.0006 / 1000)

        results.append({
            "Question": q, 
            "Flat_RAG_Answer": flat_ans,
            "Flat_RAG_Latency": round(flat_latency, 2),
            "Flat_RAG_Cost": flat_cost,
            "GraphRAG_Answer": graph_ans,
            "GraphRAG_Latency": round(graph_latency, 2),
            "GraphRAG_Cost": graph_cost
        })
    
    df = pd.DataFrame(results)
    df.to_csv(BENCHMARK_FILE, index=False)
    print(f"Benchmark complete. Results saved to {BENCHMARK_FILE}")
    return df

