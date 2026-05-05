import os
import json
import pandas as pd
from src.core.extraction import get_chunks_from_corpus
from src.rag.rag_baselines import FlatRAG
from src.rag.graph_rag import GraphRAG
from src.evaluation.benchmark import run_benchmark
from src.evaluation.evaluator import evaluate_accuracy
from src.core.config import CORPUS_FILE

def main():
    # 1. Load queries from JSON
    test_queries_path = os.path.join("data", "test_queries.json")
    if not os.path.exists(test_queries_path):
        print(f"Error: {test_queries_path} not found.")
        return

    with open(test_queries_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        test_queries = data.get("queries", [])

    # 2. Initialize RAGs (No rebuilding of graph)
    print("--- Loading RAG Systems (No Re-Indexing) ---")
    chunks = get_chunks_from_corpus(CORPUS_FILE)
    flat_rag = FlatRAG(chunks)
    graph_rag = GraphRAG()
    
    # 3. Run Benchmark
    TEST_REPORT_FILE = os.path.join("data", "test_benchmark_report.csv")
    print("\n--- Step 1: Running Benchmark with Metrics ---")
    run_benchmark(flat_rag, graph_rag, test_queries)
    # The run_benchmark function saves to config.BENCHMARK_FILE, 
    # but we want to handle the specific test file here.
    from src.core.config import BENCHMARK_FILE
    df = pd.read_csv(BENCHMARK_FILE)
    
    # 4. Run Evaluation
    print("\n--- Step 2: Evaluating Accuracy with LLM Judge ---")
    evaluated_df = evaluate_accuracy(BENCHMARK_FILE)
    
    # 5. Reorder Columns for easy comparison
    # Grouping similar metrics together
    column_order = [
        'Question', 
        'Flat_RAG_Answer', 'GraphRAG_Answer',
        'Flat_RAG_Latency', 'GraphRAG_Latency',
        'Flat_RAG_Cost', 'GraphRAG_Cost',
        'flat_score', 'graph_score',
        'reasoning'
    ]
    
    # Filter only available columns to avoid errors
    final_columns = [col for col in column_order if col in evaluated_df.columns]
    final_df = evaluated_df[final_columns]
    
    # Save final formatted report
    FINAL_REPORT = os.path.join("data", "final_test_report.csv")
    final_df.to_csv(FINAL_REPORT, index=False)
    
    print(f"\nSUCCESS: Final report with reordered columns saved to: {FINAL_REPORT}")
    graph_rag.close()

if __name__ == "__main__":
    main()
