import os
import pandas as pd
from openai import OpenAI
from src.core.config import OPENAI_API_KEY, BENCHMARK_FILE
import json
from tqdm import tqdm

client = OpenAI(api_key=OPENAI_API_KEY)

def evaluate_accuracy(csv_path):
    df = pd.read_csv(csv_path)
    scores = []
    
    print("Evaluating Accuracy using LLM Judge...")
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Scoring"):
        question = row['Question']
        flat_ans = row['Flat_RAG_Answer']
        graph_ans = row['GraphRAG_Answer']
        
        prompt = f"""
        Bạn là một chuyên gia đánh giá hệ thống AI. Hãy so sánh hai câu trả lời sau cho cùng một câu hỏi và chấm điểm độ chính xác/đầy đủ.
        
        Câu hỏi: {question}
        
        Câu trả lời 1 (Flat RAG): {flat_ans}
        
        Câu trả lời 2 (Graph RAG): {graph_ans}
        
        Hãy chấm điểm từ 0 đến 10 cho mỗi câu trả lời (10 là hoàn hảo).
        Trả về kết quả dưới dạng JSON: {{"flat_score": ..., "graph_score": ..., "reasoning": "..."}}
        """
        
        try:
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                response_format={ "type": "json_object" }
            )
            eval_res = json.loads(response.choices[0].message.content)
            scores.append(eval_res)
        except Exception as e:
            print(f"Error evaluating: {e}")
            scores.append({"flat_score": 0, "graph_score": 0, "reasoning": "Error"})
            
    eval_df = pd.DataFrame(scores)
    final_df = pd.concat([df, eval_df], axis=1)
    
    report_path = csv_path.replace(".csv", "_evaluated.csv")
    final_df.to_csv(report_path, index=False)
    
    # Generate Markdown Report
    md_path = os.path.join("data", "benchmark_final_report.md")
    avg_flat = final_df['flat_score'].mean()
    avg_graph = final_df['graph_score'].mean()
    improvement = avg_graph - avg_flat
    
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# BÁO CÁO ĐÁNH GIÁ CHI TIẾT GRAPHRAG VS FLAT RAG\n\n")
        f.write("## 1. Tóm tắt hiệu năng & Chi phí\n")
        f.write(f"- **Điểm trung bình:** Flat RAG: {avg_flat:.2f}/10 | GraphRAG: {avg_graph:.2f}/10\n")
        f.write(f"- **Độ cải thiện Accuracy:** {improvement:+.2f} điểm\n")
        f.write(f"- **Thời gian phản hồi TB (Latency):** Flat: {final_df['Flat_RAG_Latency'].mean():.2f}s | Graph: {final_df['GraphRAG_Latency'].mean():.2f}s\n")
        f.write(f"- **Chi phí TB (Cost):** Flat: ${final_df['Flat_RAG_Cost'].mean():.6f} | Graph: ${final_df['GraphRAG_Cost'].mean():.6f}\n\n")
        
        f.write("## 2. Bảng so sánh chi tiết\n\n")
        f.write("| Câu hỏi | Điểm (F/G) | Latency (F/G) | Cost (F/G) | Nhận xét của LLM Judge |\n")
        f.write("| :--- | :---: | :---: | :---: | :--- |\n")
        for _, row in final_df.iterrows():
            q = row['Question'].replace("\n", " ")
            reason = row['reasoning'].replace("\n", " ")
            f_score = row['flat_score']
            g_score = row['graph_score']
            f_lat = row['Flat_RAG_Latency']
            g_lat = row['GraphRAG_Latency']
            f_cost = f"${row['Flat_RAG_Cost']:.5f}"
            g_cost = f"${row['GraphRAG_Cost']:.5f}"
            
            f.write(f"| {q} | **{f_score}/{g_score}** | {f_lat}s/{g_lat}s | {f_cost}/{g_cost} | {reason} |\n")

            
    print(f"\n--- EVALUATION SUMMARY ---")
    print(f"Average Flat RAG Score: {avg_flat}/10")
    print(f"Average Graph RAG Score: {avg_graph}/10")
    print(f"Accuracy Improvement: {round(improvement, 2)} points")
    print(f"Markdown report saved to: {md_path}")
    
    return final_df


if __name__ == "__main__":
    evaluate_accuracy(BENCHMARK_FILE)
