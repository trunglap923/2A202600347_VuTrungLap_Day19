import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

CORPUS_FILE = os.path.join("data", "tech_company_corpus.txt")
BENCHMARK_FILE = os.path.join("data", "benchmark_report.csv")
CHROMA_DIR = os.path.join("data", "chroma_db")
