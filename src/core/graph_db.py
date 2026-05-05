from neo4j import GraphDatabase
from src.core.config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
from tqdm import tqdm

class GraphManager:
    def __init__(self):
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    def close(self):
        self.driver.close()

    def clear_all(self):
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")

    def build_from_triples(self, triples, embeddings_model=None):
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
            for triple in tqdm(triples, desc="Building Graph with Embeddings"):
                subj = triple.get('subject')
                pred = triple.get('predicate', 'RELATED_TO').replace(' ', '_').replace('-', '_').upper()
                obj = triple.get('object')
                
                if subj and obj:
                    # Create nodes and relationships
                    session.run("MERGE (s:Entity {name: $subj})", subj=subj)
                    session.run("MERGE (o:Entity {name: $obj})", obj=obj)
                    session.run(f"MATCH (s:Entity {{name: $subj}}), (o:Entity {{name: $obj}}) MERGE (s)-[:{pred}]->(o)", subj=subj, obj=obj)
                    
                    # Add embeddings if model provided
                    if embeddings_model:
                        s_emb = embeddings_model.embed_query(subj)
                        o_emb = embeddings_model.embed_query(obj)
                        session.run("MATCH (e:Entity {name: $name}) SET e.embedding = $emb", name=subj, emb=s_emb)
                        session.run("MATCH (e:Entity {name: $name}) SET e.embedding = $emb", name=obj, emb=o_emb)

    def get_3hop_context(self, entities):
        context_parts = []
        with self.driver.session() as session:
            for entity in entities:
                # 3-hop query
                query = """
                MATCH (e:Entity {name: $name})-[r1]-(n1)-[r2]-(n2)-[r3]-(n3) 
                RETURN e.name as e, type(r1) as r1, n1.name as n1, type(r2) as r2, n2.name as n2, type(r3) as r3, n3.name as n3
                LIMIT 20
                """
                results = session.run(query, name=entity)
                for record in results:
                    context_parts.append(f"{record['e']} {record['r1']} {record['n1']} -> {record['n1']} {record['r2']} {record['n2']} -> {record['n2']} {record['r3']} {record['n3']}")
                
                # Also get 1-hop and 2-hop for robustness
                query_low = "MATCH (e:Entity {name: $name})-[r1]-(n1)-[r2]-(n2) RETURN e.name as e, type(r1) as r1, n1.name as n1, type(r2) as r2, n2.name as n2 LIMIT 15"
                results_low = session.run(query_low, name=entity)
                for record in results_low:
                    context_parts.append(f"{record['e']} {record['r1']} {record['n1']} and {record['n1']} {record['r2']} {record['n2']}")
        return "\n".join(list(set(context_parts)))

