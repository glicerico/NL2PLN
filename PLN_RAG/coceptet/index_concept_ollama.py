import re
import uuid
import os
import requests
import json
from typing import List, Dict, Any

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from tqdm import tqdm

QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "nl2pln_examples"

OLLAMA_API_URL = "http://localhost:11434/api/embeddings"
OLLAMA_MODEL = "nomic-embed-text"
VECTOR_SIZE = 768

INPUT_FILE = "conceptnet_pln_light.metta"
BATCH_SIZE = 100 

def get_ollama_embedding(text: str) -> List[float]:
    try:
        payload = {"model": OLLAMA_MODEL, "prompt": text}
        response = requests.post(OLLAMA_API_URL, json=payload)
        response.raise_for_status()
        return response.json()["embedding"]
    except Exception as e:
        return []

class AtomParser:
    def __init__(self):
        # Regex to capture: (: ID (predicate subj obj) STV)
        self.triple_regex = re.compile(r'\((type|attribute|used_for|part_of)\s+([^\s\)]+)\s+([^\s\)]+)\)')

    def normalize_text(self, token: str) -> str:
        return token.replace('_', ' ')

    def parse_line(self, line: str) -> List[Dict[str, Any]]:
        results = []
        line = line.strip()
        if not line.startswith("(:"): return []

        match = self.triple_regex.search(line)
        if match:
            predicate = match.group(1)
            subj_atom = match.group(2)
            obj_atom = match.group(3)

            subj_nl = self.normalize_text(subj_atom)
            obj_nl = self.normalize_text(obj_atom)
            
            nl_trigger = ""
            
            # Generate Natural Language Sentence
            if predicate == "type":
                nl_trigger = f"{subj_nl} is a kind of {obj_nl}"
            elif predicate == "attribute":
                nl_trigger = f"The {subj_nl} is {obj_nl}"
            elif predicate == "used_for":
                nl_trigger = f"{subj_nl} is used for {obj_nl}"
            elif predicate == "part_of":
                nl_trigger = f"{subj_nl} is part of {obj_nl}"

            if nl_trigger:
                results.append({
                    "nl": nl_trigger,       
                    "pln": [line]          
                })
                
                results.append({
                    "nl": subj_nl,
                    "pln": [line]
                })

        return results

def load_data_from_file(filepath: str):
    if not os.path.exists(filepath):
        print(f"Error: {filepath} not found.")
        return

    parser = AtomParser()
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                for item in parser.parse_line(line):
                    yield item

def main():
    print(f"Connecting to Qdrant at {QDRANT_HOST}:{QDRANT_PORT}...")
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    
    # Check Ollama
    try:
        get_ollama_embedding("test")
    except:
        print("CRITICAL: Ollama not reachable.")
        return

    print(f"Recreating collection '{COLLECTION_NAME}'...")
    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
    )

    print(f"Indexing {INPUT_FILE}...")
    points_buffer = []
    seen_triggers = set()
    total_lines = sum(1 for _ in open(INPUT_FILE, 'r', encoding='utf-8'))
    
    for item in tqdm(load_data_from_file(INPUT_FILE), total=total_lines*1.5):
        nl_text = item['nl']
        
        # Deduplication
        if nl_text in seen_triggers: continue
        seen_triggers.add(nl_text)
        
        vector = get_ollama_embedding(nl_text)
        if not vector: continue
        
        # Create Payload
        points_buffer.append(PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={
                "nl": nl_text,       
                "pln": item['pln']
            }
        ))
        
        if len(points_buffer) >= BATCH_SIZE:
            client.upsert(collection_name=COLLECTION_NAME, points=points_buffer)
            points_buffer = []

    if points_buffer:
        client.upsert(collection_name=COLLECTION_NAME, points=points_buffer)

    print(f"\nSuccess! Indexed {len(seen_triggers)} patterns.")

if __name__ == "__main__":
    main()