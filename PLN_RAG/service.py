import json
import os
import uuid
import ast
import urllib.error
import urllib.request
import dspy
import asyncio
import threading
from typing import List, Set, Any
import re

from pettachainer.pettachainer import PeTTaChainer
from nl2pln import NL2PLNModule

class ProofToAnswer(dspy.Signature):
    """
    You are a helpful assistant. You are given a user's natural language question
    and a logical result/proof derived from a Probabilistic Logic Network (PLN) engine.
    Your job is to answer the user's question based strictly on the logical result. 
    If not found in the proof, you should say you don't know. Do not use any information that is not in the proof, even if it seems obvious to you. 
    The proof may contain technical PLN terms, but try to extract a simple natural language answer for the user.
    """
    question = dspy.InputField(desc="The original question asked by the user")
    logical_proof = dspy.InputField(desc="The raw result from the MeTTa/PLN engine")
    answer = dspy.OutputField(desc="A natural language answer based on the proof")


class PLNRAGService:
    def __init__(self, 
                 module_path: str, 
                 ollama_url: str = "http://localhost:11434/api/embeddings",
                 qdrant_url: str = "http://localhost:6333",
                 collection_name: str = "nl2pln_examples",
                 openai_model: str = "openai/gpt-4o-mini",
                 metta_file_path: str = "atomspace_storage.metta"):
        
        self.ollama_url = ollama_url
        self.qdrant_url = qdrant_url
        self.collection_name = collection_name
        self.metta_file_path = metta_file_path
        self._file_lock = threading.Lock()

        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is missing")
            
        self.lm = dspy.LM(openai_model, api_key=api_key, cache=False)
        dspy.configure(lm=self.lm, temperature=0.1, max_tokens=4000)
        
        self.metta_handler = PeTTaChainer()

        if os.path.exists(self.metta_file_path):
            print(f"Loading existing AtomSpace from {self.metta_file_path}...")
            with open(self.metta_file_path, "r", encoding="utf-8") as f:
                for line in f:
                    clean_line = line.strip()
                    if clean_line:
                        self.metta_handler.add_atom(clean_line)

        self.training_module = NL2PLNModule()
        print(f"Loading NL2PLN module from: {module_path}")
        self.training_module.load(module_path)
        self.nl2pln = self.training_module.nl2pln
        
        self.answer_gen = dspy.Predict(ProofToAnswer)

    # --- HTTP Helpers ---
    def _http_json(self, method: str, url: str, payload: dict | None = None) -> dict:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, method=method)
        req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise e
            print(f"HTTP Error {e.code}: {e.reason}")
            return {}

    def _ollama_embed(self, text: str) -> list[float]:
        resp = self._http_json("POST", self.ollama_url, {
            "model": "nomic-embed-text", 
            "prompt": text
        })
        return resp["embedding"]

    def _ensure_collection(self, vector_size: int) -> None:
        try:
            self._http_json("GET", f"{self.qdrant_url}/collections/{self.collection_name}")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                print(f"Creating Qdrant collection '{self.collection_name}'...")
                self._http_json("PUT", f"{self.qdrant_url}/collections/{self.collection_name}",
                          {"vectors": {"size": vector_size, "distance": "Cosine"}})

    def _retrieve_context(self, sentence: str, top_k: int = 5) -> tuple[list[str], list[float]]:
        vector = self._ollama_embed(sentence)
        self._ensure_collection(len(vector))
        
        search_payload = {"vector": vector, "limit": top_k, "with_payload": True}
        resp = self._http_json("POST", 
                               f"{self.qdrant_url}/collections/{self.collection_name}/points/search",
                               search_payload)
        
        results = resp.get("result", [])
        context: list[str] = []
        for item in results:
            payload = item.get("payload", {})
            pln = payload.get("pln", [])
            if isinstance(pln, list):
                context.extend(pln)
                print(f"Retrieved context for '{sentence}': {pln}")
        return context, vector

    def _store_example(self, sentence: str, pln: list[str], vector: list[float]) -> None:
        self._ensure_collection(len(vector))
        payload = {"nl": sentence, "pln": pln}
        point_id = str(uuid.uuid4())
        
        self._http_json(
            "PUT",
            f"{self.qdrant_url}/collections/{self.collection_name}/points?wait=true",
            {"points": [{"id": point_id, "vector": vector, "payload": payload}]},
        )
        
    # REVERSE LOOKUP HELPER
    def _get_nl_from_proof(self, proof_data: Any) -> List[str]:
        """
        Extracts atomic statements from the proof and finds their NL source.
        """
        retrieved_nl = set()
        proof_items = []

        try:
            if isinstance(proof_data, list):
                proof_items = [str(x) for x in proof_data]
            elif isinstance(proof_data, str):
                if proof_data.strip().startswith("["):
                    proof_items = ast.literal_eval(proof_data)
                    proof_items = [str(x) for x in proof_items]
                else:
                    proof_items = [proof_data]
            else:
                proof_items = [str(proof_data)]
        except:
            proof_items = [str(proof_data)]

        atoms_to_search = set()
        
        for item_str in proof_items:
            matches = re.findall(r'\([^()]+?\)', item_str)
            for match in matches:
                # Filter out metadata like (STV 1.0 1.0) or short noise
                if "STV" in match or len(match) < 5:
                    continue
                atoms_to_search.add(match)

        print(f"[Reverse Lookup] Searching for atoms: {atoms_to_search}")

        # Search Qdrant for each specific atom
        for atom_str in atoms_to_search:
            try:
                vector = self._ollama_embed(atom_str)
                
                # Search
                search_payload = {"vector": vector, "limit": 1, "with_payload": True}
                resp = self._http_json("POST", 
                                    f"{self.qdrant_url}/collections/{self.collection_name}/points/search",
                                    search_payload)
                
                results = resp.get("result", [])
                if results:
                    if results[0]['score'] > 0.6: 
                        nl_sent = results[0].get("payload", {}).get("nl")
                        if nl_sent:
                            retrieved_nl.add(nl_sent)
            except Exception as e:
                print(f"Debug: Lookup failed for {atom_str}: {e}")

        return list(retrieved_nl)

    # INGEST
    def _ingest_single(self, text: str):
        context, vector = self._retrieve_context(text, top_k=5)
        print(f"[Ingest] Converting '{text}' with {len(context)} context items.")
        stmts = self.nl2pln(sentences=[text], context=context).pln_light
        self._store_example(text, stmts, vector=vector)
        with self._file_lock:
            with open(self.metta_file_path, "a", encoding="utf-8") as f:
                for stmt in stmts:
                    # Clean up any newlines in the statement to keep it strictly line-by-line
                    clean_stmt = " ".join(stmt.split()) 
                    
                    self.metta_handler.add_atom(clean_stmt)
                    f.write(clean_stmt + "\n")
                    
        return stmts

    async def ingest_batch(self, texts: list[str]):
        print(f"[Batch Ingest] Processing {len(texts)} items...")
        def _process_wrapper(text):
            try:
                atoms = self._ingest_single(text)
                return {"text": text, "atoms": atoms, "status": "success"}
            except Exception as e:
                print(f"Error processing '{text}': {e}")
                return {"text": text, "error": str(e), "status": "failed"}

        loop = asyncio.get_running_loop()
        tasks = [loop.run_in_executor(None, _process_wrapper, text) for text in texts]
        results = await asyncio.gather(*tasks)
        return results

    # QUERY 
    async def query(self, question: str):
        #Retrieve Context for Translation (Internal use only, not sent to LLM)
        context, _ = self._retrieve_context(question, top_k=5)
        
        print(f"[Query] Translating '{question}'...")
        pln_queries = self.nl2pln(sentences=[question], context=context).pln_light
        
        if not pln_queries:
            return {"answer": "I couldn't translate the query.", "proof": [], "retrieved_contexts": []}

        # Execute Query in MeTTa
        print(f"[Query] Executing PLN query: {pln_queries[0]}")
        target_query = pln_queries[0]
        raw_proof = self.metta_handler.query(target_query)
        raw_proof_str = str(raw_proof)
        print(f"[Query] Proof found: {raw_proof_str}")

        retrieved_contexts = self._get_nl_from_proof(raw_proof)
        print(f"[Query] Retrieved NL Contexts: {retrieved_contexts}")

        #Generate Answer (Using ONLY Proof)
        pred = self.answer_gen(
            question=question, 
            logical_proof=raw_proof_str
        )
        
        return {
            "question": question,
            "pln_query": target_query,
            "raw_proof": raw_proof_str,
            "retrieved_contexts": retrieved_contexts, 
            "answer": pred.answer
        }

    def reset_db(self):
        try:
            self._http_json("DELETE", f"{self.qdrant_url}/collections/{self.collection_name}")
            print("Collection deleted.")
        except urllib.error.HTTPError:
            pass