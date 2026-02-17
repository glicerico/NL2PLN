import json
import os
import uuid
import urllib.error
import urllib.request
import dspy
import asyncio

from pettachainer.pettachainer import PeTTaChainer
from nl2pln import NL2PLNModule

# DSPy Signature for Final Answer Generation
class ProofToAnswer(dspy.Signature):
    """
    You are a helpful assistant. You are given a user's natural language question
    and a logical result/proof derived from a Probabilistic Logic Network (PLN) engine.
    Your job is to answer the user's question based strictly on the logical result.
    """
    question = dspy.InputField(desc="The original question asked by the user")
    logical_proof = dspy.InputField(desc="The raw result from the MeTTa PLN engine")
    answer = dspy.OutputField(desc="A natural language answer based on the proof")


class PLNRAGService:
    def __init__(self, 
                 module_path: str, 
                 ollama_url: str = "http://localhost:11434/api/embeddings",
                 qdrant_url: str = "http://localhost:6333",
                 collection_name: str = "nl2pln_examples",
                 openai_model: str = "openai/gpt-4o-mini"):
        
        self.ollama_url = ollama_url
        self.qdrant_url = qdrant_url
        self.collection_name = collection_name
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is missing")
            
        self.lm = dspy.LM(openai_model, api_key=api_key, cache=False)
        
        dspy.configure(lm=self.lm, temperature=0.1, max_tokens=4000)
        
        # Load Core Modules
        self.metta_handler = PeTTaChainer()
        self.training_module = NL2PLNModule()
        print(f"Loading NL2PLN module from: {module_path}")
        self.training_module.load(module_path)
        self.nl2pln = self.training_module.nl2pln
        
        self.answer_gen = dspy.Predict(ProofToAnswer)

    # HTTP Helpers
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


    async def ingest_batch(self, texts: list[str]):
        """
        Processes a list of sentences concurrently.
        """
        print(f"[Batch Ingest] Processing {len(texts)} items...")

        def _process_single(text):
            try:
                return {
                    "text": text,
                    "atoms": self.ingest(text), 
                    "status": "success"
                }
            except Exception as e:
                print(f"Error processing '{text}': {e}")
                return {"text": text, "error": str(e), "status": "failed"}

        # Run them in parallel using asyncio
        loop = asyncio.get_running_loop()
        tasks = [
            loop.run_in_executor(None, _process_single, text)
            for text in texts
        ]
        
        results = await asyncio.gather(*tasks)
        return results

    async def query(self, question: str):
        """
        1. Retrieve similar past translations (context).
        2. Translate Question -> PLN Query.
        3. Execute Query in MeTTa.
        4. Generate Natural Language Answer via OpenAI.
        """
        context, _ = self._retrieve_context(question, top_k=5)
        
        print(f"[Query] Translating '{question}' with {len(context)} context items.")
        pln_queries = self.nl2pln(sentences=[question], context=context).pln_light
        
        if not pln_queries:
            return {"answer": "I couldn't translate the query.", "proof": []}

        target_query = pln_queries[0]
        raw_proof = self.metta_handler.query(target_query)
        
        print(f"[Query] Proof found: {raw_proof}")
        pred = self.answer_gen(question=question, logical_proof=str(raw_proof))
        
        return {
            "question": question,
            "pln_query": target_query,
            "raw_proof": str(raw_proof),
            "answer": pred.answer
        }

    def reset_db(self):
        try:
            self._http_json("DELETE", f"{self.qdrant_url}/collections/{self.collection_name}")
            print("Collection deleted.")
        except urllib.error.HTTPError:
            pass