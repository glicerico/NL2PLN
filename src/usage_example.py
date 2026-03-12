from pettachainer.pettachainer import PeTTaChainer
from nl2pln import NL2PLNModule

import dspy

data = ["Fido is a dog."
       ,"Dogs are Animals."
       ]

query = "What is Fido?"

model = "openrouter/google/gemini-3-flash-preview"

dspy.configure(lm=dspy.LM(model,temperature=1.0, max_tokens=20000))
dspy.settings.configure(track_usage=True)

metta_handler = PeTTaChainer()

training_module = NL2PLNModule()
training_module.load("src/nl2plnModuleJan2026.json")

module = training_module.nl2pln

for elem in data:
    stmts = module(sentences=[elem], context=[]).pln_light
    for stmt in stmts:
        print(f"Adding statement: {stmt}")
        metta_handler.add_atom(stmt)

pln_querys = module(sentences=[query], context=[]).pln_light
for pln_query in pln_querys:
    print(f"Query: {pln_query} Result:")
    print(metta_handler.query(pln_query))

# Notes:
# 1. This script is a basic example translating natural language to PLN and reasoning over it.
#    - "Fido is a dog." -> `(: statement1 (type Fido dog) ...)`
#    - "Dogs are Animals." -> `(: rule1 (Implication (type $x dog) ...)`
#    These are loaded into a MeTTa inference engine (`PeTTaChainer`).
# 2. When asking "What is Fido?" (`(: $prf (type Fido $y) $tv)`), the engine correctly
#    infers a new fact that Fido is an animal using the implication rule.
#
# 3. For larger systems we should provide a context here of sentences and their pln representation
#    using the same or similar concepts. Retrieved from the knowledge base using Embeddings or similar.
#    This ensures that the representations stay consistent making the reasoning simpler.
#    See `usage_example_with_context.py` for a working example using Qdrant & Ollama embeddings.
