# NL2PLN: Natural Language to Probabilistic Logic Network

This repository contains the NL2PLN model, designed to translate natural language into Probabilistic Logic Network (PLN) expressions. It includes modules for training (Simba, GEPA) and usage examples with Vector DB context retrieval.

## 1. System Requirements

Before installing the Python packages, you must install **SWI-Prolog**, which is required for the `janus` bridge.

### 🐧 Linux (Ubuntu/Debian)
```bash
# Add the stable repository
sudo add-apt-repository ppa:swi-prolog/stable
sudo apt-get update

# Install SWI-Prolog
sudo apt-get install swi-prolog
```

### 🍎 macOS
```bash
# Install via Homebrew
brew install swi-prolog
```

### 🪟 Windows
1. Download the **SWI-Prolog Stable Release** installer from [swi-prolog.org](https://www.swi-prolog.org/download/stable).
2. During installation, check the box **"Add swipl to the system PATH for all users"**.
3. Restart your terminal/PowerShell after installation.

---

## 2. Python Installation

It is highly recommended to use a virtual environment.

### Step 1: Clone Repositories
You need to clone the dependencies (`PeTTa`, `PeTTaChainer`) and this repository.

```bash
# 1. Create and activate a virtual environment
python -m venv venv

# Linux/macOS
source venv/bin/activate
# Windows
.\venv\Scripts\activate

# 2. Clone and install PeTTa
git clone https://github.com/patham9/PeTTa.git
cd PeTTa
pip install -e .
cd ..

# 3. Clone and install PeTTaChainer
git clone https://github.com/rTreutlein/PeTTaChainer.git
cd PeTTaChainer
pip install -e .
cd ..

# 4. Clone and install NL2PLN (Branch: PLN-RAG)
git clone -b PLN-RAG https://github.com/BekLG/NL2PLN.git
cd NL2PLN
pip install -e .
```

### Step 2: Configure Janus (Crucial Step)
To avoid version mismatches (e.g., `libswipl.so.9 not found`), you must configure your environment variables and ensure the Python bridge links to your specific SWI-Prolog installation.

#### 🐧 Linux / 🍎 macOS Configuration
Run the following to export the library path and force a clean install of `janus-swi`:

```bash
# 1. Export Library Path (Copy this to your ~/.bashrc or ~/.zshrc for persistence)
export SWI_HOME_DIR=$(swipl -g "current_prolog_flag(home,H),write(H)" -t halt)
export SWI_ARCH=$(swipl -g "current_prolog_flag(arch,A),write(A)" -t halt)
# Linux
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$SWI_HOME_DIR/lib/$SWI_ARCH
# macOS
export DYLD_LIBRARY_PATH=$DYLD_LIBRARY_PATH:$SWI_HOME_DIR/lib/$SWI_ARCH

# 2. Re-install janus-swi from source to link against your local library
pip uninstall -y janus-swi
pip install janus-swi --no-binary janus-swi --no-cache-dir
```

#### 🪟 Windows Configuration
If you added SWI-Prolog to your PATH during installation, usually no extra steps are needed. If you encounter errors:
1. Ensure `C:\Program Files\swipl\bin` is in your System PATH.
2. Run `pip install janus-swi --no-binary janus-swi --no-cache-dir --force-reinstall`.

---

## 3. Usage

### Prerequisites: API Keys
Both examples use OpenRouter to access the Language Model (Google Gemini). You must set your OpenRouter API key as an environment variable before running the scripts:

#### 🐧 Linux / 🍎 macOS
```bash
export OPENROUTER_API_KEY="your-api-key-here"
```

#### 🪟 Windows (PowerShell)
```powershell
$env:OPENROUTER_API_KEY="your-api-key-here"
```

### Basic Example
Run the standard translation model:
```bash
python src/usage_example.py
```

### Context-Aware Demo (RAG with Qdrant)
This demo retrieves top-k PLN translations from a local vector database to provide context for the translation.

**1. Start Local Services**
Bring up Qdrant and Ollama using Docker:
```bash
docker compose up -d
```

**2. Prepare Embedding Model**
Pull the embedding model into Ollama:
```bash
docker exec -it $(docker ps -qf "name=ollama") ollama pull nomic-embed-text
```

**3. Run the Context Example**
```bash
python src/usage_example_with_context.py
```

---

### 🚀 PLN RAG Server
This runs the full Retrieval-Augmented Generation server, built upon the expanded demo.

**1. Ensure Docker Services are Running:**
The server requires the Qdrant and Ollama containers to be active.
```bash
docker compose up -d
```
*(If you haven't already, ensure you pulled the embedding model using the command in the previous section).*

**2. Start the Server:**
Run the server module directly:
```bash
python -m PLN_RAG.server
```

**3. Access the API Documentation:**
Once the server is running, open your web browser to view the interactive API docs (Swagger UI):
*   **URL:** [http://0.0.0.0:8000/docs](http://0.0.0.0:8000/docs) (or [http://localhost:8000/docs](http://localhost:8000/docs))

---

### Understanding the Examples

Both examples (`src/usage_example.py` and `src/usage_example_with_context.py`) demonstrate how to translate natural language into logical statements (PLN) and reason over them using an inference engine (MeTTa).

**1. The Basic Example (`src/usage_example.py`)**
This script takes two simple sentences (`"Fido is a dog."` and `"Dogs are Animals."`) and a query (`"What is Fido?"`). 
- It uses a large language model (LLM) configured via DSPy to translate these into Probabilistic Logic Network (PLN) expressions. 
- `Fido is a dog.` becomes something like `(: statement1 (type Fido dog) (STV 1.0 1.0))`.
- `Dogs are Animals.` becomes an implication rule like `(: rule1 (Implication (type $x dog) (type $x animal)) (STV 1.0 1.0))`.
- These statements are loaded into the MeTTa inference engine (`PeTTaChainer`).
- Finally, it translates the query into a symbolic form `(: $prf (type Fido $y) $tv)` and evaluates it against the rule engine. The engine successfully applies the implication rule to infer a new fact that was never explicitly in the text: **Fido is an animal**.

**2. Context-Aware Translation (`src/usage_example_with_context.py`)**
When translating sentences one by one, language models can easily be inconsistent (for example, translating "is a" as `type` in one sentence and `Inheritance` in another). This script solves that by using a **Retrieval-Augmented Generation (RAG)** approach:
- As sentences are translated to PLN, they are stored in a local vector database (Qdrant) alongside their sentence embedding (generated by Ollama).
- When translating a *new* sentence (like `"Dogs are Animals."`), the system first searches the vector DB for semantically similar previous sentences.
- It retrieves their past PLN translations and provides them as context to the LLM. By seeing the previous context, the LLM knows to reuse the exact same structures and predicates (like `type`) and keep its output logically consistent with the existing knowledge base, making automated reasoning much simpler and more reliable.

---

## Troubleshooting

**Error:** `ImportError: libswipl.so.X: cannot open shared object file`
*   **Cause:** The Python package is looking for a different version of SWI-Prolog than the one installed, or the system cannot find the library file.
*   **Fix:**
    1. Ensure `LD_LIBRARY_PATH` (Linux) or `DYLD_LIBRARY_PATH` (macOS) is set as shown in the installation section.
    2. Run the "Re-install janus-swi" command with the `--no-binary` flag to rebuild the package against your specific system version.
