# LangChain learning project

A "chat with your documents" assistant that grows step by step, running on a local model with Ollama.

| Step | What you learn | Folder |
|---|---|---|
| 1 | LangChain basics: models, prompts, chains, structured output | `step1_basics/` |
| 2 | RAG: load documents, embed into Chroma, answer with sources | `step2_rag/` |
| 3 | LangGraph agent: tools, memory, human approval | `step3_agent/` (in progress) |
| 4 | CrewAI crew + Streamlit UI + LangSmith tracing | later |

## One-time setup (Windows)

1. **Install Python 3.12** from python.org. Tick "Add python.exe to PATH" in the installer.
2. **Install Ollama** from https://ollama.com/download. It runs in the background and uses your GPU automatically.
3. **Download the model** in a terminal (PowerShell):
   ```powershell
   ollama pull qwen3.5:9b
   ollama run qwen3.5:9b "hello"   # quick test, then type /bye
   ```
   Optional: to keep models on the D drive, set a user environment variable `OLLAMA_MODELS` to e.g. `D:\ollama\models` and restart Ollama before pulling.
4. **Create a virtual environment** in this folder and install the packages:
   ```powershell
   cd D:\path\to\langchain-project
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   If PowerShell blocks the activate script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

## Step 1: run the lessons

```powershell
cd step1_basics
python 01_chat.py                 # messages, invoke, streaming
python 02_prompts_and_chains.py   # templates, the | pipe, batch, multi-step chains
python 03_structured_output.py    # typed data out of free text (Pydantic)
```

Read each file top to bottom: the comments explain each concept. Try changing the prompts, the `temperature`, or the `SupportTicket` fields, and see what changes.

To try another model, pull it and change `MODEL` in `step1_basics/config.py` (for example `gemma4:12b`).

## Step 2: RAG document assistant

RAG (retrieval-augmented generation) lets the model answer from documents you give it instead of from memory:
**load** web pages → **split** them into chunks → **embed** each chunk as a vector → **store** in Chroma → for each question **retrieve** the closest chunks → **answer** from them, with sources.
The documents are pages from LangChain's public docs, so the assistant answers questions about LangChain itself.

One-time setup for this step: pull the embedding model (it turns text into vectors; the chat model still writes the answers).

```powershell
ollama pull nomic-embed-text
```

Run the lessons:

```powershell
cd step2_rag
python 01_rag_assistant.py    # the full RAG flow on 1 doc page, 2 fixed questions
python 02_rag_chat.py         # type your own questions; the store is saved in chroma_db/
python 03_rag_multi_docs.py   # same chat over 5 doc pages; shows which pages each answer used
```

Type `exit` to leave the chat in 02 and 03.

Notes:
- 02 and 03 download and embed the pages only on their first run, then reuse the saved folder (`chroma_db/`, `chroma_db_multi/`). Delete that folder to rebuild it, for example after changing `URLS`.
- The assistant is told to answer only from the retrieved text, so off-topic questions get "I don't know".
- Try changing `chunk_size`, the number of chunks retrieved (`k`), or the pages in `URLS`, and compare the answers.
- The warnings about `langchain-community` being sunset and `USER_AGENT` not being set are harmless.
