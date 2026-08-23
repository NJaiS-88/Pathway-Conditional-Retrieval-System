# Pathway Learning: A Conditional Retrieval System

A topic-aware, conditional Retrieval-Augmented Generation (RAG) assistant built with LangGraph. The system classifies each student query by intent, retrieves context from the appropriate topic-specific knowledge base, and generates a structured response tailored to that intent.

---

## System Architecture

<!--
Attach the system architecture diagram below.
Suggested format: PNG or SVG, placed in an /assets folder in the repository,
then referenced as: ![System Architecture](./assets/architecture.png)
-->

![System Architecture](system_architecture.png)

---

## Overview

Traditional single-shot RAG systems retrieve from one fixed knowledge base regardless of what a query is actually asking for. This project addresses that limitation by first classifying the intent behind a student's question, then routing the query to one of three separate, purpose-built retrieval pipelines before generating a response.

The assistant supports three subjects — Generative AI, Agentic AI, and the MERN Stack — and for each subject maintains three distinct document collections: conceptual material, practice questions, and applied/real-world examples. A query is answered using only the collection relevant to both the selected subject and the detected intent, which keeps retrieved context tightly scoped and reduces irrelevant or noisy retrieval.

## What Has Been Implemented

**Intent classification.** An LLM-based classifier node reads the latest user message and assigns it to one of four categories: `concept`, `practice`, `step`, or `general`. This classification determines the execution path through the graph.

**Conditional routing.** Using LangGraph's conditional edges, the graph routes each query to a dedicated retrieval node based on the classified intent, rather than always executing the same fixed pipeline.

**Topic- and type-scoped retrieval.** Three separate FAISS vector stores are built — one each for concept material, practice material, and example material — with every chunk tagged with subject-level metadata (Generative AI, Agentic AI, or MERN Stack) at ingestion time. Retrieval combines semantic similarity search with a metadata filter on the selected subject, ensuring answers are grounded only in material relevant to both the current topic and query type.

**Document ingestion pipeline.** Source PDFs are loaded, split into overlapping chunks, and embedded using a sentence-transformer model, then indexed into their respective FAISS stores at application startup.

**Context-aware response generation.** A final response node assembles the retrieved context, the conversation history, the detected query type, and the active subject into a single prompt, then generates a structured, subject-appropriate answer. General conversational queries bypass retrieval entirely and are answered directly.

**Conversational memory.** Prior turns in the conversation are passed back into the graph on each new query, allowing the assistant to maintain continuity across a session rather than treating every message as an isolated request.

**Chat interface.** A Streamlit front end provides subject selection and a persistent chat interface, rendering assistant responses as formatted Markdown, including tables and structured lists, rather than raw text.

**Deployment and uptime handling.** The application is deployable on Render as a web service, with environment-based secret management for the LLM API key. A scheduled GitHub Actions workflow periodically pings the deployed instance's health endpoint to mitigate free-tier cold starts.

## Technology Stack

| Layer | Technology |
|---|---|
| Orchestration | LangGraph (StateGraph, conditional edges) |
| Language Model | Groq-hosted LLM (`openai/gpt-oss-120b`) via `langchain-groq` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` via `langchain-huggingface` |
| Vector Storage | FAISS (`langchain-community`) |
| Document Loading | `PyPDFLoader` (`langchain-community`) |
| Text Chunking | `RecursiveCharacterTextSplitter` (`langchain-text-splitters`) |
| Frontend | Streamlit |
| Configuration | `python-dotenv` |
| Deployment | Render |
| Uptime Monitoring | GitHub Actions (scheduled workflow) |

## Project Structure

```
.
├── pathway.py              # Core LangGraph application: state, nodes, routing, graph compilation
├── streamlit_ui.py         # Streamlit chat interface
├── requirements.txt        # Python dependencies
├── .env                    # Local environment variables (not committed)
├── .gitignore
├── assets/
│   └── architecture.png    # System architecture diagram
├── .github/
│   └── workflows/
│       └── keep-alive.yml  # Scheduled health-check ping
├── gen_ai_concept.pdf
├── gen_ai_practice.pdf
├── gen_ai_example.pdf
├── agentic_ai_concept.pdf
├── agentic_ai_practice.pdf
├── agentic_ai_example.pdf
├── mern_concept.pdf
├── mern_practice.pdf
└── mern_example.pdf
```

## How to Run

### 1. Clone the repository and set up an environment

```bash
git clone <repository-url>
cd <repository-folder>
python3 -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure the API key

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Ensure source documents are present

Confirm all nine PDFs listed in the project structure above are present in the root directory. These are required at startup to build the FAISS indexes.

### 5. Run the command-line version (optional)

```bash
python pathway.py
```

### 6. Run the Streamlit application

```bash
streamlit run streamlit_ui.py
```

The application will build its embedding indexes on first launch, which may take a short while depending on document size. Once loading completes, select a subject and begin the conversation.
