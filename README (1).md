# Fashion PDF RAG Chatbot

A Streamlit chatbot that answers fashion-industry questions using information
retrieved from your PDF documents. The design follows a retrieval-augmented
generation (RAG) pipeline: extract PDF text, split it into chunks, embed and
index the chunks, retrieve relevant passages for each question, and give those
passages to an LLM to write a grounded answer.

This project includes the Streamlit app, ingestion pipeline, and query code
described below. The two fashion PDFs currently in the project root are
discovered automatically; additional PDFs can go in `data/pdfs/`.

## Models and dependencies

- **Chat LLM:** `openai/gpt-4o-mini` through OpenRouter's OpenAI-compatible API.
  It generates answers from the retrieved fashion-document passages.
- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2`, run locally
  with Sentence Transformers. Use this same model for both document and query
  embeddings.
- **Vector database:** LanceDB with a local persistent table.
- **PDF extraction:** PyMuPDF.
- **Chunk representation:** LlamaIndex `TextNode` objects. A small character-based
  splitter keeps the requested chunk size and overlap measured in characters.
- **UI and API client:** Streamlit and the OpenAI Python SDK.

The `requirements.txt` manifest contains:

```text
streamlit
openai
lancedb
sentence-transformers
PyMuPDF
llama-index-core
```

Use Python 3.11 or newer. Sentence Transformers downloads the embedding model
on first use; the OpenRouter API is used for chat completions.

## Project layout

```text
.
├── app.py                 # Streamlit UI and question-answer orchestration
├── ingest.py              # PDF extraction, chunking, embedding, and indexing
├── rag.py                 # Query embedding, retrieval, and LLM response
├── requirements.txt
├── data/
│   ├── pdfs/              # Source fashion-industry PDFs
│   └── lancedb/           # Persistent local LanceDB data
└── .streamlit/
    ├── secrets.toml       # Local API key; do not commit
    └── secrets.toml.example
```

Keep PDFs in `data/pdfs/` (or in the project root for this demo). Run ingestion
whenever those documents change; the app can then query the persisted LanceDB
table. The index is stored locally in `data/lancedb/` and is ignored by Git.

## Setup

1. Create and activate a virtual environment, then install dependencies:

   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install -e .
   ```

2. Add your OpenRouter key to `.streamlit/secrets.toml` (copy
   `.streamlit/secrets.toml.example` to get the expected format):

   ```toml
   OPENROUTER_API_KEY = "your-openrouter-key"
   ```

   Never put API keys in source code or commit `secrets.toml`.

3. Put your fashion PDFs in `data/pdfs/`, build the index, and start the app:

   ```powershell
   python ingest.py
   python -m streamlit run app.py
   ```

   The PDFs already in the project root will also be indexed. You can build or
   refresh the index from the app's sidebar instead of running `ingest.py`.
   The first index build downloads `sentence-transformers/all-MiniLM-L6-v2`;
   allow time for that initial download. To use the chat, configure the
   OpenRouter key in `secrets.toml`, set `OPENROUTER_API_KEY` in your
   environment, or enter the key in the app sidebar.

The app and CLI read PDFs from the project root and `data/pdfs/`. Each full
ingestion replaces the existing LanceDB table so removed or changed PDFs do
not leave stale chunks behind. Scanned/image-only PDFs require OCR before
ingestion. The chat sends retrieved passages to OpenRouter; do not use
confidential documents unless you are permitted to share them with that
provider.

## RAG pipeline

### 1. Data extraction

Use PyMuPDF to extract text page by page. Keep the PDF filename and 1-based page
number with each page's text so answers can cite their sources.

```python
from pathlib import Path
import fitz

def extract_pages(pdf_path: Path) -> list[dict]:
    pages = []
    with fitz.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append({
                    "text": text,
                    "source": pdf_path.name,
                    "page": page_number,
                })
    return pages
```

This extracts text-based PDFs. Scanned/image-only documents need an OCR step
before they can be searched.

### 2. Chunking

Split each page into 600-character chunks with 100 characters of overlap.
These settings are measured in characters, not tokens. Keep the page metadata
on every LlamaIndex `TextNode`.

```python
from llama_index.core.schema import TextNode

def chunk_pages(pages: list[dict]) -> list[dict]:
    chunks = []
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            end = min(start + 600, len(text))
            chunk_text = text[start:end]
            node = TextNode(
                text=chunk_text,
                metadata={"source": page["source"], "page": page["page"]},
            )
            chunks.append({
                "node": node,
                "text": chunk_text,
                "source": page["source"],
                "page": page["page"],
            })
            if end == len(text):
                break
            start = end - 100
    return chunks
```

### 3. Embedding

Convert every chunk into a numeric vector with the chosen embedding model.
Retain the chunk text and metadata alongside each vector for retrieval.

```python
from sentence_transformers import SentenceTransformer

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

vectors = embedding_model.encode(
    [chunk["node"].text for chunk in chunks],
    normalize_embeddings=True,
)
```

### 4. Vector database

Store vectors, text, and source metadata in a persistent LanceDB table. This
example recreates the table on each full ingestion run, replacing old indexed
content so deleted or changed PDFs do not leave stale chunks behind.

```python
import lancedb

db = lancedb.connect("data/lancedb")
table = db.create_table(
    "fashion_pdfs",
    data=[
        {
            "id": chunk_ids[index],
            "vector": vectors[index].tolist(),
            "text": chunk["node"].text,
            "source": chunk["node"].metadata["source"],
            "page": chunk["node"].metadata["page"],
        }
        for index, chunk in enumerate(chunks)
    ],
    mode="overwrite",
)
```

Build `chunk_ids` deterministically from the source filename, page number, and
chunk position.

### 5. Query embedding

Embed each user question using the exact same model and normalization settings
used for the indexed PDF chunks.

```python
query_vector = embedding_model.encode(
    [question],
    normalize_embeddings=True,
)[0]
```

### 6. Data retrieval

Find the nearest chunks in LanceDB. Start with a small top-k value, such as 4,
and tune it against real questions. Return the original text and metadata for
citations.

```python
matches = (
    table.search(query_vector.tolist())
    .limit(4)
    .to_list()
)
```

Format the returned documents as context, including each filename and page
number. Optionally reject weak matches using a distance threshold selected by
testing against your own documents.

### 7. Pass retrieved context to the LLM

Send the question and retrieved passages to OpenRouter through the OpenAI SDK.
Tell the model to answer only from the provided context and to say when the
documents do not contain the answer. Ask it to cite filenames and page numbers.

```python
import streamlit as st
from openai import OpenAI

llm = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=st.secrets["OPENROUTER_API_KEY"],
)

response = llm.chat.completions.create(
    model="openai/gpt-4o-mini",
    messages=[
        {
            "role": "system",
            "content": (
                "You are a fashion-industry research assistant. Answer using "
                "only the supplied document context. If it does not contain "
                "the answer, say so. Cite supporting sources by filename and "
                "page number; do not invent facts or citations."
            ),
        },
        {
            "role": "user",
            "content": f"Document context:\n{context}\n\nQuestion: {question}",
        },
    ],
)
answer = response.choices[0].message.content
```

In `app.py`, gather the question with Streamlit, call the query/retrieval
functions from `rag.py`, build `context` from the matched text and source/page
metadata, and display the answer and citations. Keep API credentials in
Streamlit secrets, not in the prompt or logs.

## Quality checks and limitations

- Test questions about designers, materials, sustainability, retail, trends,
  and other topics actually covered by the PDFs. Verify citations against the
  source pages and include questions whose answers are absent from the corpus.
- If answers are irrelevant, inspect extracted text and retrieved chunks before
  changing the LLM prompt. Tune chunk size, overlap, and top-k using those
  examples.
- This starter design uses local LanceDB persistence. A hosted deployment may
  have ephemeral storage; use durable storage or a hosted vector database if
  the index must survive restarts.
- Do not upload confidential or copyrighted documents unless you have
  permission. Retrieved content is sent to the configured LLM provider as part
  of the prompt.
