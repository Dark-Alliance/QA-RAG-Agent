
# QA RAG Agent

A Retrieval-Augmented Generation (RAG) application that allows users
to upload PDF documents and ask questions about their content.

The application uses IBM watsonx.ai for language generation and
embeddings, LangChain for the RAG pipeline, ChromaDB for vector
storage, and Gradio for the user interface.

## Features

- Upload PDF documents.
- Extract and split document content into smaller chunks.
- Generate vector embeddings using IBM watsonx.ai.
- Store document embeddings in ChromaDB.
- Retrieve relevant document sections based on user questions.
- Generate context-aware answers using an LLM.
- Simple web interface built with Gradio.

## Tech Stack

- Python
- IBM watsonx.ai
- LangChain
- ChromaDB
- Gradio
- PyPDF

## Project Architecture

PDF Upload
    |
    v
Document Loader
    |
    v
Text Splitter
    |
    v
Embedding Model
    |
    v
ChromaDB Vector Store
    |
    v
Retriever
    |
    v
LLM + Retrieved Context
    |
    v
Generated Answer

## Prerequisites

Before running this project, you need:

- Python 3.10 or newer.
- An IBM Cloud account.
- Access to IBM watsonx.ai.
- An IBM watsonx.ai API key.
- An IBM watsonx.ai Project ID.
- Access to the selected language and embedding models.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/QA-RAG-Agent.git
```

### 2. Navigate to the project directory

```bash
cd QA-RAG-Agent
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure IBM watsonx.ai credentials

Obtain your API key from:

https://cloud.ibm.com/iam/apikeys

Configure your environment variables.

Windows PowerShell:

```powershell
$env:WATSONX_APIKEY="your_api_key"
$env:WATSONX_PROJECT_ID="your_project_id"
```

macOS/Linux:

```bash
export WATSONX_APIKEY="your_api_key"
export WATSONX_PROJECT_ID="your_project_id"
```

The default IBM watsonx.ai endpoint is US South.
If your project uses another region, configure WATSONX_URL accordingly.

### 7. Run the application

```bash
python app.py
```

### 8. Open the application

Visit:

http://127.0.0.1:7860

Upload a PDF document, enter a question, and receive an
answer based on the document.

## Configuration

The application uses the following environment variables:

| Variable | Description |
|---|---|
| WATSONX_APIKEY | IBM watsonx.ai API key |
| WATSONX_PROJECT_ID | Your IBM watsonx.ai Project ID |
| WATSONX_URL | IBM watsonx.ai service endpoint |

## Important Notes

- You must have access to IBM watsonx.ai to use this project.
- The original IBM Skills Network project ID is not intended for
  independent use.
- The selected foundation models must be available to your account.
- API keys and other credentials should never be committed to GitHub.
- ChromaDB currently uses temporary in-memory storage in this
  implementation. The document embeddings are recreated when
  a new question is processed.

## Future Improvements

- Persistent vector database storage.
- Support for multiple PDF documents.
- Conversational memory.
- Streaming responses.
- Improved document retrieval.
- Better error handling and logging.


