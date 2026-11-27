
"""
QA RAG Agent
============

A Retrieval-Augmented Generation application that allows users to:
1. Upload a PDF document.
2. Split the document into smaller chunks.
3. Generate embeddings using IBM watsonx.ai.
4. Store the embeddings in ChromaDB.
5. Retrieve relevant chunks based on a question.
6. Generate an answer using an IBM watsonx.ai language model.

-------------------------------------------------------
HOW TO RUN THIS PROJECT LOCALLY
-------------------------------------------------------

1. Install Python 3.10 or newer.

2. Clone this repository:
   git clone https://github.com/YOUR_USERNAME/QA-RAG-Agent.git

3. Navigate into the project:
   cd QA-RAG-Agent

4. (Recommended) Create a virtual environment:
   python -m venv .venv

5. Activate the virtual environment:

   Windows PowerShell:
   .venv\Scripts\Activate.ps1

   Windows CMD:
   .venv\Scripts\activate.bat

   macOS/Linux:
   source .venv/bin/activate

6. Install dependencies:
   pip install -r requirements.txt

7. Create an IBM watsonx.ai account and obtain:
   - IBM watsonx.ai API key
   - IBM watsonx.ai Project ID

   API key:
   https://cloud.ibm.com/iam/apikeys

   watsonx.ai:
   https://dataplatform.cloud.ibm.com/

8. Set the required environment variables.

   Windows PowerShell:
   $env:WATSONX_APIKEY="your_api_key"
   $env:WATSONX_PROJECT_ID="your_project_id"

   macOS/Linux:
   export WATSONX_APIKEY="your_api_key"
   export WATSONX_PROJECT_ID="your_project_id"

9. Run the application:
   python app.py

10. Open:
    http://127.0.0.1:7860

IMPORTANT:
- Never upload your API key or other credentials to GitHub.
- You need access to IBM watsonx.ai and the selected models.
- IBM Skills Network's "skills-network" project ID is not a
  substitute for your own IBM watsonx.ai project ID.
"""


import os

import gradio as gr

from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from langchain_ibm import WatsonxLLM, WatsonxEmbeddings

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate


# -------------------------------------------------------
# IBM WATSONX.AI CONFIGURATION
# -------------------------------------------------------

# Read credentials from environment variables.
# Do not hardcode your API key or Project ID here.

WATSONX_APIKEY = os.getenv("WATSONX_APIKEY")
WATSONX_PROJECT_ID = os.getenv("WATSONX_PROJECT_ID")

WATSONX_URL = os.getenv(
    "WATSONX_URL",
    "https://us-south.ml.cloud.ibm.com"
)


def validate_credentials():
    """
    Check whether the required IBM watsonx.ai credentials exist.
    """

    if not WATSONX_APIKEY:
        raise ValueError(
            "WATSONX_APIKEY is missing. "
            "Please configure your IBM watsonx.ai API key."
        )

    if not WATSONX_PROJECT_ID:
        raise ValueError(
            "WATSONX_PROJECT_ID is missing. "
            "Please configure your IBM watsonx.ai Project ID."
        )


# -------------------------------------------------------
# LANGUAGE MODEL
# -------------------------------------------------------

def get_llm():

    validate_credentials()

    model_id = "mistralai/mistral-small-3-1-24b-instruct-2503"

    parameters = {
        GenParams.MAX_NEW_TOKENS: 256,
        GenParams.TEMPERATURE: 0.5,
    }

    watsonx_llm = WatsonxLLM(
        model_id=model_id,
        url=WATSONX_URL,
        project_id=WATSONX_PROJECT_ID,
        apikey=WATSONX_APIKEY,
        params=parameters,
    )

    return watsonx_llm


# -------------------------------------------------------
# DOCUMENT LOADER
# -------------------------------------------------------

def document_loaders(file_path):

    # Gradio passes a file path because type="filepath".
    # PyPDFLoader accepts the path directly.

    loader = PyPDFLoader(file_path)

    loaded_document = loader.load()

    return loaded_document


# -------------------------------------------------------
# TEXT SPLITTER
# -------------------------------------------------------

def text_splitter(data):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=50,
        length_function=len,
    )

    chunks = splitter.split_documents(data)

    return chunks


# -------------------------------------------------------
# EMBEDDING MODEL
# -------------------------------------------------------

def watsonx_embedding():

    validate_credentials()

    embedding = WatsonxEmbeddings(
        model_id="ibm/granite-embedding-278m-multilingual",
        url=WATSONX_URL,
        project_id=WATSONX_PROJECT_ID,
        apikey=WATSONX_APIKEY,
    )

    return embedding


# -------------------------------------------------------
# VECTOR DATABASE
# -------------------------------------------------------

def vector_database(chunks):

    embedding_model = watsonx_embedding()

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
    )

    return vectordb


# -------------------------------------------------------
# RETRIEVER
# -------------------------------------------------------

def retriever(file_path):

    splits = document_loaders(file_path)

    chunks = text_splitter(splits)

    vectordb = vector_database(chunks)

    retriever_obj = vectordb.as_retriever()

    return retriever_obj


# -------------------------------------------------------
# RAG QUESTION-ANSWERING FUNCTION
# -------------------------------------------------------

def retriever_qa(file_path, query):

    if not file_path:
        raise gr.Error("Please upload a PDF document.")

    if not query or not query.strip():
        raise gr.Error("Please enter a question.")

    try:

        llm = get_llm()

        retriever_obj = retriever(file_path)

        prompt = ChatPromptTemplate.from_template(
            """
            Answer the question based only on the following context.

            If the answer cannot be found in the context,
            clearly say that you don't know.

            Context:
            {context}

            Question:
            {input}
            """
        )

        combine_docs_chain = create_stuff_documents_chain(
            llm,
            prompt,
        )

        qa = create_retrieval_chain(
            retriever_obj,
            combine_docs_chain,
        )

        response = qa.invoke({
            "input": query
        })

        return response["answer"]

    except gr.Error:
        raise

    except Exception as e:
        raise gr.Error(
            f"Something went wrong: {str(e)}"
        )


# -------------------------------------------------------
# GRADIO INTERFACE
# -------------------------------------------------------

rag_application = gr.Interface(

    fn=retriever_qa,

    allow_flagging="never",

    inputs=[

        gr.File(
            label="Upload the PDF File",
            file_count="single",
            file_types=[".pdf"],
            type="filepath",
        ),

        gr.Textbox(
            label="Input Query",
            lines=2,
            placeholder="Type your question here...",
        ),

    ],

    outputs=gr.Textbox(
        label="Output"
    ),

    title="RAG Chatbot",

    description=(
        "Upload a PDF document and ask any question. "
        "The chatbot will try to answer using the provided document."
    ),
)


# -------------------------------------------------------
# LAUNCH APPLICATION
# -------------------------------------------------------

if __name__ == "__main__":

    # Local access only by default.
    # Set share=True only if you intentionally want a public
    # Gradio sharing URL.

    rag_application.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
    )
