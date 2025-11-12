💊 Pharma AI / Agentic AI Consultant – Document QA Assistant
🔍 Overview

This project is built as part of the consulting role "AI / Agentic AI Consultant – Pharma Production", with the goal of building intelligent AI systems that assist pharmaceutical API (Active Pharmaceutical Ingredient) production processes. The assistant leverages Agentic AI and LLMs (via Together API) to process technical PDF documents and answer context-specific questions.

The project involves:

Reading pharmaceutical production documents (PDFs)

Splitting content intelligently into chunks

Embedding and indexing the data using FAISS

Building a Retrieval-Augmented Generation (RAG) pipeline

Enabling pharma-specific question-answering via a Streamlit interface

🧠 Use Case

As a Data & AI Consultant, you're expected to:

Identify high-value use cases in pharma (e.g., predictive maintenance, production optimization)

Build AI tools that enable faster decision-making

Deploy document QA agents that assist in understanding complex API production documents

This assistant is a pilot project designed to:

Process and understand pharma PDFs (e.g., SOPs, tech sheets, production protocols)

Answer domain-specific questions in real-time

Reduce human effort and accelerate pharmaceutical R&D/operations

📦 Tech Stack
Component	Tool / Library
Programming Language	Python 3.10+
UI	Streamlit
LLM Provider	Together.ai (Mixtral 8x7B)
PDF Parsing	Unstructured + LangChain Loader
Embedding Model	HuggingFace all-MiniLM-L6-v2
Vector DB	FAISS
Retrieval QA Chain	LangChain
Agentic Pipeline	LangGraph (Pluggable)
🛠️ Setup Instructions

Clone the repo and install dependencies

git clone <repo-url>
cd pharma-ai-assistant
pip install -r requirements.txt


Set the API keys

You need to set the following environment variables:

export TOGETHER_API_KEY=your_together_api_key
export TAVILY_API_KEY=your_tavily_api_key


Or set them in the script directly using:

os.environ["TOGETHER_API_KEY"] = "your_key_here"
os.environ["TAVILY_API_KEY"] = "your_key_here"


Install additional dependencies for PDF parsing

pip install unstructured unstructured_inference "pillow[heif]" python-magic


⚠️ This is essential to make UnstructuredPDFLoader work.

▶️ How to Run
streamlit run pharma_ai_assistant.py


Upload a PDF document related to pharma (e.g., production guideline, research summary), and ask questions like:

"What is the API yield mentioned in the process?"

"How does the system ensure purity?"

"What are the key manufacturing steps?"

🧩 Features

✅ PDF upload and chunking

✅ HuggingFace embeddings with FAISS vector store

✅ Mixtral 8x7B LLM with Together.ai for cost-effective generation

✅ RetrievalQA with source document transparency

✅ Designed for medical & pharmaceutical domain

📁 Project Structure
.
├── pharma_ai_assistant.py       # Main app file
├── requirements.txt             # All necessary dependencies
├── README.md                    # This file

📌 Future Scope

This pilot project can be extended to:

Build multi-agent RAG pipelines with LangGraph

Integrate MongoDB for query + response logging

Enable PDF summarization + Test Case Generation

Connect with real-time pharma sensor data for predictive maintenance use cases

📄 Reference: Job Role Summary

Project Title: AI / Agentic AI Consultant – Pharma Production (Basel preferred)
Service: Data & AI
Service Type: Algorithm Design-ML
Industry: Biotech & Life Sciences
Role: Build short AI pilots for pharma API production, apply agentic AI, deliver QA systems for high-value tasks.

👤 Author

Abhishek Prithvi Teja Angadala
Agentic AI Consultant | Applied AI Enthusiast | Data Scientist