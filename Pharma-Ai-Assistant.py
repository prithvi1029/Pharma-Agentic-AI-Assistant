import os
import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langgraph.graph import StateGraph, END
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains.retrieval_qa.base import RetrievalQA
os.environ['TAVILY_API_KEY'] = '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'
os.environ['TOGETHER_API_KEY'] = 'fa8e3ca9951bfafbd565a680b69625467935ee44b94e518e9eb6fbd706d0d937'
llm = ChatOpenAI(model_name='mistralai/Mixtral-8x7B-Instruct-v0.1', openai_api_base='https://api.together.xyz/v1', openai_api_key=os.environ['TOGETHER_API_KEY'], temperature=0.3)
prompt = ChatPromptTemplate.from_template('\nYou are a helpful medical assistant.\nAnswer the user question based on the context.\nOnly use the provided context. Do not hallucinate.\n\nContext:\n{context}\n\nQuestion:\n{question}\n')
st.set_page_config(page_title='💊 Pharma AI Assistant')
st.title('💊 Pharma AI Assistant')
pdf_file = st.file_uploader('📄 Upload a Pharma PDF Document', type=['pdf'])
if pdf_file:
    with st.spinner('📚 Reading and indexing document...'):
        file_path = f'./tmp_{pdf_file.name}'
        with open(file_path, 'wb') as f:
            f.write(pdf_file.read())
        loader = UnstructuredPDFLoader(file_path)
        data = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)
        docs = text_splitter.split_documents(data)
        embeddings = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
        db = FAISS.from_documents(docs, embedding=embeddings)
        retriever = db.as_retriever(search_type='similarity', k=5)
        qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, return_source_documents=True)
        st.success('✅ Document indexed successfully!')
        query = st.text_input('💬 Ask a medical or pharma-related question based on the document:')
        if query:
            with st.spinner('🧠 Thinking...'):
                result = qa_chain.invoke({'query': query})
                st.markdown('### 🧾 Answer')
                st.write(result['result'])
                with st.expander('📚 Sources'):
                    for doc in result['source_documents']:
                        st.write(doc.metadata.get('source', 'Unknown'))
                        st.write(doc.page_content[:300] + '...')
