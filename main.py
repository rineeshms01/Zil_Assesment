# Import the libraries
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
import os
import tempfile
from dotenv import load_dotenv

# Environment setup
load_dotenv()
os.environ["GROQ_API_KEY"] = "GROQ_API_KEY"

def setup_qa_chain_from_pdf(file: UploadFile, chunk_size: int = 1000):
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file.file.read())
        tmp_path = tmp.name

    # Load and split PDF
    pdf_loader = PyPDFLoader(tmp_path)
    pages = pdf_loader.load_and_split()
    full_text = " ".join([page.page_content for page in pages])
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size)
    chunks = text_splitter.split_text(full_text)

    # Create embeddings + vectorstore
    embeddings = HuggingFaceEmbeddings()
    vectorstore = FAISS.from_texts(chunks, embeddings)
    retriever = vectorstore.as_retriever()

    # LLM
    llm = ChatGroq(
        groq_api_key=os.environ["GROQ_API_KEY"],
        model="mixtral-8x7b-32768"
    )

    # Define prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Use the given context to answer."),
        ("human", "{input}")
    ])

    # Create chain: stuff documents → retrieval
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    qa_chain = create_retrieval_chain(retriever, combine_docs_chain)
    return qa_chain

# FastAPI app
app = FastAPI()
qa_chain_global = None

@app.post("/upload_pdf/")
async def upload_pdf(file: UploadFile = File(...)):
    global qa_chain_global
    try:
        qa_chain_global = setup_qa_chain_from_pdf(file)
        return {"message": "PDF processed and QA chain is ready."}
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/ask/")
async def ask_question(question: str = Form(...)):
    global qa_chain_global
    if qa_chain_global is None:
        return JSONResponse(content={"error": "No PDF uploaded yet."}, status_code=400)
    
    # Use new API
    result = qa_chain_global.invoke({"input": question})
    
    return {
        "answer": result["answer"],
        "sources": [
            {
                "content": doc.page_content,
                "metadata": doc.metadata
            }
            for doc in result["context"]
        ]
    }

@app.get("/")
async def root():
    return {"message": "ZIL Assessment API is running."}
