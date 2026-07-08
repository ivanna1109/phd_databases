import os
import time
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma, FAISS
from langchain_community.embeddings import OllamaEmbeddings
from tabulate import tabulate
import ollama

# Globalne konfiguracije
DATA_DIR = "/data"
CHROMA_DIR = "/chroma_db"
FAISS_DIR = "/app/faiss_db" 
OLLAMA_URL = "http://ollama:11434"
MODEL_NAME = "llama3.2:1b"

def load_documents(data_path):
    print("--- STEP 1: PDFs loading ---")
    docs = []
    for file in os.listdir(data_path):
        if file.endswith('.pdf'):
            file_path = os.path.join(data_path, file)
            loader = PyPDFLoader(file_path)
            docs.extend(loader.load())
    print(f"Successfully loaded {len(docs)} pages from PDFs.\n")
    return docs

def chunk_documents(docs, chunk_size, chunk_overlap):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)
    print(f"Chunk configuration (size={chunk_size}, overlap={chunk_overlap}): Created {len(chunks)} chunks.")
    return chunks

def initialize_databases(embeddings):
    chroma_s_path = f"{CHROMA_DIR}_small"
    chroma_l_path = f"{CHROMA_DIR}_large"
    faiss_s_path = f"{FAISS_DIR}_small"
    faiss_l_path = f"{FAISS_DIR}_large"

    if os.path.exists(chroma_s_path) and os.path.exists(faiss_s_path):
        print("[INFO] Found existing indices on disk. Loading databases...")
        
        start = time.time()
        db_chroma_small = Chroma(persist_directory=chroma_s_path, embedding_function=embeddings)
        db_chroma_large = Chroma(persist_directory=chroma_l_path, embedding_function=embeddings)
        print(f"ChromaDB databases loaded in: {time.time() - start:.2f}s")

        start = time.time()
        db_faiss_small = FAISS.load_local(faiss_s_path, embeddings, allow_dangerous_deserialization=True)
        db_faiss_large = FAISS.load_local(faiss_l_path, embeddings, allow_dangerous_deserialization=True)
        print(f"FAISS databases loaded in: {time.time() - start:.2f}s\n")

        return db_chroma_small, db_chroma_large, db_faiss_small, db_faiss_large

    else:
        print("[INFO] Databases do not exist. Initializing indexation (this happens ONLY ONCE)...")
        
        documents = load_documents(DATA_DIR)
        chunks_small = chunk_documents(documents, chunk_size=200, chunk_overlap=20)
        chunks_large = chunk_documents(documents, chunk_size=1000, chunk_overlap=100)
        print()

        start = time.time()
        db_chroma_small = Chroma.from_documents(chunks_small, embeddings, persist_directory=chroma_s_path)
        db_chroma_large = Chroma.from_documents(chunks_large, embeddings, persist_directory=chroma_l_path)
        chroma_time = time.time() - start

        start = time.time()
        db_faiss_small = FAISS.from_documents(chunks_small, embeddings)
        db_faiss_large = FAISS.from_documents(chunks_large, embeddings)
        
        os.makedirs(FAISS_DIR, exist_ok=True)
        db_faiss_small.save_local(faiss_s_path)
        db_faiss_large.save_local(faiss_l_path)
        faiss_time = time.time() - start

        print(f"ChromaDB indexing and saving finished: {chroma_time:.2f}s")
        print(f"FAISS indexing and saving finished: {faiss_time:.2f}s\n")
        
        return db_chroma_small, db_chroma_large, db_faiss_small, db_faiss_large

def query_single_config(db_object, question, url, model):
    start_time = time.time()
    retrieved_docs = db_object.similarity_search(question, k=4)
    retrieval_time = time.time() - start_time
    
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    
    prompt = f"""Answer the question exclusively using the following context. If there is no answer, say 'I don't know'.
    CONTEXT: {context}
    QUESTION: {question}"""
    
    start_time = time.time()
    response = ollama.Client(host=url).generate(model=model, prompt=prompt)
    llm_time = time.time() - start_time
    
    return retrieval_time, llm_time, response['response']

def run_experiment(q, db_c_small, db_c_large, db_f_small, db_f_large):
    res_table = []
    combs = [
        ("ChromaDB", db_c_small, "Small (200)"),
        ("ChromaDB", db_c_large, "Large (1000)"),
        ("FAISS (Baseline)", db_f_small, "Small (200)"),
        ("FAISS (Baseline)", db_f_large, "Large (1000)")
    ]
    
    print(f"\n=== RESULTS FOR QUERY: '{q}' ===")
    
    for db_name, db_obj, chunk_type in combs:
        ret_time, gen_time, full_answer = query_single_config(
            db_obj, q, OLLAMA_URL, MODEL_NAME
        )
        
        
        short_ans = full_answer[:100].replace("\n", " ") + "..."
        
        res_table.append([
            db_name, 
            chunk_type, 
            f"{ret_time:.4f} s", 
            f"{gen_time:.2f} s", 
            short_ans
        ])
        
    headers = ["Database", "Chunk Size", "Retrieval Time (DB)", "LLM Generation Time", "Short Answer"]
    print(tabulate(res_table, headers=headers, tablefmt="grid"))
    print("\n")


if __name__ == "__main__":
    print("--- STEP 0: Embeddings initialization ---")
    embeddings = OllamaEmbeddings(base_url=OLLAMA_URL, model="nomic-embed-text")

    db_chroma_s, db_chroma_l, db_faiss_s, db_faiss_l = initialize_databases(embeddings)

    print("========================================================")
    print("RAG Interactive Terminal is ready!")
    print("Type your question and press Enter. To exit, type 'exit'.")
    print("========================================================")

    while True:
        user_question = input("Ask question to RAG system: ")
        if user_question.strip().lower() == 'exit':
            print("Doviđenja! Gasim eksperiment...")
            break
        if not user_question.strip():
            continue
        
        run_experiment(user_question, db_chroma_s, db_chroma_l, db_faiss_s, db_faiss_l)