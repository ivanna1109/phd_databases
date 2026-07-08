import os
import time
import sqlite3
import csv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma, FAISS
from langchain_community.embeddings import OllamaEmbeddings
import ollama

class RAGPipeline:
    def __init__(self):
        self.DATA_DIR = "/data"
        self.CHROMA_DIR = "/chroma_db"
        self.FAISS_DIR = "/app/faiss_db" 
        self.OLLAMA_URL = "http://ollama:11434"
        self.MODEL_NAME = "llama3.2:1b"
        self.SQLITE_PATH = "/app/metadata.db"
        self.CSV_PATH = "/app/metadata.csv"
        
        self.embeddings = OllamaEmbeddings(base_url=self.OLLAMA_URL, model="nomic-embed-text")
        self.setup_sqlite()

    def setup_sqlite(self):
        """Kreira relaciju unutar SQL baze i puni je metapodacima (Teorijska osnova integracije)"""
        conn = sqlite3.connect(self.SQLITE_PATH)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS documents_meta (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_name TEXT UNIQUE,
                author TEXT,
                year INTEGER,
                category TEXT
            )
        ''')
        if os.path.exists(self.CSV_PATH):
            with open(self.CSV_PATH, mode='r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    cursor.execute('''
                        INSERT OR IGNORE INTO documents_meta (file_name, author, year, category)
                        VALUES (?, ?, ?, ?)
                    ''', (row['file_name'], row['author'], int(row['year']), row['category']))
        else:
            print(f"[WARNING] Metadata file not found at path: {self.CSV_PATH}")
            
        conn.commit()
        conn.close()

    def get_sql_filters(self):
        """Pomoćna funkcija koja vraća jedinstvene autore i godine za UI"""
        conn = sqlite3.connect(self.SQLITE_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT DISTINCT author FROM documents_meta")
        authors = [r[0] for r in cursor.fetchall()]
        cursor.execute("SELECT MIN(year), MAX(year) FROM documents_meta")
        years = cursor.fetchone()
        conn.close()
        return authors, years if years[0] is not None else (2020, 2026)

    def query_sql_metadata(self, selected_author, min_year):
        """Izvršava relacioni upit (Structured Query) da dobije dozvoljene fajlove"""
        conn = sqlite3.connect(self.SQLITE_PATH)
        cursor = conn.cursor()
        
        query = "SELECT file_name FROM documents_meta WHERE year >= ?"
        params = [min_year]
        if selected_author != "Svi Autori":
            query += " AND author = ?"
            params.append(selected_author)
            
        cursor.execute(query, params)
        allowed_files = [r[0] for r in cursor.fetchall()]
        conn.close()
        return allowed_files

    # --- Prethodne funkcije za učitavanje i seckanje ostaju iste ---
    def load_documents(self):
        docs = []
        for file in os.listdir(self.DATA_DIR):
            if file.endswith('.pdf'):
                file_path = os.path.join(self.DATA_DIR, file)
                loader = PyPDFLoader(file_path)
                docs.extend(loader.load())
        return docs

    def chunk_documents(self, docs, chunk_size, chunk_overlap):
        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        return splitter.split_documents(docs)

    def initialize_databases(self):
        chroma_s_path = f"{self.CHROMA_DIR}_small"
        chroma_l_path = f"{self.CHROMA_DIR}_large"
        faiss_s_path = f"{self.FAISS_DIR}_small"
        faiss_l_path = f"{self.FAISS_DIR}_large"

        if os.path.exists(chroma_s_path) and os.path.exists(faiss_s_path):
            db_chroma_small = Chroma(persist_directory=chroma_s_path, embedding_function=self.embeddings)
            db_chroma_large = Chroma(persist_directory=chroma_l_path, embedding_function=self.embeddings)
            db_faiss_small = FAISS.load_local(faiss_s_path, self.embeddings, allow_dangerous_deserialization=True)
            db_faiss_large = FAISS.load_local(faiss_l_path, self.embeddings, allow_dangerous_deserialization=True)
            return db_chroma_small, db_chroma_large, db_faiss_small, db_faiss_large
        else:
            documents = self.load_documents()
            chunks_small = self.chunk_documents(documents, chunk_size=200, chunk_overlap=20)
            chunks_large = self.chunk_documents(documents, chunk_size=1000, chunk_overlap=100)

            db_chroma_small = Chroma.from_documents(chunks_small, self.embeddings, persist_directory=chroma_s_path)
            db_chroma_large = Chroma.from_documents(chunks_large, self.embeddings, persist_directory=chroma_l_path)
            db_faiss_small = FAISS.from_documents(chunks_small, self.embeddings)
            db_faiss_large = FAISS.from_documents(chunks_large, self.embeddings)
            
            os.makedirs(self.FAISS_DIR, exist_ok=True)
            db_faiss_small.save_local(faiss_s_path)
            db_faiss_large.save_local(faiss_l_path)
            return db_chroma_small, db_chroma_large, db_faiss_small, db_faiss_large

    def query_hybrid_config(self, db_object, db_name, question, allowed_files, k_value=4, selected_author="All Authors", min_year=2020):
        """Executes a hybrid search combining SQL metadata filtering and Vector indices"""
        
        start_time = time.time()
        
        if selected_author == "All Authors" and min_year == 2020:
            retrieved_docs = db_object.similarity_search(question, k=k_value)
            
        else:
            # --- HIBRIDNI MOD (Filteri su aktivni) ---
            if not allowed_files:
                return 0.0, 0.0, "The applied SQL filter criteria does not match any documents in the database. Please adjust your Author or Year filters.", []
            
            allowed_paths = [os.path.join(self.DATA_DIR, f) for f in allowed_files]
            
            if db_name == "ChromaDB":
                chroma_filter = {"source": {"$in": allowed_paths}}
                retrieved_docs = db_object.similarity_search(question, k=k_value, filter=chroma_filter)
            else:
                # FAISS post-filtering
                raw_docs = db_object.similarity_search(question, k=k_value * 3)
                retrieved_docs = [d for d in raw_docs if d.metadata.get('source') in allowed_paths][:k_value]
            
        retrieval_time = time.time() - start_time
        
        if not retrieved_docs:
            return retrieval_time, 0.0, "No relevant text chunks found within the filtered documents for this question.", []
            
        # Slanje konteksta lokalnom LLM-u
        context = "\n\n".join([doc.page_content for doc in retrieved_docs])
        prompt = f"""Answer the question exclusively using the following context. If there is no answer, say 'I don't know'.
        CONTEXT: {context}
        QUESTION: {question}"""
        
        start_time = time.time()
        response = ollama.Client(host=self.OLLAMA_URL).generate(model=self.MODEL_NAME, prompt=prompt)
        llm_time = time.time() - start_time
        
        return retrieval_time, llm_time, response['response'], retrieved_docs