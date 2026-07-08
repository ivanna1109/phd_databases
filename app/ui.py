import os
import streamlit as st
from rag import RAGPipeline

class RAGStreamlitUI:
    def __init__(self):
        st.set_page_config(layout="wide", page_title="Hybrid RAG DBMS Dashboard")
        self.pipeline = RAGPipeline()
        
    @st.cache_resource
    def cached_db_init(_self):
        return _self.pipeline.initialize_databases()

    def render(self):
        st.title("🔬 Hybrid DBMS: Relational (SQL) + Vector (NoSQL) RAG")
        st.markdown("Theoretical Database Integration: **SQLite (Metadata)** + **ChromaDB / FAISS (Vector)**")

        db_c_s, db_c_l, db_f_s, db_f_l = self.cached_db_init()

        # Sidebar controls - SQL and Vector filters combined
        st.sidebar.header("SQL Relational Filters")
        sql_authors, sql_years = self.pipeline.get_sql_filters()
        
        selected_author = st.sidebar.selectbox("Filter by Author (SQL):", ["All Authors"] + sql_authors)
        min_year = st.sidebar.slider("Minimum Publication Year (SQL):", int(sql_years[0]), int(sql_years[1]), int(sql_years[0]))

        st.sidebar.header("Vector Settings")
        chunk_selection = st.sidebar.radio("Chunk Size:", ["Small (200)", "Large (1000)"])
        k_param = st.sidebar.slider("Number of Documents (K):", min_value=1, max_value=6, value=4)

        if chunk_selection == "Small (200)":
            active_chroma, active_faiss = db_c_s, db_f_s
        else:
            active_chroma, active_faiss = db_c_l, db_f_l

        # Question input
        user_question = st.text_input("Ask a question:")

        if user_question:
            with st.spinner("Executing hybrid query (SQL pre-filtering + Vector search)..."):
                # STEP 1: Query SQL database for metadata
                allowed_files = self.pipeline.query_sql_metadata(selected_author, min_year)
                
                st.sidebar.info(f"SQL filter allowed files: {allowed_files}")
                
                # STEP 2: Vector search restricted to allowed files
                c_ret, c_gen, c_ans, c_docs = self.pipeline.query_hybrid_config(
                    active_chroma, "ChromaDB", user_question, allowed_files, k_param, selected_author, min_year
                )
                f_ret, f_gen, f_ans, f_docs = self.pipeline.query_hybrid_config(
                    active_faiss, "FAISS", user_question, allowed_files, k_param, selected_author, min_year
                )
            # Display results side-by-side
            col1, col2 = st.columns(2)

            with col1:
                st.header("ChromaDB (Hybrid Mode)")
                m1, m2 = st.columns(2)
                m1.metric("SQL + DB Retrieval", f"{c_ret:.4f} s")
                m2.metric("LLM Gen Time", f"{c_gen:.2f} s")
                st.info(c_ans)
                
                st.subheader("Referenced Text Segments (Chunks):")
                for idx, doc in enumerate(c_docs):
                    with st.expander(f"Chunk {idx+1} (File: {os.path.basename(doc.metadata.get('source',''))})"):
                        st.write(doc.page_content)

            with col2:
                st.header("FAISS (Hybrid Mode)")
                m3, m4 = st.columns(2)
                m3.metric("SQL + DB Retrieval", f"{f_ret:.4f} s")
                m4.metric("LLM Gen Time", f"{f_gen:.2f} s")
                st.success(f_ans)
                
                st.subheader("Referenced Text Segments (Chunks):")
                for idx, doc in enumerate(f_docs):
                    with st.expander(f"Chunk {idx+1} (File: {os.path.basename(doc.metadata.get('source',''))})"):
                        st.write(doc.page_content)

if __name__ == "__main__":
    app = RAGStreamlitUI()
    app.render()