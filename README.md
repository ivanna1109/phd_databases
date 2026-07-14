# PhD Studies - Subject: Databases
## Topic: Integration of relational and vector database management systems in advanced RAG architectures

## Overview

This repository documents the design, implementation, and experimental evaluation of a **Hybrid Retrieval-Augmented Generation (RAG)** architecture. 
The system is engineered to run entirely in a local environment with constrained hardware resources, ensuring absolute data privacy and autonomy by avoiding external API dependencies.

The primary goal was to evaluate the synergy between relational metadata filtering (SQLite) and high-dimensional vector search engines (ChromaDB and FAISS), 
in line with the thesis of integrating relational and vector database management systems. The pipeline utilizes the **`nomic-embed-text`** model for generating 
dense vector embeddings and **`llama3.2:1b`** as the local generator, analyzing key trade-offs in document chunking, search latency, database scalability, and model coherence.

---

## Setup and Quick Start

Follow these steps to build, configure, and launch the hybrid RAG system.

### Prerequisites

Ensure you have the following installed on your local machine:
* **Docker** & **Docker Compose**
* **Bash** (for running the automation script)

### Installation & Execution

The easiest way to pull the models, initialize the databases, and boot up the system is using the provided orchestrator script. 

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/ivanna1109/phd_databases.git](https://github.com/ivanna1109/phd_databases.git)
   cd phd_databases
2. **Make the orchestrator script executable:**      
   ```bash
   chmod +x run_all.sh
   ```
3. **Run the entire pipeline:**
   ```bash
   ./run_all.sh
