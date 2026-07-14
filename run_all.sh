#!/bin/bash
set -e

echo "========================================================"
echo "Starting automated RAG evaluation pipeline..."
echo "========================================================"

echo "[1/4] Restarting Docker containers..."
docker-compose up -d

echo "[2/4] Verifying Python package installation..."
if ! docker exec python_rag_app pip show langchain_community > /dev/null 2>&1; then
    echo "Packages not found. Installing from requirements.txt (this happens only once)..."
    echo "--------------------------------------------------------"
    docker exec python_rag_app pip install --no-cache-dir -r /app/requirements.txt
    echo "--------------------------------------------------------"
    echo "All required libraries are successfully installed!"
else
    echo "Packages are already installed. Skipping pip install to save time!"
fi

echo "[3/4] Checking Ollama service health status..."
until [ "$(docker inspect -f '{{.State.Running}}' ollama_service)" == "true" ]; do
    echo "   ...Ollama container is starting, waiting for 3 seconds..."
    sleep 3
done
echo "Ollama container is running!"
echo "Giving Ollama internal process 10 seconds to fully boot up..."
sleep 10

echo "[4/4] Verifying models inside the Ollama container..."
docker exec ollama_service ollama pull llama3.2:1b
docker exec ollama_service ollama pull nomic-embed-text
echo "Models are verified and ready!"

echo "Brief pause to stabilize the environment..."
sleep 5

echo "========================================================"
echo "Starting Streamlit RAG Benchmarking Dashboard..."
echo "========================================================"
docker exec -it python_rag_app streamlit run ui.py --server.address=0.0.0.0

echo "RAG evaluation experiment completed successfully!"
