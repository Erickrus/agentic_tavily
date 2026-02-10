#!/bin/bash
# Run the Agentic Search API server

source bin/activate

echo "Starting Agentic Search API..."
echo "API will be available at http://localhost:8000"
echo "Docs available at http://localhost:8000/docs"
echo ""

uvicorn api:app --host 0.0.0.0 --port 8000 --reload
