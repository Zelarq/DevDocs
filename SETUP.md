# DevDocs Setup Guide

## Prerequisites

- Windows 11
- Python 3.11 (created in `D:\collage\DevDoc\.venv`)
- [Ollama](https://ollama.com/) installed and running on `http://localhost:11434`

## 1. Create / Activate Python 3.11 Environment

```powershell
conda activate D:\collage\DevDoc\.venv
```

## 2. Install Dependencies

```powershell
pip install -r requirements.txt
```

## 3. Pull Local Ollama Models

```powershell
ollama pull qwen3:1.7b
ollama pull nomic-embed-text
```

## 4. Configure Environment Variables

Copy `.env.example` to `.env` (already created for local defaults):

```powershell
Copy-Item .env.example .env
```

## 5. Verify Milestone 1 Infrastructure

Run the end-to-end verification script:

```powershell
D:\collage\DevDoc\.venv\python.exe -m backend.llm_test
```

Run the automated test suite:

```powershell
D:\collage\DevDoc\.venv\Scripts\pytest.exe -v
```

## 6. Run the FastAPI Backend & Streamlit UI

Start the FastAPI backend:

```powershell
D:\collage\DevDoc\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, start the Streamlit frontend:

```powershell
D:\collage\DevDoc\.venv\Scripts\streamlit.exe run frontend/app.py
```
