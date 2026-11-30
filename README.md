# 📚 GenAI Rulebook Chatbot

A RAG-based AI chatbot built with **Python, Streamlit, Google Gemini API, and ChromaDB**. Upload a PDF rulebook, handbook, or policy document and ask questions to receive context-aware answers with relevant page references.

## ✨ Features

- Upload and process PDF documents.
- Extract text while preserving page numbers.
- Split documents into overlapping text chunks.
- Generate embeddings using Sentence Transformers.
- Store and retrieve relevant content using ChromaDB.
- Answer questions using Google Gemini API.
- Provide answers grounded in uploaded documents.
- Display source references with page numbers.
- Support follow-up questions with conversation history.
- Handle API errors and invalid PDF files gracefully.

## 🛠️ Tech Stack

- **Python** – Backend development
- **Streamlit** – Interactive user interface
- **Google Gemini API** – AI-powered responses
- **PyPDF** – PDF text extraction
- **Sentence Transformers** – Text embeddings
- **ChromaDB** – Vector database
- **google-genai** – Gemini API integration

## ⚙️ Setup

### 1. Clone the Repository

```bash
git clone https://github.com/pallavibhandari07/rulebook-chatbot.git
cd genai-rulebook-chatbot
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Gemini API

Get your API key from [Google AI Studio](https://aistudio.google.com/apikey).

Create a `.env` file:

```bash
cp .env.example .env
```

Add your credentials:

```env
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=gemini-3.8-flash
```

Never upload your `.env` file or expose your API key.

## ▶️ Run the Application

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser, upload a PDF, and start asking questions.

## 🔍 RAG Workflow

**PDF Upload → Text Extraction → Chunking → Embeddings → ChromaDB → Semantic Retrieval → Gemini API → Answer with Sources**

## 👩‍💻 Author

**Pallavi Bhandari**

B.Tech – Computer Science and Engineering (AI/ML)

[GitHub](https://github.com/pallavibhandari07)