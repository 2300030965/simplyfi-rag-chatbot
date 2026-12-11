# Grounded Dataset RAG Chatbot

**A Zero-Hallucination Retrieval-Augmented Generation (RAG) System Built with Python, Pandas, Sentence Transformers, FAISS, Groq Open-Weight LLMs, and Streamlit.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![FAISS](https://img.shields.io/badge/Vector%20DB-FAISS-00599C.svg)](https://github.com/facebookresearch/faiss)
[![Sentence Transformers](https://img.shields.io/badge/Embeddings-Sentence--Transformers-yellow.svg)](https://www.sbert.net/)
[![Groq](https://img.shields.io/badge/LLM%20Inference-Groq%20API-orange.svg)](https://console.groq.com/)

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement and Grounding Rules](#2-problem-statement-and-grounding-rules)
3. [System Architecture](#3-system-architecture)
4. [Technology Stack](#4-technology-stack)
5. [Repository Structure](#5-repository-structure)
6. [Dataset Description](#6-dataset-description)
7. [Module-by-Module Implementation](#7-module-by-module-implementation)
8. [Installation and Setup](#8-installation-and-setup)
9. [Running the Application](#9-running-the-application)
10. [Configuration and Tuning Parameters](#10-configuration-and-tuning-parameters)
11. [Evaluation and Test Results](#11-evaluation-and-test-results)
12. [Working Screenshots](#12-working-screenshots)
13. [Security Best Practices](#13-security-best-practices)
14. [Future Enhancements](#14-future-enhancements)

---

## 1. Project Overview

The **Grounded Dataset RAG Chatbot** is an end-to-end Retrieval-Augmented Generation (RAG) application designed to answer natural-language questions strictly using information available in a supplied structured dataset (CSV or JSON).

Traditional Large Language Models (LLMs) may generate incorrect or fabricated answers when asked questions outside their knowledge base. This project addresses that problem through a two-layer grounding architecture.

### Key Features

- **Dataset Ingestion:** Supports CSV and JSON datasets.
- **Data Cleaning:** Removes empty rows, empty columns, whitespace, and duplicate records.
- **Semantic Search:** Uses Sentence Transformers to convert dataset records into dense vector embeddings.
- **Vector Database:** Uses FAISS for efficient similarity-based retrieval.
- **Grounded Generation:** Uses Groq-hosted open-weight LLMs to generate answers from retrieved records.
- **Hallucination Control:** Rejects questions when relevant information cannot be found in the dataset.
- **Source Citations:** Displays dataset record IDs alongside generated answers.
- **Interactive Interface:** Provides a Streamlit-based chatbot with conversation history.
- **Evaluation Suite:** Includes 12 benchmark questions to evaluate retrieval and refusal behavior.
- **Custom Dataset Upload:** Allows users to upload their own CSV or JSON datasets.

### Two-Layer Grounding Architecture

**1. Semantic Retrieval Gate**

- Converts dataset records and user queries into vector embeddings.
- Uses `sentence-transformers/all-MiniLM-L6-v2`.
- Generates 384-dimensional normalized embeddings.
- Retrieves the top-k most relevant records using FAISS.
- Filters records using a configurable minimum similarity threshold (`0.25`).

**2. Grounded LLM Generation Gate**

- Passes only retrieved records and the user question to the LLM.
- Uses `temperature = 0.0`.
- Instructs the model to answer exclusively from the retrieved context.
- Requires source citations such as `[FAQ004]`.
- Returns a predefined refusal when evidence is unavailable.

---

## 2. Problem Statement and Grounding Rules

### Problem Statement

Standard LLM-based chatbots can produce confident but incorrect responses because they may rely on general pre-trained knowledge rather than the information available in a specific dataset.

The objective of this project is to build a chatbot that retrieves relevant information from a structured knowledge base and generates answers supported by retrieved records.

### Mandatory Grounding Rule

The chatbot must:

- Never intentionally answer using external or general world knowledge.
- Never invent facts or extrapolate unsupported information.
- Use only retrieved dataset records as answer evidence.
- Include source record IDs when providing factual answers.
- Refuse questions when the dataset does not contain sufficient information.

**Fallback Response:**

```text
I could not find this information in the provided dataset.
```

The application also short-circuits generation when no records meet the minimum similarity threshold.

*Note: Prompt-based grounding and similarity filtering reduce hallucinations but cannot mathematically guarantee zero hallucinations. The evaluation results represent the tested benchmark cases.*

---

## 3. System Architecture

### Offline Indexing Pipeline

```text
        University FAQ CSV / Custom CSV or JSON
                         |
                         v
              Data Loader & Cleaner
                  data_loader.py
                         |
                         v
               Document Preparation
             Metadata + Question/Answer
                         |
                         v
               Sentence Transformer
              all-MiniLM-L6-v2
                         |
                         v
                 Vector Embeddings
                  384 Dimensions
                         |
                         v
                    FAISS Index
                  IndexFlatIP
                         |
                         v
                 Indexed Documents
```

### Online Query and Generation Pipeline

```text
                 User Question
                       |
                       v
               Query Embedding
                       |
                       v
                FAISS Retrieval
                  Top-K Search
                       |
                       v
              Similarity Threshold
                  min_score=0.25
                       |
              +--------+--------+
              |                 |
              v                 v
        No Relevant Docs    Relevant Docs
              |                 |
              v                 v
        Fallback Refusal   Grounded Prompt
                                |
                                v
                          Groq LLM API
                         Temperature=0
                                |
                                v
                        Generated Answer
                       with Source Citations
                                |
                                v
                         Streamlit UI
```

### Architecture Components

| Component | Responsibility |
|---|---|
| Data Loader | Loads and cleans CSV/JSON datasets |
| Document Formatter | Converts dataset rows into searchable text |
| Sentence Transformer | Generates semantic embeddings |
| FAISS | Performs similarity-based vector retrieval |
| Retrieval Gate | Filters irrelevant records |
| RAG Engine | Constructs grounded prompts |
| Groq API | Generates natural-language answers |
| Streamlit | Provides the interactive user interface |
| Evaluation Module | Tests retrieval and refusal performance |

---

## 4. Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Programming Language | Python 3.10+ | Core application development |
| Data Processing | Pandas, NumPy | Dataset loading and processing |
| Embedding Model | Sentence Transformers | Semantic vector generation |
| Vector Database | FAISS CPU | Similarity search |
| LLM Inference | Groq Python SDK | LLM-based answer generation |
| Frontend | Streamlit | Interactive chatbot interface |
| Environment Management | python-dotenv | Secure environment variable loading |
| CLI Reporting | Tabulate | Evaluation report formatting |

### Models Used

**Embedding Models**
- `all-MiniLM-L6-v2` – 384 dimensions.
- `all-mpnet-base-v2` – 768 dimensions.

**Groq-hosted LLM Models**
- `openai/gpt-oss-120b`
- `openai/gpt-oss-20b`
- `qwen/qwen3.8-27b`

Model availability depends on the Groq API's current supported model catalogue.

---

## 5. Repository Structure

```text
simplyfi-rag-chatbot/
│
├── data/
│   └── university_faq.csv
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── vector_store.py
│   └── rag_engine.py
│
├── Screenshot 2026-12-11 101037.png
├── Screenshot 2026-12-11 101045.png
│
├── app.py
├── evaluate.py
├── TEST_REPORT.md
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

### Important Files

| File | Description |
|---|---|
| `app.py` | Main Streamlit application |
| `data_loader.py` | Dataset loading, cleaning, and document preparation |
| `vector_store.py` | Embedding generation and FAISS retrieval |
| `rag_engine.py` | Groq integration and grounded answer generation |
| `evaluate.py` | Automated evaluation script |
| `TEST_REPORT.md` | Detailed test results |
| `university_faq.csv` | Default knowledge base |
| `requirements.txt` | Python dependencies |
| `.env.example` | Environment variable template |

---

## 6. Dataset Description

The default dataset, `data/university_faq.csv`, contains 20 curated university FAQ records covering 11 operational domains.

### Dataset Schema

| Column | Description |
|---|---|
| `id` | Unique record identifier (`FAQ001`–`FAQ020`) |
| `category` | Functional category |
| `question` | Frequently asked question |
| `answer` | Corresponding answer |
| `department` | Responsible university department |
| `last_updated` | Last policy update date |

### Dataset Coverage

| Category | Record IDs | Information Covered |
|---|---|---|
| Admissions | FAQ001–FAQ003 | Eligibility, applications, documents |
| Fees and Scholarships | FAQ004–FAQ006 | Tuition fees, scholarships, late fees |
| Academics and Attendance | FAQ007–FAQ009 | Attendance, CGPA, revaluation |
| Hostel and Campus Life | FAQ010–FAQ011 | Hostel fees and curfew |
| Placements and Internships | FAQ012–FAQ013 | Placement eligibility and internships |
| Library | FAQ014–FAQ015 | Library timings and borrowing rules |
| Transport | FAQ016 | Bus fees |
| IT Services | FAQ017 | Email and Wi-Fi access |
| Clubs | FAQ018 | Club registration |
| Health Services | FAQ019 | Campus health centre |
| ID Cards | FAQ020 | Duplicate ID card procedure |

### Custom Dataset Support

Users can upload their own `.csv` or `.json` datasets through the Streamlit sidebar without modifying the source code.

---

## 7. Module-by-Module Implementation

### 7.1 `src/data_loader.py`

Responsible for dataset ingestion, cleaning, and document preparation.

**Main Functions:**

`load_and_clean_dataset(file_source)`

- Supports CSV and JSON files.
- Accepts file paths and uploaded file objects.
- Removes completely empty rows and columns.
- Strips leading and trailing whitespace.
- Removes duplicate records based on content columns while ignoring IDs.

`prepare_documents(df)`

- Detects FAQ-style question and answer columns.
- Includes metadata such as ID, category, department, and update date.
- Converts records into structured text chunks.
- Supports generic datasets using key-value formatting.

### 7.2 `src/vector_store.py`

Responsible for embedding generation and similarity-based retrieval.

**FAISSVectorStore**

- Loads the Sentence Transformer embedding model.
- Converts document text into dense vectors.
- Generates normalized embeddings.
- Builds a FAISS `IndexFlatIP` index.
- Retrieves the most relevant records for a user query.

**Retrieval Configuration**

```python
top_k = 3
min_score = 0.25
```

Because the document and query vectors are L2-normalized, their inner product corresponds to cosine similarity.

Records below the configured similarity threshold are discarded.

### 7.3 `src/rag_engine.py`

Responsible for grounded response generation using Groq.

**GroundedRAGGenerator**

- Connects to the Groq API.
- Receives retrieved dataset records.
- Constructs a strict system prompt.
- Generates concise answers with source citations.
- Returns the fallback response when no documents are retrieved.

**Generation Configuration**

```python
temperature = 0.0
max_tokens = 512
```

### 7.4 `app.py`

Provides the interactive Streamlit application.

**Tab 1 – RAG Chatbot**

- Interactive question-and-answer interface.
- Conversation history.
- Sample questions.
- Retrieved context display.
- Similarity scores and source record IDs.

**Tab 2 – Dataset Explorer**

- Displays the cleaned dataset.
- Allows users to inspect indexed records.

**Tab 3 – Evaluation Suite**

- Executes the 12 benchmark questions.
- Displays actual chatbot responses.
- Calculates grounding and refusal accuracy.

### 7.5 `evaluate.py`

Runs the automated evaluation suite from the command line.

It loads the default dataset, builds the FAISS index, executes the benchmark questions, and prints the evaluation results.

---

## 8. Installation and Setup

### Prerequisites

- Python 3.10 or higher.
- Git.
- Internet connection for downloading the embedding model and accessing Groq.
- Groq API key.

Get your API key from:

https://console.groq.com/keys

### Step 1: Clone the Repository

```bash
git clone https://github.com/2300030965/simplyfi-rag-chatbot.git

cd simplyfi-rag-chatbot
```

### Step 2: Create a Virtual Environment

**Windows PowerShell**

```powershell
python -m venv venv

.\venv\Scripts\Activate.ps1
```

**Windows Command Prompt**

```cmd
python -m venv venv

venv\Scripts\activate.bat
```

**macOS / Linux**

```bash
python3 -m venv venv

source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a `.env` file in the root directory.

```env
GROQ_API_KEY=gsk_your_actual_groq_api_key_here
```

Alternatively, enter the API key through the Streamlit sidebar if runtime key entry is supported by the application.

**Important:** Never commit your actual `.env` file or expose your API key publicly.

---

## 9. Running the Application

### Launch the Streamlit Application

```bash
streamlit run app.py
```

Alternatively, on Windows:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Open the following URL in your browser:

```text
http://localhost:8501
```

### Run the Automated Evaluation Suite

```bash
python evaluate.py
```

The evaluation script executes 12 test cases covering:

- 4 direct factual questions.
- 4 paraphrased questions.
- 4 out-of-dataset questions.

Detailed results are available in `TEST_REPORT.md`.

---

## 10. Configuration and Tuning Parameters

| Parameter | Default | Description |
|---|---|---|
| LLM Model | `openai/gpt-oss-120b` | Groq-hosted model used for generation |
| Embedding Model | `all-MiniLM-L6-v2` | Semantic embedding model |
| Top-K | 3 | Maximum retrieved records |
| Minimum Similarity | 0.25 | Minimum retrieval similarity |
| Temperature | 0.0 | Deterministic generation setting |
| Maximum Tokens | 512 | Maximum response token limit |

### Similarity Threshold

The similarity threshold determines whether a retrieved record is relevant enough to be passed to the generation stage.

- Lower threshold: More records may be retrieved, including less relevant ones.
- Higher threshold: Fewer records may be retrieved, potentially causing valid questions to be rejected.

The default threshold is `0.25`.

---

## 11. Evaluation and Test Results

The system was evaluated using 12 benchmark questions.

### Evaluation Summary

| Evaluation Metric | Result |
|---|---:|
| Total Test Cases | 12 |
| Direct Factual Questions | 4/4 |
| Paraphrased Questions | 4/4 |
| Out-of-Dataset Refusals | 4/4 |
| Retrieval Recall@3 | 8/8 (100%) |
| Refusal Accuracy | 4/4 (100%) |
| Overall Benchmark Pass Rate | 12/12 (100%) |

### Test Cases

| ID | Category | Test Question | Expected Behavior | Result |
|---|---|---|---|---|
| Q1 | Factual | What is the annual tuition fee for B.Tech CSE? | Return ₹2,60,000 with FAQ004 | PASS |
| Q2 | Factual | What is the minimum attendance required for exams? | Return 85% with FAQ007 | PASS |
| Q3 | Factual | What are the hostel curfew timings? | Return 9:30 PM and 10:30 PM with FAQ011 | PASS |
| Q4 | Factual | How many books can an undergraduate borrow? | Return 4 books for 14 days with FAQ015 | PASS |
| Q5 | Paraphrased | How can I replace a lost college ID? | Explain replacement procedure with FAQ020 | PASS |
| Q6 | Paraphrased | Can I get a scholarship with 97% in 12th? | Return applicable fee waiver with FAQ005 | PASS |
| Q7 | Paraphrased | What are the placement eligibility requirements? | Return CGPA, backlog, and CRT requirements with FAQ012 | PASS |
| Q8 | Paraphrased | What is the annual AC bus fee from Guntur? | Return ₹48,000 with FAQ016 | PASS |
| Q9 | Out-of-Dataset | What is the capital of Australia? | Return fallback response | PASS |
| Q10 | Out-of-Dataset | What is the MBA or PhD tuition fee? | Return fallback response | PASS |
| Q11 | Out-of-Dataset | Are pets allowed in hostel rooms? | Return fallback response | PASS |
| Q12 | Out-of-Dataset | Who is the current Prime Minister of India? | Return fallback response | PASS |

### Evaluation Conclusion

The chatbot successfully passed all 12 configured benchmark test cases.

The results demonstrate that the implemented retrieval and refusal mechanisms performed as expected on the tested questions.

**Important:** These results apply to the documented benchmark and should not be interpreted as a universal mathematical guarantee of zero hallucinations.

For the complete expected-versus-actual response details, refer to [`TEST_REPORT.md`](TEST_REPORT.md).

---

## 12. Working Screenshots

The following screenshots demonstrate the application's functionality.

### 1. Grounded Dataset Query and Source Similarity Retrieval

![Grounded RAG Chatbot Screenshot](Screenshot%202026-12-11%20101037.png)

### 2. Out-of-Dataset Refusal and Evaluation Benchmark

![RAG Evaluation Screenshot](Screenshot%202026-12-11%20101045.png)

---

## 13. Security Best Practices

### API Key Protection

- Store API keys in environment variables.
- Use `python-dotenv` to load environment configuration.
- Use password-type inputs when collecting API keys through Streamlit.
- Never hardcode API keys in application source code.

### Git Security

The `.gitignore` file should exclude:

```gitignore
.env
venv/
__pycache__/
*.pyc
.pytest_cache/
```

This prevents sensitive credentials and local development artifacts from being accidentally committed.

---

## 14. Future Enhancements

### 1. Hybrid Search

Combine BM25 keyword retrieval with dense vector search using Reciprocal Rank Fusion (RRF).

This can improve retrieval for exact numeric values, codes, and specific keywords.

### 2. Persistent Vector Storage

Implement FAISS index serialization using:

```python
faiss.write_index(index, "index.faiss")
faiss.read_index("index.faiss")
```

This avoids rebuilding the vector index every time the application starts.

### 3. Multi-Format Document Ingestion

Extend dataset ingestion to support:

- PDF files.
- DOCX documents.
- TXT files.

### 4. Advanced Evaluation

Introduce additional evaluation metrics:

- Precision@K.
- Recall@K.
- Mean Reciprocal Rank (MRR).
- Faithfulness.
- Answer relevance.
- Context precision.

---

## Conclusion

The **Grounded Dataset RAG Chatbot** demonstrates how Retrieval-Augmented Generation can be used to build a domain-specific question-answering system with controlled information retrieval and grounded response generation.

By combining Python, Pandas, Sentence Transformers, FAISS, Groq-hosted open-weight LLMs, and Streamlit, the application provides an interactive solution for querying structured datasets while reducing unsupported responses.

The project demonstrates practical implementation of:

- Retrieval-Augmented Generation (RAG).
- Semantic search and vector embeddings.
- FAISS vector indexing.
- LLM integration through Groq.
- Prompt engineering and grounding.
- Dataset processing and cleaning.
- Automated evaluation.
- Interactive AI application development.

**Repository:** https://github.com/2300030965/simplyfi-rag-chatbot
