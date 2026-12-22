# Employee Progress RAG

A RAG assistant that helps team leads check ticket progress by asking
questions in simple English, for example: "How is Haris Rizvi doing?"

## Features
- Chat page to ask about an employee, a department or the whole company
- Dashboard with done, remaining and overdue ticket numbers
- Follow-up questions such as "how many are overdue for her?"
- Handles small spelling mistakes in names
- Safety checks against prompt injection and requests for personal data
- Shows the raw data if the AI model call fails

## How It Works
1. Ticket data is read from a JSON file.
2. One document is made per employee summary and one per ticket.
3. Documents are embedded with `BAAI/bge-small-en-v1.5` and stored in ChromaDB.
4. The retriever filters by name, department or status, and uses vector search for other questions.
5. The language model writes the answer using only the retrieved data.

## Tech Stack
Python, LangChain, ChromaDB, Hugging Face embeddings, OpenAI (`gpt-4o-mini`), FastAPI, Streamlit

## Project Files
| File | Purpose |
|---|---|
| `rag_app_langchain.py` | Main RAG logic (OpenAI) |
| `rag_app_langchain_openrouter.py` | Command-line version using OpenRouter |
| `api.py` | FastAPI backend |
| `streamlit_app.py` | Web interface |
| `Data/employee_tickets_data.json` | Sample ticket data |

## Setup
```bash
git clone https://github.com/YOUR-USERNAME/employee-productivity-rag.git
cd employee-productivity-rag
pip install -r requirements.txt
```

Create a `.env` file:
```
OPENAI_API_KEY=your_openai_key
HF_TOKEN=your_huggingface_token
```

## Run
Terminal 1:
```bash
uvicorn api:app --port 8000
```
Terminal 2:
```bash
streamlit run streamlit_app.py
```

Command line only:
```bash
python rag_app_langchain.py
```

For the OpenRouter version, add `OPENROUTER_API_KEY` to `.env` and run
`python rag_app_langchain_openrouter.py`.

## Example Questions
- How is Haris Rizvi doing?
- Remaining tickets of Sana Malik
- Which Marketing employees have overdue tickets?
- Compare Engineering, Marketing and HR overall

## Note
All data in this project is synthetic (made up) and used for demonstration.

## Author
Hina
