# 🎫 AI-Powered Knowledge Engine for Smart Support & Ticket Resolution

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![FAISS](https://img.shields.io/badge/Search-FAISS-0467DF)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20llama3.2-000000?logo=ollama&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-success)

A support ticket assistant built on **Retrieval-Augmented Generation (RAG)**. It finds similar past tickets and uses a **local LLM** to suggest a priority, category and reply.

**[🚀 Live demo](https://smart-ticket-engine.streamlit.app/)** · **[▶ Demo video](./Video_Of_Project.mp4)**

> **Online demo limits:** you can upload a CSV, build the index, find similar tickets, and use the Admin Portal and analytics. AI-generated priority, category and replies need Ollama, which the hosted app can't reach, so it shows a generic fallback reply. Run the project locally for the full experience. Uploaded data and ticket history may be lost when the app restarts.

## ✨ Features

- 🔍 **Semantic search** over past tickets with `all-MiniLM-L6-v2` and FAISS
- 🤖 **Local analysis** with Ollama: priority, category and suggested reply, with no paid LLM API
- 🧠 **Text processing:** language detection, sentiment scoring and topic tagging
- 🧩 **Knowledge gaps:** an admin adds a verified answer, which is reused for tickets with matching topics
- 🔔 **Slack alerts** (optional) for high-priority, negative or knowledge-gap tickets, with links to the Admin Portal
- 🔐 **Admin Portal** with login, ticket status management and analytics charts

## 🔄 How It Works

```mermaid
flowchart TD
    A[New ticket] --> B[Language, sentiment and topics]
    B --> C[Search similar tickets in FAISS]
    K[(Admin gap fills)] --> D
    C --> D[Ollama llama3.2]
    D --> E[Priority, category and reply]
    E --> F[Ticket history]
    E --> G[Slack alert]
    F --> H[Admin Portal]
```

## 🧰 Tech Stack

| Area | Tools |
| :--- | :--- |
| Interface | Streamlit |
| Embeddings and search | Sentence Transformers, FAISS |
| LLM | Ollama (`llama3.2`) |
| NLP | TextBlob, langdetect |
| Data and charts | pandas, NumPy, Matplotlib, Seaborn |
| Integration | Slack Incoming Webhooks |

## 🚀 Getting Started

You need **Python 3.10+** and [Ollama](https://ollama.com/).

```bash
git clone https://github.com/bipeen-ranjan/SmartTicketEngine.git
cd SmartTicketEngine
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
ollama pull llama3.2
```

Copy `.env.example` to `.env`:

```env
ADMIN_USERNAME=admin
ADMIN_PASSWORD=your_strong_password
SLACK_WEBHOOK_URL=             # optional
ADMIN_APP_URL=http://localhost:8501/Admin_Portal   # used by Slack links
```

Make sure Ollama is running (`ollama serve` if it isn't), then start the app:

```bash
streamlit run app.py
```

Open `http://localhost:8501`.

## 📚 Build the Knowledge Base

The ticket dataset isn't included in this repository. Use your own copy of `dataset-tickets-multi-lang-4-20k.csv` or a CSV with the same columns.

1. In the sidebar, set the cleaning language filter to `en`.
2. Upload the CSV.
3. Click **Clean & Build FAISS Index**.

With that dataset, about 20,000 rows produce 11,919 indexed English tickets.

## 🧪 Try It

- **Subject:** `Project crashes on startup after latest update`
- **Description:** `Since this morning's update, the app freezes and crashes when I open my workspace. I have a deadline in two hours.`

You get similar past tickets, a suggested priority and category, and a draft reply. Review the draft before sending it.

## 📁 Project Structure

```text
SmartTicketEngine/
├── app.py                  # Agent portal
├── pages/Admin_Portal.py   # Admin portal and analytics
├── src/
│   ├── config.py           # Settings and paths
│   ├── llm_client.py       # Ollama API
│   ├── nlp_utils.py        # Language, sentiment, topics
│   ├── rag_engine.py       # Cleaning, indexing, search
│   ├── slack_notifier.py   # Slack alerts
│   └── storage.py          # History and gap fills
├── .env.example
└── requirements.txt
```

## 🛠️ Troubleshooting

| Issue | Fix |
| :--- | :--- |
| Ollama connection error or timeout | Check that Ollama is running and `ollama list` shows `llama3.2`. Raise the timeout slider on slow machines. |
| Admin login fails | Check the values in `.env`, then restart the app. |
| No tickets in Admin Portal | Analyze a ticket in the agent portal first. |
| Slow replies | CPU inference can take 30–60 seconds. Use a smaller model or a GPU. |

## 📄 License

[MIT](./LICENSE)

## 👤 Author

**Bipeen Raj** · [GitHub](https://github.com/bipeen-ranjan) · [LinkedIn](https://www.linkedin.com/in/bipeen-raj/)