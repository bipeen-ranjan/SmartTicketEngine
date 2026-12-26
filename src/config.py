import os
from pathlib import Path
from dotenv import load_dotenv

# Load variables from the root .env file into os.environ
load_dotenv()

# Base directories (resolved automatically regardless of where you run the app)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Ensure the data/ folder always exists
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Storage & vector index file paths
FAISS_INDEX_FILE = DATA_DIR / "ticket_index.faiss"
METADATA_FILE = DATA_DIR / "ticket_metadata.json"
HISTORY_FILE = DATA_DIR / "conversation_history.json"

# Embedding & Vector Search settings
EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_DIM = 384          # Output vector size of all-MiniLM-L6-v2
BATCH_SIZE = 512         # How many tickets to encode per batch

# LLM (Ollama) settings
DEFAULT_LLM_MODEL = os.getenv("DEFAULT_LLM_MODEL", "llama3.2:latest")

# App & Integrations
APP_NAME = "Smart Ticket Engine"
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL", "").strip()
ADMIN_APP_URL = os.getenv("ADMIN_APP_URL", "http://localhost:8502").rstrip("/")
ADMIN_NAME = os.getenv("ADMIN_NAME", "Admin")