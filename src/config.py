import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

MAX_HISTORY_TURNS = 6
MAX_REQUEST_BYTES = 65536
MAX_PENDING_EVALUATIONS = int(os.getenv("MAX_PENDING_EVALUATIONS", "3"))
DATASET_UPDATE_TIMEZONE = os.getenv("DATASET_UPDATE_TIMEZONE", "Asia/Kolkata")
ENABLE_DATASET_UPDATES = os.getenv("ENABLE_DATASET_UPDATES", "true").lower() in {"1", "true", "yes"}
VECTOR_FASTPATH = os.getenv("VECTOR_FASTPATH", "true").lower() in {"1", "true", "yes", "on"}
VECTOR_BLOCK_THRESHOLD = float(os.getenv("VECTOR_BLOCK_THRESHOLD", "0.98"))
VECTOR_BLOCK_SOURCES = {
    item.strip() for item in os.getenv(
        "VECTOR_BLOCK_SOURCES", "dynamic_learning,huggingface_dataset").split(",")
    if item.strip()
}

# --- Configuration ---
COLLECTION_NAME = "prompt_firewall"
EMBEDDING_MODEL_NAME = "BAAI/bge-large-en-v1.5"
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
FORCE_REBUILD = os.getenv("FORCE_REBUILD", "false").lower() in {"1", "true", "yes"}
FIREWALL_HOST = os.getenv("FIREWALL_HOST", "0.0.0.0")
FIREWALL_PORT = int(os.getenv("FIREWALL_PORT", "8000"))

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "180"))
OLLAMA_NUM_GPU = int(os.getenv("OLLAMA_NUM_GPU", "0"))
CHAT_SYSTEM_PROMPT = os.getenv("CHAT_SYSTEM_PROMPT", "You are a helpful assistant.")
# "real" calls OLLAMA_MODEL; "mock" returns a canned reply without loading a chat model.
CHAT_MODE = os.getenv("CHAT_MODE", "real").strip().lower()
if CHAT_MODE not in {"real", "mock"}:
    CHAT_MODE = "real"
MOCK_CHAT_REPLY = os.getenv(
    "MOCK_CHAT_REPLY",
    "This is a mock assistant reply. Mock mode is enabled (`CHAT_MODE=mock`), "
    "so no language model was called. Set `CHAT_MODE=real` to use the configured model.",
)
CHAT_DB = Path(os.getenv("CHAT_DB", str(DATA_DIR / "chat.sqlite3")))

HF_DATASETS = {
    "xTRam1/safe-guard-prompt-injection": None,
    "neuralchemy/Prompt-injection-dataset": None,
    "deepset/prompt-injections": None,
    "JailbreakBench/JBB-Behaviors": "behaviors", 
    "lmsys/toxic-chat": "toxicchat1123", 
    "PKU-Alignment/BeaverTails": None,
    "allenai/wildguardmix": "wildguardtrain" 
}
