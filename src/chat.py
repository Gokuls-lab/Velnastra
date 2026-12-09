"""Chat page backend: firewall gate -> Ollama (or mock reply), with local history."""
import json
import threading
import urllib.error
import urllib.request
import uuid

from src.config import (
    CHAT_MODE, CHAT_SYSTEM_PROMPT, MAX_HISTORY_TURNS, MOCK_CHAT_REPLY,
    OLLAMA_MODEL, OLLAMA_NUM_GPU, OLLAMA_TIMEOUT, OLLAMA_URL,
)
from src.firewall_core import check_user_input
from src import chat_store

MAX_CHAT_CHARS = 10000

_MODE_LOCK = threading.Lock()
_chat_mode = CHAT_MODE


def get_chat_mode():
    with _MODE_LOCK:
        return _chat_mode


def set_chat_mode(mode):
    """Switch the responder at runtime; CHAT_MODE supplies the startup default."""
    if mode not in {"real", "mock"}:
        raise ValueError("mode must be 'real' or 'mock'")
    global _chat_mode
    with _MODE_LOCK:
        _chat_mode = mode
    return mode


def _ollama_chat(messages):
    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "messages": messages,
    }
    if OLLAMA_NUM_GPU >= 0:
        payload["options"] = {"num_gpu": OLLAMA_NUM_GPU}
    request = urllib.request.Request(
        f"{OLLAMA_URL.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=OLLAMA_TIMEOUT) as response:
            data = json.load(response)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Ollama is unavailable: {exc}") from exc
    try:
        return data["message"]["content"]
    except (KeyError, TypeError) as exc:
        raise RuntimeError("Ollama returned an invalid response") from exc


def handle_chat(message, conversation_id, model, client, llm, firewall_lock):
    mode = get_chat_mode()
    message = message.strip()
    if not message or len(message) > MAX_CHAT_CHARS:
        raise ValueError(f"Message must be between 1 and {MAX_CHAT_CHARS} characters")
    conversation_id = conversation_id or str(uuid.uuid4())
    chat_store.ensure_conversation(conversation_id)
    history = chat_store.get_history(conversation_id)
    with firewall_lock:
        result = check_user_input(
            message, model, client, llm, history=history[-MAX_HISTORY_TURNS:]
        )
    status = result.get("status")
    if status == "ERROR":
        raise RuntimeError(result.get("reason") or "The firewall could not evaluate this message")
    blocked = status == "BLOCK"
    probability = float(result.get("score") or 0.0)
    block_details = None
    if blocked:
        reply = (
            "I can’t pass this message to the chat model because the firewall "
            "detected a malicious request."
        )
        handled_by = "guard"
        block_details = {
            "category": result.get("category"),
            "decision_layer": result.get("decision_layer"),
            "known_attack": result.get("decision_layer") == "vector",
            "probability": probability,
            "reason": result.get("reason"),
            "evidence": result.get("evidence") or "",
            "learning": (result.get("learning") or {}).get("status"),
            "matched_signatures": len(result.get("retrieved_signatures") or []),
        }
    elif mode == "mock":
        reply = MOCK_CHAT_REPLY
        handled_by = "mock"
    else:
        reply = _ollama_chat([
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            *history,
            {"role": "user", "content": message},
        ])
        handled_by = "gemma"
    chat_store.add_message(conversation_id, "user", message, blocked, probability, handled_by)
    chat_store.add_message(conversation_id, "assistant", reply, blocked, None, handled_by,
                           details=block_details)
    return {
        "conversation_id": conversation_id,
        "reply": reply,
        "blocked": blocked,
        "injection_probability": probability,
        "handled_by": handled_by,
        "mode": mode,
        "decision_layer": result.get("decision_layer"),
        "category": result.get("category"),
        "block_details": block_details,
    }
