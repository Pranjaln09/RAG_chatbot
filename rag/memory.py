import json
from collections import deque
from datetime import datetime
from typing import List, Dict, Any, Optional


class EphemeralMemoryManager:
    """Short-term + long-term conversational memory with summarization and preferences."""

    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self.short_term_buffer: deque = deque(maxlen=max_turns * 2)
        self.long_term_profile: Dict[str, Any] = {}
        self.session_metadata: Dict[str, Any] = {
            "start_time": datetime.now().isoformat(),
            "total_queries": 0,
            "total_tokens_est": 0,
        }

    def append_turn(self, role: str, message: str):
        self.short_term_buffer.append({
            "role": role,
            "content": message,
            "timestamp": datetime.now().isoformat(),
        })
        if role == "user":
            self.session_metadata["total_queries"] += 1
        self.session_metadata["total_tokens_est"] += len(message.split())

    def get_conversation_context(self, last_n: int = 5) -> str:
        recent = list(self.short_term_buffer)[-(last_n * 2):]
        return "\n".join(f"{t['role'].upper()}: {t['content']}" for t in recent)

    def summarize_context(self, max_sentences: int = 3) -> str:
        user_turns = [t for t in self.short_term_buffer if t["role"] == "user"]
        sentences = []
        for turn in user_turns[-max_sentences:]:
            first_sentence = turn["content"].split(".")[0].strip()
            if first_sentence:
                sentences.append(first_sentence)
        return ". ".join(sentences) + ("." if sentences else "")

    def get_relevant_context(self, query: str) -> str:
        query_words = set(query.lower().split())
        relevant = []
        for turn in self.short_term_buffer:
            turn_words = set(turn["content"].lower().split())
            if len(query_words & turn_words) >= 2:
                relevant.append(f"{turn['role'].upper()}: {turn['content']}")
        return "\n".join(relevant[-6:])

    def update_user_preferences(self, key: str, value: Any):
        self.long_term_profile[key] = value

    def get_user_preference(self, key: str, default: Any = None) -> Any:
        return self.long_term_profile.get(key, default)

    def get_session_stats(self) -> Dict[str, Any]:
        return {
            **self.session_metadata,
            "buffer_size": len(self.short_term_buffer),
            "max_turns": self.max_turns,
            "profile_keys": list(self.long_term_profile.keys()),
        }

    def save_session(self, path: str):
        data = {
            "turns": list(self.short_term_buffer),
            "profile": self.long_term_profile,
            "metadata": self.session_metadata,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load_session(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.short_term_buffer = deque(data.get("turns", []), maxlen=self.max_turns * 2)
        self.long_term_profile = data.get("profile", {})
        self.session_metadata = data.get("metadata", self.session_metadata)

    def clear_memory(self):
        self.short_term_buffer.clear()
        self.session_metadata.update({
            "start_time": datetime.now().isoformat(),
            "total_queries": 0,
            "total_tokens_est": 0,
        })

    def get_chat_history(self) -> List[Dict]:
        return list(self.short_term_buffer)
