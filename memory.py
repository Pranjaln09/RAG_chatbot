from typing import List, Dict, Any

class EphemeralMemoryManager:
    def __init__(self, max_turns: int = 5):
        self.short_term_buffer: List[Dict[str, str]] = []
        self.max_turns = max_turns
        self.long_term_profile: Dict[str, Any] = {}

    def append_turn(self, role: str, message: str):
        self.short_term_buffer.append({"role": role, "content": message})
        if len(self.short_term_buffer) > self.max_turns * 2:
            self.short_term_buffer.pop(0)

    def get_conversation_context(self) -> str:
        return "\n".join([f"{turn['role'].upper()}: {turn['content']}" for turn in self.short_term_buffer])

    def update_user_preferences(self, key: str, value: Any):
        self.long_term_profile[key] = value

    def clear_memory(self):
        self.short_term_buffer.clear()