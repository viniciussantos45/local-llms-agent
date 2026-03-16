FAST_MODEL = "llama3.2:3b"
REASONING_MODEL = "qwen3.5:2b"

CLASSIFIER_TEMPERATURE = 0.0
CLASSIFIER_NUM_PREDICT = 20
FAST_MODEL_TEMPERATURE = 0.7
REASONING_MODEL_TEMPERATURE = 0.7

OLLAMA_BASE_URL = "http://localhost:11434"

SEARCH_KEYWORDS = frozenset([
    "current", "latest", "update", "release", "recent",
    "documentation", "changelog", "version", "news",
    "today", "now",
])

UNCERTAINTY_PHRASES = [
    "i'm not sure",
    "i am not sure",
    "i don't know",
    "i do not know",
    "i cannot answer",
    "i can't answer",
    "i'm unable",
    "i am unable",
    "not certain",
    "no information",
    "my knowledge",
    "as of my",
    "i lack",
]

SEARCH_MAX_RESULTS = 5
SEARCH_CONTEXT_SNIPPETS = 3
