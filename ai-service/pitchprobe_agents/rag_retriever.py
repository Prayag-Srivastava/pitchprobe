"""Legacy shim. Retrieval now lives in ``pitchprobe.tools.retrieval``."""

from pitchprobe.config import CHROMA_DIR as PERSIST_DIR  # noqa: F401
from pitchprobe.config import EMBEDDING_MODEL, SCORE_THRESHOLD  # noqa: F401
from pitchprobe.tools.retrieval import (  # noqa: F401
    get_available_decks,
    get_embeddings,
    get_vector_store,
    search_deck,
)
