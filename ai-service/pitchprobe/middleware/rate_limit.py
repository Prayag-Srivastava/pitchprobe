"""
Rate limiting (Part 9)
======================
Groq's free tier allows roughly 30 requests/minute per model. Six agents fanning
out in parallel blow through that fast, so every chat model shares one
InMemoryRateLimiter (a token bucket). Pass it to init_chat_model(rate_limiter=...).

Tune with PITCHPROBE_RPS (requests per second, default 0.5 = 30/min).
"""

from __future__ import annotations

import os
from functools import lru_cache

from langchain_core.rate_limiters import InMemoryRateLimiter


@lru_cache(maxsize=1)
def get_rate_limiter() -> InMemoryRateLimiter:
    rps = float(os.getenv("PITCHPROBE_RPS", "0.5"))
    return InMemoryRateLimiter(requests_per_second=rps, check_every_n_seconds=0.1, max_bucket_size=5)
