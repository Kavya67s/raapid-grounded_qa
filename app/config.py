"""All tunable settings in one place."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")
# Tried in order when the main model is rate limited or down. Comma separated, may be empty.
LLM_FALLBACK_MODELS = [m.strip() for m in os.getenv("LLM_FALLBACK_MODELS", "").split(",") if m.strip()]
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
# USD per million tokens, used only for the cost estimate in each response.
# The NVIDIA key is free, so these are the prices of gpt-oss-120b on Groq, the higher of two I found. Tokens of a backup
# model or the second reader are counted at the same price.
PRICE_IN = float(os.getenv("PRICE_IN", "0.33"))
PRICE_OUT = float(os.getenv("PRICE_OUT", "0.71"))

# A second model call that reads each claim against its evidence. Set SECOND_CHECK=0 to turn it off.
SECOND_CHECK = os.getenv("SECOND_CHECK", "1") == "1"
# A different model than the one that answers, so that they are less likely to share a blind spot.
SECOND_CHECK_MODEL = os.getenv("SECOND_CHECK_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")

CHUNK_MAX_WORDS = 90
CHUNK_OVERLAP_SENTENCES = 1
TOP_K_NOTES = 4
TOP_K_POLICY = 3
TOP_K_CHART = 6           # notes supplied when the question is about the whole chart
MIN_SCORE = 0.16          # below this a chunk is treated as irrelevant
MIN_SCORE_NOTE = 0.05     # lower, because notes are already limited to one patient
CONTEXT_MAX_WORDS = 900   # hard budget for retrieved text in one prompt

MAX_TOOL_ROUNDS = 4
MAX_TOOLS_PER_TURN = 6
MAX_REPAIRS = 2
TOOL_TIMEOUT_S = 2.0
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "75"))
REQUEST_DEADLINE_S = 150.0    # generous, because free tiers make us wait
LLM_MAX_RETRIES = 5
MAX_OUTPUT_TOKENS = 8000      # a reasoning model can think for very long; an answer that is cut off is repaired
MAX_RETRY_WAIT_S = 45.0       # a longer wait means the quota is gone, so do not sit through it

# Public demo limits, so that visitors cannot use up the model quota.
DAILY_QUESTIONS = int(os.getenv("DAILY_QUESTIONS", "60"))
PER_VISITOR_PER_DAY = int(os.getenv("PER_VISITOR_PER_DAY", "20"))
MAX_CONCURRENT_QUESTIONS = 8
# Only turn this on behind a proxy that sets X-Forwarded-For itself; otherwise visitors can fake it.
TRUST_PROXY = os.getenv("TRUST_PROXY", "") == "1"
PER_VISITOR_PER_MINUTE = int(os.getenv("PER_VISITOR_PER_MINUTE", "5"))
