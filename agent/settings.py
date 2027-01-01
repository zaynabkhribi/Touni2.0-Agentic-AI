"""Settings of the agentic part. The RAG settings (chunks, Top-k, MIN_SCORE, model) stay in src/config.py."""
import os

from src.config import ROOT

DB_PATH = ROOT / "data" / "tunisia.db"

# Limits (the agent can never loop forever)
MAX_STEPS = 6            # maximum number of LLM decisions (tool rounds) for one question
MAX_REFLECTIONS = 1      # maximum number of corrections after the verification step
HISTORY_WINDOW = 12      # number of past messages kept as conversational memory
MAX_QUESTION_CHARS = 1000

# SQL tool
SQL_MAX_ROWS = 50
SQL_TIMEOUT_S = 3.0

# Web tool
WEB_MAX_RESULTS = 5
WEB_SNIPPET_CHARS = 400

# Observations shown to the LLM are cut to this length
OBS_MAX_CHARS = 3500

# Bonus switches (also available in the app sidebar)
USE_MCP_SQL = os.getenv("USE_MCP_SQL", "0") == "1"   # the SQL tool goes through an MCP server
ENABLE_PLANNER = os.getenv("ENABLE_PLANNER", "0") == "1"  # extra agent: itinerary planner

# Judge model for scripts/judge.py (can differ from the answering model)
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "")
