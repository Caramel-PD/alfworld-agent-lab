"""Shared prompt template and the model client used by every v7 policy."""
import os
from pathlib import Path

from revision.model import Planner as V6Planner

TEMPLATE = Path(__file__).with_name("prompt.txt").read_text(encoding="utf-8")
MODEL_NAME = os.environ.get("LLM_MODEL", "qwen2.5-7b-instruct")


class Planner(V6Planner):
    """Same JSON schema, decoding and retry accounting as v6; served by vLLM."""

    def __init__(self, base_url=None):
        super().__init__()
        from openai import OpenAI
        url = base_url or os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8000/v1")
        self.client = OpenAI(base_url=url, api_key="EMPTY", max_retries=0, timeout=180)
        self.model = MODEL_NAME
