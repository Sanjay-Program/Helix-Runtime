#!/usr/bin/env python3
"""Helix Runtime OpenAI-compatible Python SDK example."""
import os
from openai import OpenAI

client = OpenAI(
    base_url=os.environ.get("HELIX_BASE_URL", "http://127.0.0.1:11434/v1"),
    api_key=os.environ.get("HELIX_API_KEY", "local"),
)

resp = client.chat.completions.create(
    model=os.environ.get("HELIX_MODEL", "qwen3:0.6b"),
    messages=[{"role": "user", "content": "What is the capital of France? One sentence."}],
    max_tokens=64,
    temperature=0.0,
)
print(resp.choices[0].message.content)
