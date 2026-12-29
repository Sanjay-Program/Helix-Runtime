#!/usr/bin/env bash
# Helix Runtime OpenAI-compatible cURL example
set -euo pipefail
BASE_URL="${HELIX_BASE_URL:-http://127.0.0.1:11434}"
MODEL="${HELIX_MODEL:-qwen3:0.6b}"

curl -sS "${BASE_URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"${MODEL}\",
    \"messages\": [{\"role\": \"user\", \"content\": \"What is 2 + 2?\"}],
    \"max_tokens\": 32,
    \"temperature\": 0.0,
    \"stream\": false
  }"
echo
