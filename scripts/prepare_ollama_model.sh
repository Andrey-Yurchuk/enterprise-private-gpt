#!/bin/sh
set -eu

: "${OLLAMA_MODEL:?Укажи тег локальной модели Ollama}"

ollama serve &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

attempt=0
until ollama list >/dev/null 2>&1; do
    if ! kill -0 "$server_pid" 2>/dev/null || [ "$attempt" -ge 30 ]; then
        echo 'Не удалось запустить Ollama для подготовки модели' >&2
        exit 1
    fi
    attempt=$((attempt + 1))
    sleep 1
done

if ! ollama show "$OLLAMA_MODEL" >/dev/null 2>&1; then
    ollama pull "$OLLAMA_MODEL"
fi
printf 'Модель %s готова\n' "$OLLAMA_MODEL"
