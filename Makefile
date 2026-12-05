.PHONY: setup test bench run clean

setup:
	uv sync --frozen --extra dev

test:
	uv run --frozen pytest

bench:
	uv run --frozen voice-audit evaluate --calls 100000 --workers 4

run:
	uv run --frozen pytest && uv run --frozen voice-audit evaluate --calls 100000 --workers 4
