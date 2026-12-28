.PHONY: sync lint test test-offline fixtures reports gate build check

sync:
	uv sync --locked

lint:
	uv run ruff check .

test-offline:
	uv run pytest -q -m "not live"

test:
	uv run pytest -q

fixtures:
	uv run python experiments/generate_fixtures.py

reports:
	uv run python experiments/run_experiment.py

gate:
	uv run python experiments/check_gate.py

build:
	uv build

check: lint test-offline gate
