ARGS ?= --help
install:
	uv sync --frozen
run:
	uv run python -m src $(ARGS)
debug:
	uv run python -m pdb -m src $(ARGS)
clean:
	find src scripts -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache .cache
lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs
lint-strict:
	uv run flake8 .
	uv run mypy . --strict --ignore-missing-imports
test:
	uv run pytest -q

prepare-data:
	python3 scripts/prep_data.py

install-goinfre:
	python3 scripts/setup_goinfre.py
