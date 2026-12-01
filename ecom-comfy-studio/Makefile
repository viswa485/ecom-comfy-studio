.PHONY: install lint format test dry-run run-mock clean

install:
	uv sync --extra dev

lint:
	uv run ruff check src tests

format:
	uv run ruff format src tests

test:
	uv run pytest -v

dry-run:
	uv run ecom-comfy --csv data/catalog_sample.csv --dry-run --require-consent

run-mock:
	uv run ecom-comfy --csv data/catalog_sample.csv --mock --lighting golden_hour --output-dir outputs

clean:
	rm -rf outputs .pytest_cache .ruff_cache
