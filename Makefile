.PHONY: install lint format format-check typecheck test dry-run run-mock clean

install:
	uv sync --extra dev

lint:
	uv run ruff check src tests custom_nodes scripts

format:
	uv run ruff format src tests custom_nodes scripts

format-check:
	uv run ruff format --check src tests custom_nodes scripts

typecheck:
	uv run mypy

test:
	uv run pytest -v

dry-run:
	uv run ecom-comfy run --dry-run \
		--csv data/catalog_sample.csv \
		--workflows-dir workflows \
		--require-consent \
		--consent-registry data/consent_registry.demo.json

run-mock:
	uv run ecom-comfy run \
		--csv data/catalog_sample.csv \
		--workflows-dir workflows \
		--output-dir outputs/demo \
		--mock \
		--require-consent \
		--consent-registry data/consent_registry.demo.json \
		--lighting golden_hour \
		--seed 42 \
		--html-report outputs/demo/batch_report.html

clean:
	rm -rf outputs dist build *.egg-info .pytest_cache .ruff_cache .mypy_cache
