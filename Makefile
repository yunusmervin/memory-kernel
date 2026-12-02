UV ?= uv
RUFF ?= ruff

.PHONY: test lint package

test:
	$(UV) run pytest tests/ -q

lint:
	$(RUFF) check .

package:
	$(UV) build
