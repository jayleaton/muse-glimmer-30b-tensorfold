# Local validation targets for Muse-Glimmer-1.5-30B-NVFP4 on TensorFold.
KIT_DIR ?= ../tensorfold-recipe-kit
RECIPE ?= recipes/muse-glimmer-nvfp4
PYTHONPATH_KIT := $(KIT_DIR)/kit:$(KIT_DIR)/testkit/src
RUFF ?= uvx ruff@0.17.6
MAX_LINES := 600
SHELL_SCRIPTS := run.sh fetch.sh setup.sh scripts/check-public.sh $(RECIPE)/bench/run_coding_acceptance.sh

.PHONY: check recipe-check test pytest lint shell scrub lines

check: recipe-check test lint shell scrub lines

recipe-check:
	$(KIT_DIR)/bin/recipe check $(RECIPE)

test:
	PYTHONPATH=$(PYTHONPATH_KIT) python3 -m unittest discover -s $(RECIPE)/tests
	PYTHONPATH=$(PYTHONPATH_KIT) python3 -m unittest discover -s tests

pytest:
	PYTHONPATH=$(PYTHONPATH_KIT) pytest

lint:
	$(RUFF) check .
	$(RUFF) format --check .

shell:
	shellcheck $(SHELL_SCRIPTS)

scrub:
	$(KIT_DIR)/bin/recipe publish-check .
	scripts/check-public.sh

lines:
	python3 $(KIT_DIR)/scripts/max_lines.py $(MAX_LINES) ':(exclude)*.patch' ':(exclude)receipts/*.json'
