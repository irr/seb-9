PORT ?= 9000
HOST ?= 192.168.1.191

export PORT HOST

.PHONY: help run smoke debug test test-image check

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

run: ## Start the server (make run PORT=8000 to change port)
	./run.sh

smoke: ## Load the model and run one in-process request, no server
	./run.sh --smoke

debug: ## Start the server with request/prompt/latency logging
	./run.sh --debug

test: ## Send one request per question type (server must be running)
	BASE_URL="http://$(HOST):$(PORT)" ./test.sh

test-image: ## Run image decision tests: assets/old-man.png + https://x.com/irr/header_photo (server must be running)
	BASE_URL="http://$(HOST):$(PORT)" ./test_image.sh

check: ## Run offline unit tests through uvx (no weights needed)
	uvx --python 3.12 --with-editable . python -m unittest discover -s tests -t . -v
