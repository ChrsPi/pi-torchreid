IMAGE     ?= pi-torchreid:latest
CONTAINER ?= pi-torchreid
DATA_DIR  ?= $(CURDIR)/reid-data
RUNS_DIR  ?= $(CURDIR)/runs
# Pretrained weights, from PyTorch and from Hugging Face.
CACHE_DIR ?= $(HOME)/.cache
# GPUs passed to the container. Use "make run GPUS=" on a machine without one.
GPUS      ?= all
CMD       ?= bash

.PHONY: help build-image run clean

help:
	@echo "make build-image  Build the Docker image ($(IMAGE))"
	@echo "make run          Start an interactive container; set CMD=... to run something else"
	@echo "make clean        Remove this project's container ($(CONTAINER)) if it exists"

build-image:
	docker build -t "$(IMAGE)" .

run:
	mkdir -p "$(DATA_DIR)" "$(RUNS_DIR)" "$(CACHE_DIR)/torch" "$(CACHE_DIR)/huggingface/hub"
	docker run --rm -it --name "$(CONTAINER)" \
		$(if $(strip $(GPUS)),--gpus "$(GPUS)") \
		--ipc=host \
		--user "$$(id -u):$$(id -g)" \
		-v "$(DATA_DIR)":/app/reid-data \
		-v "$(RUNS_DIR)":/app/runs \
		-v "$(CACHE_DIR)/torch":/home/app/.cache/torch \
		-v "$(CACHE_DIR)/huggingface/hub":/home/app/.cache/huggingface/hub \
		"$(IMAGE)" $(CMD)

# Only ever touches the container named $(CONTAINER).
clean:
	@if docker container inspect "$(CONTAINER)" >/dev/null 2>&1; then \
		docker rm -f "$(CONTAINER)"; \
	else \
		echo "No container named $(CONTAINER)"; \
	fi
