IMAGE     ?= pi-torchreid:latest
CONTAINER ?= pi-torchreid
DATA_DIR  ?= $(CURDIR)/reid-data
LOG_DIR   ?= $(CURDIR)/log
CACHE_DIR ?= $(HOME)/.cache/torch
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
	mkdir -p "$(DATA_DIR)" "$(LOG_DIR)" "$(CACHE_DIR)"
	docker run --rm -it --name "$(CONTAINER)" \
		$(if $(strip $(GPUS)),--gpus "$(GPUS)") \
		--ipc=host \
		--user "$$(id -u):$$(id -g)" \
		-v "$(DATA_DIR)":/app/reid-data \
		-v "$(LOG_DIR)":/app/log \
		-v "$(CACHE_DIR)":/home/app/.cache/torch \
		"$(IMAGE)" $(CMD)

# Only ever touches the container named $(CONTAINER).
clean:
	@if docker container inspect "$(CONTAINER)" >/dev/null 2>&1; then \
		docker rm -f "$(CONTAINER)"; \
	else \
		echo "No container named $(CONTAINER)"; \
	fi
