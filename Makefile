# NoCap: one-command build + run.  `make run` (local venv) or `make docker-run` (container).
PY      ?= python3
VENV    := .venv
VPY     := $(VENV)/bin/python
IMAGE   := nocap:1.0.0
export PYTHONPATH := src
export MPLBACKEND := Agg

.PHONY: run fast test bench serve data docker docker-run docker-test clean

$(VPY): requirements.lock
	$(PY) -m venv $(VENV)
	$(VPY) -m pip install --quiet --upgrade pip
	$(VPY) -m pip install --quiet -r requirements.lock
	@touch $(VPY)

run: $(VPY)            ## build env + fit + value + evaluate + benchmark + report (~1-2 min)
	$(VPY) -m nocap run --data data/sample --out artifacts

bench: $(VPY)          ## run + 3 unseen universes + stress universe (numbers in SUBMISSION.md)
	$(VPY) -m nocap run --data data/sample --out artifacts --full

fast: $(VPY)           ## same, skipping the extra out-of-sample universes
	$(VPY) -m nocap run --data data/sample --out artifacts --fast

test: $(VPY)           ## unit + property-based + invariant + integration tests
	$(VPY) -m pytest

serve: $(VPY)          ## REST API on :8000 (docs at /docs)
	$(VPY) -m nocap serve --data data/sample

data: $(VPY)           ## regenerate the sample universe (deterministic, seed 7)
	$(VPY) -m nocap generate --seed 7 --out data/sample

docker:                ## build the pinned production image
	docker build -t $(IMAGE) .

docker-run: docker     ## build + run end-to-end in the container, report in ./artifacts
	mkdir -p artifacts
	docker run --rm -v "$(CURDIR)/artifacts:/app/artifacts" $(IMAGE)

docker-test: docker
	docker run --rm $(IMAGE) python -m pytest

clean:
	rm -rf $(VENV) artifacts/*.html artifacts/*.json artifacts/*.csv .pytest_cache .hypothesis
