# Makefile
.PHONY: build dataset baselines evaluate verify \
        runs show-current use-current clean

# Optional RUN_ID passthrough.
RUN_ID ?=
RUN_ID_ENV := $(if $(strip $(RUN_ID)),-e RUN_ID=$(strip $(RUN_ID)),)

build:
	docker build -t qiskit-ml-pipeline:latest .

# Configuration sampling + dataset generation. Mints a new RUN_ID (or reuses
# $$RUN_ID if set), writes all artifacts under results/<RUN_ID>/
# (configurations/, dataset/, optimized_qasm/), and updates the
# results/.current_run pointer on success so the follow-up targets can
# auto-resolve the run without manual plumbing.
dataset:
	docker run --rm \
	  -v "$$(pwd)/data:/app/data" \
	  -v "$$(pwd)/results:/app/results" \
	  $(RUN_ID_ENV) \
	  qiskit-ml-pipeline:latest ./scripts/generate-dataset.sh

# Sharded Qiskit O0..O3 baselines. Writes
# results/<RUN_ID>/baselines/qiskit_baselines.csv.
baselines:
	docker run --rm \
	  -v "$$(pwd)/data:/app/data" \
	  -v "$$(pwd)/results:/app/results" \
	  $(RUN_ID_ENV) \
	  qiskit-ml-pipeline:latest ./scripts/compute-baselines.sh

# Full evaluation (ML tuning + reports + SHAP). Consumes the
# generated dataset and Qiskit baselines under the resolved RUN_ID, and
# writes reports to results/<RUN_ID>/evaluation/{tables,figures,models}/.
evaluate:
	docker run --rm \
	  -v "$$(pwd)/data:/app/data" \
	  -v "$$(pwd)/results:/app/results" \
	  $(RUN_ID_ENV) \
	  qiskit-ml-pipeline:latest ./scripts/run-evaluation.sh


# Equivalence checking of optimized QASM circuits using mqt.qcec.
# Consumes results/<RUN_ID>/optimized_qasm/ and data/raw/.
# Writes results/<RUN_ID>/verification/verification_results.csv.
verify:
	docker run --rm \
	  -v "$$(pwd)/data:/app/data" \
	  -v "$$(pwd)/results:/app/results" \
	  $(RUN_ID_ENV) \
	  qiskit-ml-pipeline:latest ./scripts/verify-equivalence.sh

# List past experiment runs, newest first.
runs:
	@if [ -d results ]; then \
	  ls -1 results/ 2>/dev/null | grep -E '^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$$' | sort -r; \
	else \
	  echo "(no results/ directory yet)"; \
	fi

# Print the RUN_ID the follow-up targets would pick up by default.
show-current:
	@if [ -f results/.current_run ]; then \
	  cat results/.current_run; \
	else \
	  echo "(results/.current_run not set — run 'make dataset' or 'make use-current RUN_ID=<id>')"; \
	fi

# Usage: make use-current RUN_ID=20260424-153201-ab12cd
use-current:
	@if [ -z "$(strip $(RUN_ID))" ]; then \
	  echo "Usage: make use-current RUN_ID=<id>"; exit 1; \
	fi
	@if [ ! -d "results/$(strip $(RUN_ID))" ]; then \
	  echo "ERROR: results/$(strip $(RUN_ID)) does not exist. Known runs:"; \
	  $(MAKE) --no-print-directory runs; \
	  exit 1; \
	fi
	@echo "$(strip $(RUN_ID))" > results/.current_run
	@echo "Current run set to: $(strip $(RUN_ID))"

# Clean up any dangling Docker images
clean:
	docker image prune -f
