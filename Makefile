VENV := .venv
LOGS := logs
JOBS := jobs
DATASETS := datasets
PYTHON := python3

.DEFAULT_GOAL := install
.PHONY: datasets

# Create venv and install dependencies
install: $(VENV)/bin/activate
	@echo ">>> Creating virtual environment in $(VENV)..."
	$(PYTHON) -m venv $(VENV)
	@echo ">>> Installing dependencies from requirements.txt..."
	. $(VENV)/bin/activate && pip install --upgrade pip && pip install -r requirements.txt
	@echo ">>> Virtual environment setup complete."
	@echo ">>> Creating folders for logs, jobs, datasets..."
	mkdir -p $(DATASETS) $(LOGS) $(JOBS)
	@echo ">>> Install complete."

# Create datasets
datasets:
	. $(VENV)/bin/activate && $(PYTHON) src/setup_all_datasets.py

# Create background datasets
background_datasets:
	. $(VENV)/bin/activate && $(PYTHON) src/setup_all_background_datasets.py

# Remove venv and data folders
clean:
	@echo ">>> Removing virtual environment and generated data..."
	rm -rf $(VENV) $(DATASETS) $(LOGS) $(JOBS)

# Force reinstallation
reinstall: clean install
	@echo ">>> Reinstalled clean environment."
