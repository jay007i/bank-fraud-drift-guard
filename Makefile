ifeq ($(OS),Windows_NT)
    PYTHON = .venv\Scripts\python.exe
else
    PYTHON = .venv/bin/python
endif

.PHONY: setup data train serve drift test stage1

setup:
	$(PYTHON) -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) -m dvc pull

train:
	$(PYTHON) -m src.train.train_champion

serve:
	$(PYTHON) -m uvicorn src.serve.app:app --reload --port 8000

drift:
	$(PYTHON) -m src.monitor.drift_report

test:
	$(PYTHON) -m pytest -q

stage1:
	$(PYTHON) -m src.data.prepare