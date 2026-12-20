.PHONY: setup data train serve drift test

setup:
	python -m venv .venv
	. .venv/bin/activate && pip install -r requirements.txt

data:
	dvc pull

train:
	. .venv/bin/activate && python -m src.train.train_champion

serve:
	. .venv/bin/activate && uvicorn src.serve.app:app --reload --port 8000

drift:
	. .venv/bin/activate && python -m src.monitor.drift_report

test:
	. .venv/bin/activate && pytest -q