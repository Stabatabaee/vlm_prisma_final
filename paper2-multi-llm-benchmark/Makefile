.PHONY: setup run eval figs lint format

setup:
	python -m pip install -U pip
	pip install -r requirements.txt

run:
	python -m src.pipeline.run --config configs/base.yaml

eval:
	python -m src.evaluation.evaluate --config configs/base.yaml

figs:
	python -m src.evaluation.make_figures --config configs/base.yaml

lint:
	python -m pip install ruff
	ruff check src

format:
	python -m pip install ruff
	ruff format src
