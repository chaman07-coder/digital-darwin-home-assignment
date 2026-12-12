.PHONY: eval run

DATA_DB ?= data/db/vridhi.db
DOCS_DIR ?= data/docs
export DATA_DB DOCS_DIR

run:
	python -m app.run --input data/cases.jsonl --output out/

eval: run
	python eval/eval.py
