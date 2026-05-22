.PHONY: run validate clean

run:
	python rag_pipeline.py

validate:
	python validate.py

clean:
	python -c "from pathlib import Path; p=Path('artifacts'); p.mkdir(exist_ok=True); [f.unlink() for f in p.glob('*.json')]"
