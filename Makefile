install:
	pip install -r requirements.txt
model:
	python scripts/download_model.py
run:
	uvicorn src.serving.app:app --reload --port 8000
test:
	pytest -q
docker:
	docker build -f docker/Dockerfile.api -t colorlens .
