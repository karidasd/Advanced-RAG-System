.PHONY: install run docker-build docker-run clean

install:
	pip install -r requirements.txt

run:
	streamlit run app.py

docker-build:
	docker build -t advanced-rag-system .

docker-run:
	docker run -p 8501:8501 --env-file .env advanced-rag-system

clean:
	rm -rf data/chroma_db
	rm -rf __pycache__
