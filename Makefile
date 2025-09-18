install:
	pip install -e ."[dev]"
	pre-commit install
	pre-commit install --hook-type commit-msg

start:
	python3 src/main.py
