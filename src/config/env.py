import os

from dotenv import load_dotenv

load_dotenv()

MARITALK_API_KEY = os.getenv("MARITALK_API_KEY", "")
MARITALK_MODEL = os.getenv("MARITALK_MODEL", "")

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX_HOST = os.getenv("PINECONE_INDEX_HOST", "")
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "")

LOGGING_LEVEL = os.getenv("LOGGING_LEVEL", "info")
DATASET_FILE: str = os.getenv("DATASET_FILE", "datasets/main.csv")
