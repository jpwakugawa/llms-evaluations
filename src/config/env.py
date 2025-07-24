import os

from dotenv import load_dotenv

load_dotenv()


RAGAS_METRICS = os.getenv(
    "RAGAS_METRICS", "context_precision,context_recall,response_relevance"
)

MARITALK_API_KEY = os.getenv("MARITALK_API_KEY", "")
MARITALK_MODEL = os.getenv("MARITALK_MODEL", "")

AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "")
AWS_SESSION_TOKEN = os.getenv("AWS_SESSION_TOKEN", "")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
AWS_MODEL_ID = os.getenv("AWS_MODEL_ID", "us.anthropic.claude-3-haiku-20240307-v1:0")

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX_HOST = os.getenv("PINECONE_INDEX_HOST", "")
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "")

OPENROUTER_MODEL_NAME = os.getenv("OPENROUTER_MODEL_NAME", "anthropic/claude-3-haiku")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_ENDPOINT = os.getenv("OPENROUTER_ENDPOINT", "https://openrouter.ai/api/v1")

LOGGING_LEVEL = os.getenv("LOGGING_LEVEL", "info")
