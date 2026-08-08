import os

LLM_MODEL = os.getenv("LLM_MODEL")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
VECTOR_DB_PATH = os.getenv("VECTOR_DB_PATH", "./vector_db")


CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

TOP_K = 2