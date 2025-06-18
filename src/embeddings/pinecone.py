from embeddings.base import BaseEmbedding
from config import env

from pinecone import Pinecone

import logging


pc = Pinecone(env.PINECONE_API_KEY)

index = pc.Index(env.PINECONE_INDEX)


class PineconeEmbedding(BaseEmbedding):
    """
    Pinecone embedding model for text search.

    This class extends the BaseEmbedding class and implements the
    search_text method to perform text search operations using Pinecone.

    Attributes:
        index (Pinecone.Index): The Pinecone index to perform searches on.
    """

    def __init__(self):
        self.index = index

    def search_text(self, text: str) -> list[str]:
        """
        Searches for text in the Pinecone index.

        Args:
            text (str): The text to search for.
        Returns:
            list[str]: A list of retrieved contexts or search results.
        """
        results = index.search(
            namespace="",
            query={"inputs": {"text": text}, "top_k": 2},
        )

        results = results.to_dict()
        hits = results.get("result", {}).get("hits", [])
        retrieved_contexts = (
            [
                hit.get("fields", {}).get("text", "")
                for hit in hits
                if hit.get("fields", {}).get("text")
            ]
            if hits
            else []
        )

        logging.debug(f"Search results for {text}: {results}")

        return retrieved_contexts
