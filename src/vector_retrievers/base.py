class BaseVectorRetriever:
    """
    Base class for embedding models.

    This class defines the interface for embedding models and should be
    subclassed to implement specific embedding functionalities.
    Subclasses must implement the `search_text` method to perform text
    search operations.
    Attributes:
        None
    """

    def __init__(self):
        """Initializes the BaseVectorRetriever class."""
        pass

    def search_text(self, text: str) -> list[str]:
        """
        Searches for text in the embedding model.

        Args:
            text (str): The text to search for.
        Returns:
            list[str]: A list of retrieved contexts or search results.
        Raises:
            NotImplementedError: If the method is not overridden by a subclass.
        """
        raise NotImplementedError("This method should be overridden by subclasses.")

    def similarity_search(self, text: str, k: int = 2) -> list[str]:
        """
        Performs a similarity search for the given text.

        Args:
            text (str): The text to search for.
            k (int): The number of top results to return.
        Returns:
            list[str]: A list of retrieved contexts or search results.
        """
        raise NotImplementedError("This method should be overridden by subclasses.")
