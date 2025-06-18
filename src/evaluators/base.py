class BaseEvaluator:
    """
    Evaluator class for performing evaluations using a specified embedding model and LLM.

    This class is designed to evaluate the context precision of responses based on user input and retrieved contexts.
    """

    def __init__(self):
        """
        Initializes the Evaluator instance.
        """
        pass

    async def get_context_precision(
        self, user_input: str, reference: str, retrieved_contexts: list[str]
    ) -> float:
        raise NotImplementedError("This method should be overridden by subclasses.")

    async def get_context_recall(
        self, user_input: str, reference: str, retrieved_contexts: list[str]
    ) -> float:
        raise NotImplementedError("This method should be overridden by subclasses.")
