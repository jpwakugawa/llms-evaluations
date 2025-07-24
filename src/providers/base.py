from langchain_core.messages import BaseMessage
from langchain_core.language_models.base import BaseLanguageModel


class BaseProvider:
    """
    Base class for all providers.

    This class defines the interface for providers that can return a language model.
    """

    def get_llm(self) -> BaseLanguageModel[BaseMessage]:
        raise NotImplementedError("This method should be overridden by subclasses.")
