from providers.base import BaseProvider
from config import env

from langchain_community.chat_models import ChatMaritalk
from langchain_core.messages import BaseMessage
from langchain_core.language_models.base import BaseLanguageModel


class MaritalkProvider(BaseProvider):
    """
    Provider class for Maritalk LLMs.

    This class is designed to provide access to Maritalk LLMs.
    """

    def get_llm(self) -> BaseLanguageModel[BaseMessage]:
        """
        Initializes the Maritalk LLM client.

        Returns:
            ChatMaritalk: An instance of the Maritalk model.
        """
        return ChatMaritalk(
            model=env.MARITALK_MODEL,
            api_key=env.MARITALK_API_KEY,
            temperature=0.7,
            max_tokens=100,
        )
