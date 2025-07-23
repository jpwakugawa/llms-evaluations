from providers.base import BaseProvider
from config import env

from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage
from langchain_core.language_models.base import BaseLanguageModel


class OpenRouterProvider(BaseProvider):
    """
    Provider class for OpenRouter API LLMs.

    This class is designed to provide access to OpenRouter API LLMs.
    """

    def get_llm(self) -> BaseLanguageModel[BaseMessage]:
        """
        Initializes OpenRouter LLM client.

        Returns:
            ChatOpenAi: An instance of the OpenAI client using the OpenRouter endpoint.
        """
        return ChatOpenAI(
            model=env.OPENROUTER_MODEL_NAME,
            temperature=0.3,
            base_url=env.OPENROUTER_ENDPOINT,
            api_key=env.OPENROUTER_API_KEY,
        )
