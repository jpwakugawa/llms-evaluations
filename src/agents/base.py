from config import env

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage


class BaseAgent:
    """
    Agent that uses a LangChain LLM (e.g., OpenAI, OpenRouter) to generate responses.
    """

    def __init__(self):
        self.llm = ChatOpenAI(
            model=env.OPENROUTER_MODEL_NAME,
            temperature=0.3,
            base_url=env.OPENROUTER_ENDPOINT,
            api_key=env.OPENROUTER_API_KEY,
        )

    def generate_response(
        self, user_input: str, retrieved_contexts: list[str] = None
    ) -> str:
        """
        Generates a response using the LLM, optionally using retrieved contexts.
        """
        prompt = user_input
        if retrieved_contexts:
            context_str = "\n".join(retrieved_contexts)
            prompt = f"Contexto:\n{context_str}\n\nPergunta: {user_input}"

        messages = [
            SystemMessage(
                content="Você é um agente especializado em responder perguntas."
            ),
            HumanMessage(content=prompt),
        ]

        response = self.llm.invoke(messages)

        content = response.content
        if isinstance(content, list):
            content = "\n".join(str(item) for item in content)
        return content
