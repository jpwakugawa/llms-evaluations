from config import env

from langchain_community.chat_models import ChatMaritalk
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts.chat import ChatPromptTemplate

import logging

maritalk_llm = ChatMaritalk(
    model="sabiazinho-3",
    api_key=env.MARITALK_API_KEY,
    temperature=0.7,
    max_tokens=100,
)

output_parser = StrOutputParser()

chat_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Você é um agente especializado em ajudar estudantes em provas e simulados",
        ),
        ("human", "A minha dúvida é: {question}"),
    ]
)

chain = chat_prompt | maritalk_llm | output_parser

response = chain.invoke({"question": "Quais as cidades mais populadas do Brasil?"})

logging.info(response)
