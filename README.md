# Avaliações de LLMs

Este repositório fornece uma estrutura para avaliar pipelines de Geração Aumentada de Recuperação (RAG) e Modelos de Linguagem Ampliada (LLMs) usando diversas estratégias de recuperação e avaliação de contexto. Ele foi projetado para ajudar você a mensurar e comparar a eficácia de diferentes modelos de incorporação, métodos de recuperação e avaliadores baseados em LLMs.

## Recursos

- **Estratégias de Incorporação Plugáveis:** Alterne facilmente entre diferentes modelos de incorporação (por exemplo, Pinecone, incorporações personalizadas).
- **Múltiplos Métodos de Recuperação:** Suporta busca vetorial densa e busca por similaridade para recuperação de contexto.
- **Abstração do Avaliador:** Use diferentes LLMs (por exemplo, Maritalk, AWS Bedrock) para avaliação por meio de uma interface unificada.
- **Métricas Automatizadas:** Calcula a precisão e a recuperação de contexto usando métricas RAGAS.
- **Avaliação em Lote:** Avalie múltiplos casos de teste a partir de um arquivo CSV e salve os resultados para análise.
- **Tratamento e Registro de Erros:** Tratamento robusto de erros e registro detalhado para solução de problemas.

## Como Funciona

1. **Carregar Casos de Teste:** Lê a entrada do usuário e a saída esperada de um arquivo CSV.
2. **Recuperar Contextos:** Usa o modelo de incorporação selecionado para recuperar contextos relevantes para cada entrada.
3. **Avaliar:** Passa os contextos recuperados para um avaliador baseado em LLM para calcular a precisão e a recuperação.
4. **Salvar Resultados:** Armazena métricas de avaliação e os principais contextos recuperados em um CSV de resultados.

## Uso

1. **Instalar dependências:**
```bash
pip install -e ."[dev]"
```

2. **Configuração do pre-commit**
O pre-commit serve para manter o padrão do projeto no momento do commit. Para configurá-lo, use os comandos:

```bash
pre-commit install
pre-commit install --hook-type commit-msg
```

2. **Configurar variáveis ​​de ambiente:**
Defina suas chaves de API e IDs de modelo .env.

3. **Prepare seus casos de teste:**
Adicione seus casos de teste a `datasets/test_cases.csv` com colunas como `id`, `user_input` e `expected_output`.

4. **Execute a avaliação:**
```bash
python src/main.py
```

5. **Verifique os resultados:**
Os resultados serão salvos em `datasets/evaluated_scores/`.
