from evaluator import Evaluator
from config import logger

import asyncio
import logging
import pandas as pd


logger.setup_logging()


async def start_evaluation_from_csv(csv_path: str):
    df = pd.read_csv(csv_path)

    evaluator = Evaluator()

    for idx, row in df.iterrows():
        user_input = row["user_input"]
        response = row["response"]

        score = await evaluator.get_single_turn_ascore(user_input, response)
        logging.info(
            f"[{idx}] user_input: {user_input[:50]}... | Single turn score: {score}"
        )


if __name__ == "__main__":
    asyncio.run(start_evaluation_from_csv("./datasets/main.csv"))
