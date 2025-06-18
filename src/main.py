from evaluator import Evaluator
from config import logger

import asyncio
import logging
import pandas as pd


RESULTS_DATASET = "datasets/evaluated_scores.csv"
TEST_CASES_DATASET = "datasets/test_cases.csv"

logger.setup_logging()


async def start_evaluation_from_csv(csv_path: str):
    df = pd.read_csv(csv_path)

    evaluator = Evaluator()

    for idx, row in df.iterrows():
        user_input = row["user_input"]
        expected_output = row["expected_output"]

        score = await evaluator.get_single_turn_ascore(user_input, expected_output)
        logging.info(
            f"[{idx}] user_input: {user_input[:50]}... | Single turn score: {score}"
        )
        df.at[idx, "score"] = score
        df.at[idx, "metric"] = "single_turn_ascore"

    results_df = df[["id", "metric", "score"]]
    results_df.to_csv(RESULTS_DATASET, index=False)
    logging.info(f"Scores saved to {RESULTS_DATASET}")


if __name__ == "__main__":
    asyncio.run(start_evaluation_from_csv(TEST_CASES_DATASET))
