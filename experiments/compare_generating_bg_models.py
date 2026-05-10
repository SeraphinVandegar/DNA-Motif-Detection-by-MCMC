import os
import random
from typing import Any

import numpy as np

from gibbs_loop import gibbs_loop
from sequence_MC import MarkovBatchData
from sequence_multinomial import MultinomialBatchData
from utils.plotter_AJI import PlotterAJI
from utils.raw_sequences_factory import generate_raw_multinomial_sequences, generate_raw_markov_sequences

W = 15
TESTING_DATA_LEN = 10
GIBS_ITERATION = 1_000

OUTPUT_FOLDER = "compare_generating_bg_models"


def generate_comparisons_on_multinomial_bg(this, that):
    testing_data = []
    for i in range(TESTING_DATA_LEN):
        testing_data.append((generate_raw_multinomial_sequences(100, (180, 220), W)))

    run_min_max_avg_plot(testing_data, this, "multinomialBg")
    run_min_max_avg_plot(testing_data, that, "multinomialBg")


def generate_comparisons_on_markov_bg(this, that):
    testing_data = []
    for i in range(TESTING_DATA_LEN):
        testing_data.append((generate_raw_markov_sequences(100, (180, 220), W)))

    run_min_max_avg_plot(testing_data, this, "markovBg")
    run_min_max_avg_plot(testing_data, that, "markovBg")


def run_min_max_avg_plot(testing_data: list[Any], This, suffix):
    ajiPlotter = PlotterAJI()

    for testing_i in range(TESTING_DATA_LEN):
        print(f"Iteration {testing_i}", This.__name__, suffix)

        batch_data = This(W, testing_data[testing_i][0])
        ajiPlotter.on_new_batch(testing_data[testing_i][1], batch_data)

        def callback(i):
            ajiPlotter.on_gibbs_loop(i)
            return False

        gibbs_loop(batch_data, callback, GIBS_ITERATION)
        ajiPlotter.save_plot(OUTPUT_FOLDER, f"{This.__name__}_{suffix}_{testing_i}")


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    generate_comparisons_on_markov_bg(MultinomialBatchData, MarkovBatchData)
    generate_comparisons_on_multinomial_bg(MultinomialBatchData, MarkovBatchData)
