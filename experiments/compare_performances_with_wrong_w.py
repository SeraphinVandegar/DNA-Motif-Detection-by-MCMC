import os
import random

import numpy as np

from gibbs_loop import gibbs_loop
from sequence_MC import MarkovBatchData
from utils.plotter_AJI import PlotterAJI
from utils.raw_sequences_factory import generate_raw_markov_sequences

W = 15

TESTING_DATA_LEN = 10
GIBS_ITERATION = 1_000

OUTPUT_FOLDER = "compare_performances_with_wrong_w"

W_OFFSETS = (-3, -2, -1, 0, 1, 2, 3)


def generate_average_AJI_plot(w_offset):
    ajiPlotter = PlotterAJI()

    for testing_i in range(TESTING_DATA_LEN):
        print(f"Iteration {testing_i}", w_offset)
        raw_sequences, target_positions, _ = generate_raw_markov_sequences(100, (180, 220), W)

        batch_data = MarkovBatchData(W + w_offset, raw_sequences)
        ajiPlotter.on_new_batch(target_positions, batch_data)

        def callback(i):
            ajiPlotter.on_gibbs_loop(i)
            return False

        gibbs_loop(batch_data, callback, GIBS_ITERATION)
        ajiPlotter.save_plot(OUTPUT_FOLDER, f"w_offset_{w_offset}_{testing_i}")


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    for offset in W_OFFSETS:
        generate_average_AJI_plot(offset)
