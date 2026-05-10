import os
import random

import numpy as np

from gibbs_loop import gibbs_loop
from sequence_MC import MarkovBatchData
from utils.plotter_AJI import PlotterAJI
from utils.raw_sequences_factory import generate_raw_multinomial_sequences

W = (10, 15)
SEQUENCES_LEN_RANGES = [
    (45, 55),
    (180, 220),
    (450, 550),
]

TESTING_DATA_LEN = 10
GIBS_ITERATION = 1_000

OUTPUT_FOLDER = "compare_sequence_and_motif_len"


def generate_average_AJI_plot(testing_data, range_suffix, w):
    ajiPlotter = PlotterAJI()

    for testing_i in range(TESTING_DATA_LEN):
        print(f"Iteration {testing_i}", range_suffix, w)

        batch_data = MarkovBatchData(w, testing_data[testing_i][0])
        ajiPlotter.on_new_batch(testing_data[testing_i][1], batch_data)

        def callback(i):
            ajiPlotter.on_gibbs_loop(i)
            return False

        gibbs_loop(batch_data, callback, GIBS_ITERATION)
        ajiPlotter.save_plot(OUTPUT_FOLDER, f"range_{range_suffix}_len_{w}_{testing_i}")


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    for w in W:
        for sequence_len_range in SEQUENCES_LEN_RANGES:
            testing_data = []
            for i in range(TESTING_DATA_LEN):
                testing_data.append((generate_raw_multinomial_sequences(100, sequence_len_range, w)))

            range_suffix = str((sequence_len_range[0] + sequence_len_range[1]) // 2)
            generate_average_AJI_plot(testing_data, range_suffix, w)
