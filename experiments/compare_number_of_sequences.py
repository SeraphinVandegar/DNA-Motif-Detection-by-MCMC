import os
import random

import numpy as np

from gibbs_loop import gibbs_loop
from sequence_MC import MarkovBatchData
from utils.plotter_AJI import PlotterAJI
from utils.raw_sequences_factory import generate_raw_multinomial_sequences

SEQUENCES_NUMBER = (5, 20, 100, 200)

W = 15

TESTING_DATA_LEN = 10
GIBS_ITERATION = 1_000

OUTPUT_FOLDER = "compare_number_of_sequences"


def generate_average_AJI_plot(nb_of_sequences):
    aji_plotter = PlotterAJI()

    for testing_i in range(TESTING_DATA_LEN):
        print(f"Iteration {testing_i}", nb_of_sequences)
        raw_sequences, target_positions, _ = generate_raw_multinomial_sequences(sequence_number, (180, 220), W)

        batch_data = MarkovBatchData(W, raw_sequences)
        aji_plotter.on_new_batch(target_positions, batch_data)

        def callback(i):
            aji_plotter.on_gibbs_loop(i)
            return False

        gibbs_loop(batch_data, callback, GIBS_ITERATION)
        aji_plotter.save_plot(OUTPUT_FOLDER, f"nb_of_sequences_{nb_of_sequences}_{testing_i}")


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    for sequence_number in SEQUENCES_NUMBER:
        generate_average_AJI_plot(sequence_number)
