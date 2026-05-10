import os
from typing import Callable

import numpy as np
from batch_data_interface import BatchData

DELTA_SHIFTING = int(os.getenv("DELTA_SHIFTING", 4))

best_positions = []
best_positions_likelihood = float('-inf')


def save_positions_with_highest_likelihood(batchData: BatchData, folder, get_prefix: Callable):
    likelihood = overall_log_likelihood(batchData.sequences)
    global best_positions, best_positions_likelihood
    if likelihood > best_positions_likelihood:
        best_positions = [int(seq.motif_position) for seq in batchData.sequences]
        best_positions_likelihood = likelihood
        print("NEW BEST POSITIONS", "Likelihood:", likelihood)

        os.makedirs(folder, exist_ok=True)
        with open(f"{folder}/{get_prefix()}_best_positions.txt", "w") as fd:
            fd.write("POSITIONS\n")
            fd.write(str(best_positions))
            fd.write("\n\nTheta\n")
            fd.write(str(batchData.theta))


def overall_log_likelihood(sequences) -> float:
    return np.sum([seq.log_likelihood_by_position(seq.motif_position) for seq in sequences])


def apply_best_delta_offset(data: BatchData):
    left_offset = int(min(min([seq.motif_position for seq in data.sequences]), DELTA_SHIFTING))
    right_offset = min(min([len(seq) - seq.motif_position - data.w for seq in data.sequences]), DELTA_SHIFTING)

    if left_offset + right_offset == 0:
        return

    log_weights = np.zeros(left_offset + 1 + right_offset)

    for offset in range(-left_offset, right_offset + 1):

        for seq in data.sequences:
            seq.set_motif_position(seq.motif_position + offset)

        data.update_params()  # Update Theta and Phi or P (from MC), needed to compute likelihood(

        log_weights[offset + left_offset] = overall_log_likelihood(data.sequences)

        for seq in data.sequences:
            seq.set_motif_position(seq.motif_position - offset)

    best_shift = np.argmax(log_weights) - left_offset

    if best_shift == 0:
        data.update_params()
        return

    print("best_shift", best_shift)

    for seq in data.sequences:
        seq.remove_dirchlet_weights_from_current_position()
        seq.motif_position += best_shift
        seq.add_dirchlet_weights_from_current_position()

    data.update_params()
