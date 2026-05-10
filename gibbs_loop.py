from collections.abc import Callable

from batch_data_interface import BatchData
from utils.utils import apply_best_delta_offset


def gibbs_loop(batchData: BatchData, callback: Callable[[int], bool], gibs_iteration=50000):
    for i in range(gibs_iteration):

        for sequence in batchData.sequences:
            sequence.update_motif_position()
            sequence.update_theta()

        if i % 100 == 0:
            apply_best_delta_offset(batchData)

        if callback(i):
            return
