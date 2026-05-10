import os
from typing import List

from matplotlib import pyplot as plt


def AJI(start1, end1, start2, end2):
    intersection = max(0, min(end1, end2) - max(start1, start2) + 1)
    union = end1 - start1 + 1 + end2 - start2 + 1 - intersection

    return intersection / union


def overall_aji(current_positions: List[int], target_positions: List[int], w):
    aji = 0
    for current, target in zip(current_positions, target_positions):
        aji += AJI(current, current + w - 1, target, target + w - 1)
    return aji / len(current_positions)


class PlotterAJI:

    def __init__(self):
        self.batch_id = 0  # 1 to n batches used to plot average on different sequences
        self.batch_data = None
        self.target_positions = None
        self.average_AJI = []
        self.min_AJI = []
        self.max_AJI = []

    # to be called before starting each Gibbs loop
    def on_new_batch(self, target_positions, batch_data):
        self.batch_id += 1
        self.batch_data = batch_data
        self.target_positions = target_positions

    def on_gibbs_loop(self, i):
        while len(self.average_AJI) <= i:
            self.average_AJI.append(0)
            self.min_AJI.append(float("inf"))
            self.max_AJI.append(float("-inf"))

        current_AJI = overall_aji([seq.motif_position for seq in self.batch_data.sequences], self.target_positions,
                                  self.batch_data.w)

        self.average_AJI[i] = (self.average_AJI[i] * (self.batch_id - 1) + current_AJI) / self.batch_id

        if (current_AJI < self.min_AJI[i]):
            self.min_AJI[i] = current_AJI

        if (current_AJI > self.max_AJI[i]):
            self.max_AJI[i] = current_AJI

    def save_plot(self, folder_dst, file_name):
        """
        Plots on a graph the minimum AJI,the maximum AJI and the average AJI for each i.
        :return:
        """

        plt.figure()
        iterations = range(1, len(self.max_AJI) + 1)
        plt.plot(iterations, self.min_AJI, label="Minimum AJI")
        plt.plot(iterations, self.average_AJI, label="Average AJI")
        plt.plot(iterations, self.max_AJI, label="Maximum AJI")

        plt.xlabel("Gibbs iteration")
        plt.ylabel("AJI")
        plt.title("AJI over Gibbs iterations")
        plt.ylim(0, 1)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        os.makedirs(f"results/{folder_dst}", exist_ok=True)
        plt.savefig(f"results/{folder_dst}/{file_name}")
        plt.close()
