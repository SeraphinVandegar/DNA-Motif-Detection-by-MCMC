from typing import List, Dict

import numpy as np
from matplotlib import pyplot as plt

from gibbs_loop import gibbs_loop
from utils.print_diffs import print_positions_diff
from utils.raw_sequences_factory import generate_raw_multinomial_sequences
from sequence_multinomial import MultinomialSequence, MultinomialBatchData

SEQUENCES_NUMBER = (30, 50, 100)
SEQUENCES_LEN_INTERVALS = ((100, 250), (500, 750), (2500, 3750))
W = (10, 50, 250)


def measure_AJI(predicted_positions: List[int], real_positions: List[int], w: int) -> float:
    """Averaged Jaccard Index across all sequences."""
    scores = []
    for pred, real in zip(predicted_positions, real_positions):
        pred_set = set(range(pred, pred + w))
        real_set = set(range(real, real + w))
        intersection = len(pred_set & real_set)
        union = len(pred_set | real_set)
        scores.append(intersection / union if union > 0 else 0.0)
    return float(np.mean(scores))


def measure_PPV(predicted_positions: List[int], real_positions: List[int], w: int) -> float:
    """Positive Predictive Value: fraction of predicted positions that are truly in the motif."""
    true_positives = 0
    total_predicted = 0
    for pred, real in zip(predicted_positions, real_positions):
        pred_set = set(range(pred, pred + w))
        real_set = set(range(real, real + w))
        true_positives += len(pred_set & real_set)
        total_predicted += len(pred_set)
    return true_positives / total_predicted if total_predicted > 0 else 0.0


def plot_metrics(all_metrics: List[Dict], title: str):
    """Plot AJI and PPV over Gibbs iterations for a single batch."""
    iterations = [m["iteration"] for m in all_metrics]
    aji_values = [m["AJI"] for m in all_metrics]
    ppv_values = [m["PPV"] for m in all_metrics]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    ax1.save_plot(iterations, aji_values, color="steelblue", linewidth=1.5)
    ax1.set_ylabel("AJI")
    ax1.set_ylim(0, 1)
    ax1.grid(True, alpha=0.3)

    ax2.save_plot(iterations, ppv_values, color="tomato", linewidth=1.5)
    ax2.set_ylabel("PPV")
    ax2.set_xlabel("Gibbs Iteration")
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{title.replace(' ', '_')}.png", dpi=150)
    plt.show()


ctn = 0
if __name__ == "__main__":
    batch_id = 0
    for sequence_number in SEQUENCES_NUMBER:
        for w, len_intervals in zip(W, SEQUENCES_LEN_INTERVALS):
            raw_sequences, positions_target, _theta = generate_raw_multinomial_sequences(sequence_number, len_intervals,
                                                                                         w)

            # Create real Sequences
            batch_data = MultinomialBatchData(w)
            sequences = [MultinomialSequence(r_seq, batch_data) for r_seq in raw_sequences]
            batch_data.sequences = sequences
            MultinomialSequence.init_weights(batch_data)

            metrics_log: List[Dict] = []

            ctn = 0


            # Init gibbs loop
            def register_current_AJI_PPV(i):
                if i % 1 != 0:
                    return False

                if i % 200 == 0:
                    print(batch_data.theta - np.array(_theta))

                predicted_positions = [seq.motif_position for seq in sequences]
                aji = measure_AJI(predicted_positions, positions_target, w)
                ppv = measure_PPV(predicted_positions, positions_target, w)
                metrics_log.append({"iteration": i, "AJI": aji, "PPV": ppv})
                print_positions_diff(predicted_positions, positions_target)
                global ctn
                if ppv == 1:
                    ctn += 1
                if ctn == 50:
                    return True
                return False


            gibbs_loop(batch_data, register_current_AJI_PPV, 5_00)

            print(batch_data.theta - np.array(_theta))
            print(_theta)
            print(batch_data.background_model)

            plot_metrics(metrics_log, f"Batch {batch_id} — N={sequence_number}, W={w}, len={len_intervals}")

            # plot
            batch_id += 1
