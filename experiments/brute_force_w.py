from gibbs_loop import gibbs_loop
from utils.raw_sequences_factory import load_raw_sequences_from_file
from sequence_multinomial import MultinomialBatchData
from utils.utils import (overall_log_likelihood, save_positions_with_highest_likelihood)

if __name__ == "__main__":
    for w in range(17, 30):
        batch_data = MultinomialBatchData(w, load_raw_sequences_from_file(
            "sequences/sequences-reel-competition.txt"))

        def get_prefix():
            return f"{overall_log_likelihood(batch_data.sequences) / w:05.5f}"

        def loop_callback(i):
            save_positions_with_highest_likelihood(batch_data, f"results/0.5_brute_force_reel_multinomial/{w}", get_prefix)
            if i % 100 == 0:
                print(overall_log_likelihood(batch_data.sequences), i, w)
            return False

        gibbs_loop(batch_data, loop_callback, gibs_iteration=5_000)
