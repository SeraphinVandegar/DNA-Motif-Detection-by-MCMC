from random import randint

import numpy as np
from numpy import dtype, float64, ndarray


def generate_theta(w) -> ndarray[tuple[int, int] | tuple[int, ...], dtype[float64]]:
    theta = np.zeros((w, 4))
    for i in range(w):
        theta[i] = np.random.dirichlet([
            np.random.randint(1, 1_000) / 1000,
            np.random.randint(1, 1_000) / 1000,
            np.random.randint(1, 1_000) / 1000,
            np.random.randint(1, 1_000) / 1000
        ])
    return theta


def load_raw_sequences_from_file(path):
    STATES = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    sequences = []
    for line in open(path).read().splitlines():
        if line[0] == '>':
            continue
        sequences.append(([STATES[c] for c in line]))
    return sequences


def generate_multinomial_bg_seq(len_range):
    phi = np.random.rand(4)
    phi /= np.sum(phi)
    seq = []
    seq_len = randint(len_range[0], len_range[1])
    for _ in range(seq_len):
        seq.append(np.random.choice(4, p=phi))
    return seq


def generate_MC_bg_seq(len_range):
    P = np.random.rand(4, 4)
    seq = [np.random.randint(0, 4)]
    P /= np.sum(P, axis=1, keepdims=True)
    seq_len = randint(len_range[0], len_range[1])
    for i in range(seq_len - 1):
        seq.append(np.random.choice(4, p=P[seq[i]]))
    return seq


def add_motif_to_raw_sequence(Theta, seq, w):
    possible_motif_positions = [pos for pos in range(len(seq) - w + 1)]
    motif_position = np.random.choice(possible_motif_positions)
    for j in range(w):
        seq[j + motif_position] = np.random.choice(4, p=Theta[j])
    return motif_position


def generate_raw_multinomial_sequences(sequence_number, len_range, w):
    """
    :return: the generated sequences and the corresponding positions where the motif are to be found.
    """
    theta = generate_theta(w)

    sequences = []
    positions = []
    for _ in range(sequence_number):
        seq = generate_multinomial_bg_seq(len_range)
        position = add_motif_to_raw_sequence(theta, seq, w)
        positions.append(position)
        sequences.append(seq)

    return sequences, positions, theta


def generate_raw_markov_sequences(sequence_number, len_range, w):
    """
    :return: the generated sequences and the corresponding positions where the motif are to be found.
    """
    theta = generate_theta(w)

    sequences = []
    positions = []
    for _ in range(sequence_number):
        seq = generate_MC_bg_seq(len_range)  # generate_multinomial_bg_seq(len_range)
        position = add_motif_to_raw_sequence(theta, seq, w)
        positions.append(position)
        sequences.append(seq)

    return sequences, positions, theta
