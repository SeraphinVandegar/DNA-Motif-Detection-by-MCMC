from abc import ABC, abstractmethod

import numpy as np

from batch_data_interface import BatchData


class Sequence(ABC):

    def __init__(self, sequence, batch_data: BatchData, position=None):
        self.sequence = sequence
        self.possible_motif_positions = [pos for pos in range(len(self) - batch_data.w + 1)]
        if position is None:
            self.motif_position = np.random.choice(self.possible_motif_positions)
        else:
            self.motif_position = position
        self.batch_data = batch_data

    def __getitem__(self, index):
        return self.sequence[index]

    def __len__(self):
        return len(self.sequence)

    def motif_positions_range(self):
        for i in range(self.batch_data.w):
            yield i + self.motif_position

    def enumerate_motif_positions(self):
        return enumerate(self.motif_positions_range())

    def set_motif_position(self, position):
        self.remove_dirchlet_weights_from_current_position()
        self.add_background_weights_from_current_position()

        self.motif_position = position

        self.add_dirchlet_weights_from_current_position()
        self.remove_background_weights_from_current_position()

    def add_dirchlet_weights_from_current_position(self):
        for i, m_pos in self.enumerate_motif_positions():
            self.batch_data.dirichlet_weights[i, self[m_pos]] += 1

    def remove_dirchlet_weights_from_current_position(self):
        for i, m_pos in self.enumerate_motif_positions():
            self.batch_data.dirichlet_weights[i, self[m_pos]] -= 1

    @abstractmethod
    def add_background_weights_from_current_position(self):
        pass

    @abstractmethod
    def remove_background_weights_from_current_position(self):
        pass

    @abstractmethod
    def update_motif_position(self):
        pass

    @abstractmethod
    def update_theta(self):
        pass
