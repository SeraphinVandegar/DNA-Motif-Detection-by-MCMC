from abc import ABC, abstractmethod


class BatchData(ABC):

    def __init__(self):
        # values to be overwritten
        self.theta = None
        self.dirichlet_weights = None

        self.background_model = None
        self.background_weights = None

        self.sequences = None
        self.w = None

    @abstractmethod
    def update_params(self):
        pass
