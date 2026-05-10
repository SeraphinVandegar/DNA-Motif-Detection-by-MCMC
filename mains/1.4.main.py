"""
Générez une réalisation aléatoire de longueur T de la chaîne de Markov en démar-
rant d’une lettre choisie arbitrairement. Calculez pour chaque lettre le nombre de fois
qu’elle apparaît dans la réalisation divisé par la longueur de la réalisation. Observez
l’évolution de ces valeurs pour chaque lettre lorsque T croît. Que concluez-vous de cette
expérience? Reliez ce résultat à la théorie.
---
Les valeurs mesurées pour chaque état tendent vers la distribution stationnaire établie précédemment,
 ce qui est absolument logique et attendu.
"""
from random import randint

import numpy

from Domain.SEQUENCES import SEQ_1
from Domain.STATES import STATES, STATES_INVERSED
from Domain.Likelihood import Likelihood

from Domain.frequencyPlotter import StateFrequencyPlotter

if __name__ == "__main__":
    v = Likelihood(STATES, SEQ_1)
    seq = list(STATES.keys())[randint(0, len(STATES) - 1)]

    sfp = StateFrequencyPlotter(STATES)

    for _ in range(20000):
        c = STATES[seq[-1]]
        new_state = STATES_INVERSED[v.pull_next_state(c)]
        sfp.increment_state(new_state)
        seq += new_state

    sfp.plot("STATES")

    sfp2 = StateFrequencyPlotter(STATES)

    for _ in range(100):
        c = STATES[seq[-1]]
        new_state = STATES_INVERSED[v.pull_next_state(c)]
        sfp2.increment_state(new_state)
        seq += new_state

    sfp2.plot("STATE")
