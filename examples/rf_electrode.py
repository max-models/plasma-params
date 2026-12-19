"""An RF-driven electrode.

A boundary value given as a Python function of time: an electrode at 450 V amplitude and
13.56 MHz, evaluated over two periods with `Dirichlet`. The figure appears below the source.
"""

import matplotlib.pyplot as plt
import numpy as np

from plasma_params import Dirichlet


def rf_voltage(x: float, y: float, z: float, t: float) -> float:
    """A 450 V, 13.56 MHz RF electrode, with its constants inside."""
    return 450.0 * np.sin(2.0 * np.pi * 13.56e6 * t)


frequency = 13.56e6
voltage = Dirichlet(rf_voltage)
t = np.linspace(0.0, 2.0 / frequency, 400)

fig, ax = plt.subplots()
ax.plot(t * 1e9, voltage.evaluate(t=t))
ax.set(xlabel="t [ns]", ylabel="potential [V]", title="RF electrode")
ax.grid(True)
