"""An RF-driven electrode.

A boundary value given as an expression of time: an electrode at 450 V amplitude and 13.56 MHz,
evaluated over two periods with `SymbolicSpaceFunction`. The figure appears below the source.
"""

import matplotlib.pyplot as plt
import numpy as np

from plasma_params import SymbolicSpaceFunction

frequency = 13.56e6
voltage = SymbolicSpaceFunction(f"450 * sin(2 * pi * {frequency} * t)", "V")
t = np.linspace(0.0, 2.0 / frequency, 400)

fig, ax = plt.subplots()
ax.plot(t * 1e9, voltage.evaluate(t=t))
ax.set(xlabel="t [ns]", ylabel="potential [V]", title="RF electrode")
ax.grid(True)
