"""An RF-driven electrode.

A boundary value given as a typed `RF` waveform: an electrode at 450 V amplitude and
13.56 MHz, evaluated over two periods with `Dirichlet`. The figure appears below the source.
"""

import matplotlib.pyplot as plt
import numpy as np

from plasma_params import RF, Dirichlet

frequency = 13.56e6
voltage = Dirichlet(RF(amplitude=450.0, frequency=frequency, phase=0.0))
t = np.linspace(0.0, 2.0 / frequency, 400)

fig, ax = plt.subplots()
ax.plot(t * 1e9, voltage.evaluate(t=t))
ax.set(xlabel="t [ns]", ylabel="potential [V]", title="RF electrode")
ax.grid(True)
