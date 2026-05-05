import matplotlib.pyplot as plt
import numpy as np

theta = np.linspace(0, 2*np.pi, 500)

r1 = 3 - 2*np.cos(theta)
r2 = 4 + 3*np.sin(theta)

fig, (ax1, ax2) = plt.subplots(1, 2, subplot_kw={'projection':'polar'})

ax1.plot(theta, r1, color='blue')
ax1.set_title('r = 3 - 2*cos(θ)')
ax1.grid(True)

ax2.plot(theta, r2, color='red')
ax2.set_title('r = 4 + 3*sin(θ)')
ax2.grid(True)

plt.show()