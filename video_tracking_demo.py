import imageio
import numpy as np
import matplotlib.pyplot as plt
from skimage.color import rgb2gray
from skimage.filters import threshold_otsu

video = imageio.get_reader("vtest.avi")    

background = None
centroids = []
frames = []

for frame in video:
    
    gray = rgb2gray(frame)

    if background is None:
        background = gray
        continue

    # background subtraction
    diff = np.abs(gray - background)

    thresh = threshold_otsu(diff)
    mask = diff > thresh

    ys, xs = np.where(mask)

    if len(xs) > 0:
        cx = xs.mean()
        cy = ys.mean()
        centroids.append((cx, cy))
    else:
        centroids.append((None, None))

    frames.append(mask)

fig, ax = plt.subplots()

def update(i):
    
    ax.clear()
    ax.imshow(frames[i], cmap="gray")

    cx, cy = centroids[i]

    if cx is not None:
        ax.scatter(cx, cy, color="red", s=50)

        xs = [c[0] for c in centroids[:i] if c[0] is not None]
        ys = [c[1] for c in centroids[:i] if c[1] is not None]

        ax.plot(xs, ys, "r")

import matplotlib.animation as animation

ani = animation.FuncAnimation(fig, update, frames=len(frames), interval=40)

plt.show()
