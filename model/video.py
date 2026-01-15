import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.transforms import Affine2D
from matplotlib.animation import FuncAnimation
SI = '2-3'
STEP = 1000
TOTAL_STEP = 150000

color_list = []

fig = plt.figure(figsize=(8,8))

def update(frame):
    fig.clf()
    ax = fig.add_subplot(111)
    ax.cla()

    x = []
    y = []
    th = []
    l = []

    nu = np.load(f'model/new_simulation{SI}/nu{frame*STEP}.npy')
    cax = ax.imshow(nu, cmap='copper', origin='lower', vmin=0, vmax=3)
    fig.colorbar(cax, ax=ax, shrink=0.765)

    with open(f'model/new_simulation{SI}/p{frame*STEP}.txt', 'r') as f:
        for line in f:
            values = line.strip().split(',')
            if float(values[3]) <= 0.0:
                break
            x.append(float(values[0]))
            y.append(float(values[1]))
            th.append(float(values[2]))
            l.append(float(values[3]))
    
    while len(color_list) < len(x):
        clr = np.random.rand(3,)
        if clr[0]+clr[1]+clr[2]<1:
            continue
        color_list.append(clr)

    for xi, yi, thi, li, clr in zip(x, y, th, l, color_list):
        rect = Rectangle((-li/2, -0.5), li, 1, color=clr, fill=True)
        trans = Affine2D().rotate(thi).translate(xi, yi) + ax.transData
        rect.set_transform(trans)

        c1 = Circle((xi+li/2.0*np.cos(thi), yi+li/2.0*np.sin(thi)), radius=0.5, color=clr, fill=True)
        c2 = Circle((xi-li/2.0*np.cos(thi), yi-li/2.0*np.sin(thi)), radius=0.5, color=clr, fill=True)

        ax.add_patch(rect)
        ax.add_patch(c1)
        ax.add_patch(c2)

    # ax.set_xlim(160, 350)
    # ax.set_ylim(160, 350)

    ax.set_title(f'time: {frame*STEP/10000:.1f}h    cell_num:{len(x)}')
    fig.tight_layout()

    print(frame)

    return cax

ani = FuncAnimation(fig, update, frames=TOTAL_STEP//STEP+1, repeat=False, interval=10)
# plt.show()
ani.save(f'model/new_simulation{SI}/_video.mp4', fps=20, dpi=400)