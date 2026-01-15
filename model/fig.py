import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.transforms import Affine2D

SI = '1-2'
STEP = 250000
unit = 1.0
color_list = []

x = []
y = []
th = []
l = []

nu = np.load(f'model/new_simulation{SI}/nu{STEP}.npy')
with open(f'model/new_simulation{SI}/p{STEP}.txt', 'r') as f:
    for line in f:
        values = line.strip().split(',')
        if float(values[3]) <= 0.0:
            break
        x.append(float(values[0])/unit)
        y.append(float(values[1])/unit)
        th.append(float(values[2]))
        l.append(float(values[3])/unit)

        color_list.append(np.random.rand(3,))


fig = plt.figure(figsize=(6,6))
ax = fig.add_subplot(111)

ax.imshow(nu, cmap='copper', origin='lower')
ax.set_title(f'time: {STEP/10000:.1f}h    cell_num:{len(x)}')

for xi, yi, thi, li, clr in zip(x, y, th, l, color_list):
    rect = Rectangle((-li/2, -0.5/unit), li, 1/unit, color=clr, fill=True)
    trans = Affine2D().rotate(thi).translate(xi, yi) + ax.transData
    rect.set_transform(trans)

    c1 = Circle((xi+li/2.0*np.cos(thi), yi+li/2.0*np.sin(thi)), radius=0.5/unit, color=clr, fill=True)
    c2 = Circle((xi-li/2.0*np.cos(thi), yi-li/2.0*np.sin(thi)), radius=0.5/unit, color=clr, fill=True)

    ax.add_patch(rect)
    ax.add_patch(c1)
    ax.add_patch(c2)


plt.show()
