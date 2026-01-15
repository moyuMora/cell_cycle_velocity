import cupy as cp
import numpy as np

a = [1, 2]

def f(a):
    a[1] = 3

f(a)
print(a)