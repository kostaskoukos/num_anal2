import numpy as np


def int_simpson(f, a=0, b=np.pi / 2, n=11):
    points = np.linspace(a, b, n)
    h = (b - a) / (n - 1)
    return (
        h
        / 3
        * (
            f(a)
            + 4 * sum(f(points[1 : n - 1 : 2]))
            + 2 * sum(f(points[2 : n - 1 : 2]))
            + f(b)
        )
    )


def int_trap(f, a=0, b=np.pi / 2, n=11):
    points = np.linspace(a, b, n)
    h = (b - a) / (n - 1)
    return h / 2 * (f(a) + 2 * sum(f(points[1 : n - 1])) + f(b))


f = np.sin

simpson = int_simpson(f)
print(f"Simpson approximation: {simpson}")
print(f"    absolute error = {abs(simpson - 1)}")
print(f"    relative error ≈ {abs((simpson - 1) / simpson):.10%}")

trap = int_trap(f)
print(f"Trapezoid approximation: {trap}")
print(f"    absolute error = {abs(trap - 1)}")
print(f"    relative error ≈ {abs((trap - 1) / trap):.10%}")
