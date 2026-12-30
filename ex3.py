import numpy as np
from numpy.polynomial import Polynomial


def solve(A, b):
    n = A.shape[1]
    A = A.astype(float, copy=True)
    b = b.astype(float, copy=True)
    x = np.zeros(n)

    for j in range(n):
        pivot = j + np.argmax(np.abs(A[j:, j]))

        if np.isclose(A[pivot, j], 0):
            return None

        A[[j, pivot]] = A[[pivot, j]]
        b[[j, pivot]] = b[[pivot, j]]

        for i in range(j + 1, n):
            m = A[i, j] / A[j, j]
            A[i, :] -= m * A[j, :]
            b[i] -= m * b[j]

    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - np.dot(A[i, i + 1 :], x[i + 1 :])) / A[i, i]

    return x


def least(closes, deg=2):
    A = np.array([[x**i for i in range(deg + 1)] for x in range(len(closes))])
    b = closes

    x = solve(A.transpose() @ A, A.transpose() @ b)
    return Polynomial(x)


def plot(p2, p3, p4, closes, stock):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()

    t = np.arange(15)
    x = np.linspace(0, 14, 100)
    ax.plot(t[:10], closes[0:10], "o", label=f"{stock} closes", color="#1f2937")
    ax.plot(x, p2(x), label="deg=2 prediction", color="#2563eb")
    ax.plot(x, p3(x), label="deg=3 prediction", color="#0d9488", linestyle="--")
    ax.plot(x, p4(x), label="deg=4 prediction", color="#dc2626", linestyle="-.")
    ax.plot(t[10:], closes[10:15], "D", label=f"{stock} future", color="#d97706")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_position(("data", 0))

    ax.xaxis.set_ticks_position("bottom")
    ax.yaxis.set_ticks_position("left")
    if stock == "ΕΥΡΩΒ":
        ax.set_ylim(3, 6)

    plt.legend()
    plt.savefig(f"report/{"euro" if stock == "ΕΥΡΩΒ" else "ote"}.pdf")
    plt.show()


# 0:10 => known, 10:15 => to be predicted
closes_ote = np.array(
    [
        19.4,
        19.41,
        19.5,
        19.5,
        19.5,
        19.35,
        19.46,
        19.10,
        19.38,
        19.14,
        19.4,
        19.41,
        19.34,
        19.45,
        19.37,
    ]
)
closes_euro = np.array(
    [
        4.584,
        4.618,
        4.817,
        4.598,
        4.430,
        4.321,
        4.445,
        4.460,
        4.445,
        4.392,
        4.439,
        4.460,
        4.516,
        4.320,
        4.4148,
    ]
)

p2_ote = least(closes_ote[:10], deg=2)
p2_euro = least(closes_euro[:10], deg=2)

p3_ote = least(closes_ote[:10], deg=3)
p3_euro = least(closes_euro[:10], deg=3)

p4_ote = least(closes_ote[:10], deg=4)
p4_euro = least(closes_euro[:10], deg=4)

t = np.arange(10, 15)

print("EUROB future:")
print(f"    deg=2: {p2_euro(t)}, error: {sum((p2_euro(t) - closes_euro[10:15])**2)}")
print(f"    deg=3: {p3_euro(t)}, error: {sum((p3_euro(t) - closes_euro[10:15])**2)}")
print(f"    deg=4: {p4_euro(t)}, error: {sum((p4_euro(t) - closes_euro[10:15])**2)}")

print("OTE future:")
print(f"    deg=2: {p2_ote(t)}, error: {sum((p2_ote(t) - closes_ote[10:15])**2)}")
print(f"    deg=3: {p3_ote(t)}, error: {sum((p3_ote(t) - closes_ote[10:15])**2)}")
print(f"    deg=4: {p4_ote(t)}, error: {sum((p4_ote(t) - closes_ote[10:15])**2)}")

plot(p2_euro, p3_euro, p4_euro, closes_euro, "ΕΥΡΩΒ")