import sys, numpy as np
from depth_poly import coeffs
for (name, n, t, F) in [("Hamming(7,4)", 7, 1, 32), ("BCH(15,11)", 15, 1, 12), ("BCH(15,7)", 15, 2, 18), ("Golay(23,12)", 23, 3, 11)]:
    for L in (64, 256, 1024):
        A, lam = coeffs(n, t, [1] * (F - 1), L)
        Ds = np.arange(F, 2049, F)
        f = 1 - np.polyval(A[::-1], lam ** (Ds - F + 1.0))
        k = int(np.argmax(f))
        best = "D=F" if f[0] <= f[-1] else f"D={Ds[-1]}"
        print(f"{name} & {L} & {100*f[0]:.2f} & {100*f[k]:.2f} ({Ds[k]}) & {100*f[-1]:.2f} ({Ds[-1]}) & {best} \\\\")
