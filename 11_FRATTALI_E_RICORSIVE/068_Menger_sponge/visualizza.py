from __future__ import annotations

"""
visualizza.py per Menger sponge

Uso dalla cartella 068_Menger_sponge:
    python .\visualizza.py
    python .\visualizza.py --level 3

Livelli consigliati:
    1 = leggero
    2 = buono
    3 = più pesante
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt


def menger_voxels(level: int) -> np.ndarray:
    """
    Genera una matrice booleana 3D.
    True = cubo presente
    False = cubo rimosso
    """
    if level < 0:
        raise ValueError("level deve essere >= 0")

    size = 3 ** level
    voxels = np.ones((size, size, size), dtype=bool)

    for x in range(size):
        for y in range(size):
            for z in range(size):
                a, b, c = x, y, z

                for _ in range(level):
                    # coordinate nella griglia 3x3x3 del livello corrente
                    cx = a % 3
                    cy = b % 3
                    cz = c % 3

                    # rimuovi il centro e i centri delle facce
                    if [cx, cy, cz].count(1) >= 2:
                        voxels[x, y, z] = False
                        break

                    a //= 3
                    b //= 3
                    c //= 3

    return voxels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", type=int, default=2)
    args = parser.parse_args()

    voxels = menger_voxels(args.level)

    print("=" * 60)
    print("FORMA: Menger sponge")
    print("TIPO: frattale ricorsivo / voxel")
    print(f"LIVELLO: {args.level}")
    print(f"GRIGLIA: {voxels.shape[0]} x {voxels.shape[1]} x {voxels.shape[2]}")
    print(f"CUBI PRESENTI: {voxels.sum()}")
    print("=" * 60)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.voxels(voxels, edgecolor="k", linewidth=0.15)

    ax.set_title(f"Menger sponge - livello {args.level}")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    ax.set_box_aspect([1, 1, 1])
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
