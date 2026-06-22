from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def spow(x, p):
    # Potenza con segno, utile per superquadriche.
    return np.sign(x) * (np.abs(x) ** p)


def tube_from_curve(curve_func, radius=0.12, n=220, m=24):
    # Crea un tubo semplice attorno a una curva 3D.
    t = np.linspace(0, 2*np.pi, n)
    C = curve_func(t)

    dC = np.gradient(C, axis=1)
    T = dC / np.maximum(np.linalg.norm(dC, axis=0), 1e-9)

    ref = np.array([[0.0], [0.0], [1.0]])
    N = np.cross(T.T, ref.ravel()).T
    bad = np.linalg.norm(N, axis=0) < 1e-6

    if np.any(bad):
        ref2 = np.array([[0.0], [1.0], [0.0]])
        N[:, bad] = np.cross(T[:, bad].T, ref2.ravel()).T

    N = N / np.maximum(np.linalg.norm(N, axis=0), 1e-9)
    B = np.cross(T.T, N.T).T
    B = B / np.maximum(np.linalg.norm(B, axis=0), 1e-9)

    theta = np.linspace(0, 2*np.pi, m)
    X = np.zeros((m, n))
    Y = np.zeros((m, n))
    Z = np.zeros((m, n))

    for i, th in enumerate(theta):
        P = C + radius * (math.cos(th) * N + math.sin(th) * B)
        X[i, :] = P[0, :]
        Y[i, :] = P[1, :]
        Z[i, :] = P[2, :]

    return X, Y, Z


def surface_by_name(nome: str):
    name = nome.lower()

    u = np.linspace(0, 2*np.pi, 100)
    v = np.linspace(0, 2*np.pi, 70)
    U, V = np.meshgrid(u, v)

    # 01 classiche
    if "sfera" == name:
        U, V = np.meshgrid(np.linspace(0, 2*np.pi, 100), np.linspace(0, np.pi, 70))
        return np.sin(V)*np.cos(U), np.sin(V)*np.sin(U), np.cos(V)

    if "ellissoide" in name:
        U, V = np.meshgrid(np.linspace(0, 2*np.pi, 100), np.linspace(0, np.pi, 70))
        return 1.6*np.sin(V)*np.cos(U), 1.0*np.sin(V)*np.sin(U), 0.7*np.cos(V)

    if "cilindro" in name and "super" not in name:
        U, V = np.meshgrid(np.linspace(0, 2*np.pi, 100), np.linspace(-1.5, 1.5, 50))
        return np.cos(U), np.sin(U), V

    if "cono" == name:
        U, V = np.meshgrid(np.linspace(0, 2*np.pi, 100), np.linspace(0, 1.8, 60))
        R = 1 - V / 1.8
        return R*np.cos(U), R*np.sin(U), V

    if "piano parametrico" in name:
        U, V = np.meshgrid(np.linspace(-1, 1, 60), np.linspace(-1, 1, 60))
        return U, V, 0*U

    if "disco parametrico" in name:
        R, T = np.meshgrid(np.linspace(0, 1, 60), np.linspace(0, 2*np.pi, 100))
        return R*np.cos(T), R*np.sin(T), 0*R

    if "annulus" in name:
        R, T = np.meshgrid(np.linspace(1, 3, 60), np.linspace(0, 2*np.pi, 100))
        return R*np.cos(T), R*np.sin(T), 0*R

    if "paraboloide ellittico" in name:
        U, V = np.meshgrid(np.linspace(-1.5, 1.5, 80), np.linspace(-1.5, 1.5, 80))
        return U, V, 0.5*U**2 + 0.9*V**2

    if "paraboloide iperbolico" in name:
        U, V = np.meshgrid(np.linspace(-1.5, 1.5, 80), np.linspace(-1.5, 1.5, 80))
        return U, V, U**2 - V**2

    if "iperboloide a una falda" in name:
        U, V = np.meshgrid(np.linspace(0, 2*np.pi, 100), np.linspace(-1.3, 1.3, 70))
        return np.cosh(V)*np.cos(U), np.cosh(V)*np.sin(U), np.sinh(V)

    if "iperboloide a due falde" in name:
        U, V = np.meshgrid(np.linspace(0, 2*np.pi, 100), np.linspace(0.25, 1.3, 50))
        return np.sinh(V)*np.cos(U), np.sinh(V)*np.sin(U), np.cosh(V)

    # 02 toroidali
    if "toro standard" in name:
        R, r = 2.0, 0.55
        return (R+r*np.cos(V))*np.cos(U), (R+r*np.cos(V))*np.sin(U), r*np.sin(V)

    if "toro ellittico" in name:
        R, a, b = 2.0, 0.75, 0.35
        return (R+a*np.cos(V))*np.cos(U), (R+a*np.cos(V))*np.sin(U), b*np.sin(V)

    if "horn torus" in name:
        R, r = 1.0, 1.0
        return (R+r*np.cos(V))*np.cos(U), (R+r*np.cos(V))*np.sin(U), r*np.sin(V)

    if "spindle torus" in name:
        R, r = 0.8, 1.2
        return (R+r*np.cos(V))*np.cos(U), (R+r*np.cos(V))*np.sin(U), r*np.sin(V)

    # 03 nodi/tubi
    if "trefoil" in name:
        def c(t):
            return np.vstack([
                np.sin(t) + 2*np.sin(2*t),
                np.cos(t) - 2*np.cos(2*t),
                -np.sin(3*t),
            ])
        return tube_from_curve(c, radius=0.12)

    if "cinquefoil" in name:
        def c(t):
            p, q = 5, 2
            R, r = 2.0, 0.6
            return np.vstack([
                (R + r*np.cos(q*t))*np.cos(p*t),
                (R + r*np.cos(q*t))*np.sin(p*t),
                r*np.sin(q*t),
            ])
        return tube_from_curve(c, radius=0.10)

    if "torus knot" in name:
        def c(t):
            p, q = 3, 2
            R, r = 2.0, 0.6
            return np.vstack([
                (R + r*np.cos(q*t))*np.cos(p*t),
                (R + r*np.cos(q*t))*np.sin(p*t),
                r*np.sin(q*t),
            ])
        return tube_from_curve(c, radius=0.10)

    if "lissajous" in name:
        def c(t):
            return np.vstack([
                np.sin(3*t + 0.2),
                np.sin(4*t),
                np.sin(5*t + 0.7),
            ])
        return tube_from_curve(c, radius=0.08)

    # 04 minime
    if "catenoide" in name:
        U, V = np.meshgrid(np.linspace(0, 2*np.pi, 100), np.linspace(-1.4, 1.4, 70))
        return np.cosh(V)*np.cos(U), np.cosh(V)*np.sin(U), V

    if "elicoide" in name:
        U, V = np.meshgrid(np.linspace(0, 4*np.pi, 120), np.linspace(-1.2, 1.2, 50))
        return V*np.cos(U), V*np.sin(U), 0.25*U

    if "enneper" in name:
        U, V = np.meshgrid(np.linspace(-1.8, 1.8, 90), np.linspace(-1.8, 1.8, 90))
        X = U - (U**3)/3 + U*V**2
        Y = V - (V**3)/3 + V*U**2
        Z = U**2 - V**2
        return X, Y, Z

    if "scherk prima" in name:
        U, V = np.meshgrid(np.linspace(-1.2, 1.2, 90), np.linspace(-1.2, 1.2, 90))
        Z = np.log(np.cos(V) / np.cos(U))
        Z = np.clip(Z, -3, 3)
        return U, V, Z

    # 05 non orientabili
    if "mobius" in name or "möbius" in name:
        U, V = np.meshgrid(np.linspace(0, 2*np.pi, 140), np.linspace(-0.35, 0.35, 25))
        X = (1 + V*np.cos(U/2))*np.cos(U)
        Y = (1 + V*np.cos(U/2))*np.sin(U)
        Z = V*np.sin(U/2)
        return X, Y, Z

    if "klein" in name:
        U, V = np.meshgrid(np.linspace(0, 2*np.pi, 140), np.linspace(0, 2*np.pi, 70))
        R = 2
        X = (R + np.cos(U/2)*np.sin(V) - np.sin(U/2)*np.sin(2*V))*np.cos(U)
        Y = (R + np.cos(U/2)*np.sin(V) - np.sin(U/2)*np.sin(2*V))*np.sin(U)
        Z = np.sin(U/2)*np.sin(V) + np.cos(U/2)*np.sin(2*V)
        return X, Y, Z

    if "cross cap" in name:
        U, V = np.meshgrid(np.linspace(-1, 1, 80), np.linspace(-1, 1, 80))
        return U, U*V, V**2

    # 06 rigate
    if "plucker" in name:
        U, V = np.meshgrid(np.linspace(-2, 2, 100), np.linspace(0, 2*np.pi, 70))
        return U*np.cos(V), U*np.sin(V), np.sin(2*V)

    if "tangent developable" in name:
        U, V = np.meshgrid(np.linspace(0, 4*np.pi, 160), np.linspace(-0.5, 0.5, 25))
        Cx, Cy, Cz = np.cos(U), np.sin(U), 0.15*U
        Tx, Ty, Tz = -np.sin(U), np.cos(U), 0.15 + 0*U
        return Cx + V*Tx, Cy + V*Ty, Cz + V*Tz

    if "conoide sinusoidale" in name:
        U, V = np.meshgrid(np.linspace(-1.5, 1.5, 80), np.linspace(0, 2*np.pi, 100))
        return U*np.cos(V), U*np.sin(V), 0.4*np.sin(4*V)

    # 07 spirali
    if "dini" in name:
        U, V = np.meshgrid(np.linspace(0.15, 1.5, 70), np.linspace(0, 4*np.pi, 120))
        a, b = 1.0, 0.2
        X = a*np.cos(V)*np.sin(U)
        Y = a*np.sin(V)*np.sin(U)
        Z = a*(np.cos(U) + np.log(np.tan(U/2))) + b*V
        return X, Y, Z

    if "elicospirale" in name or "spirale" in name:
        def c(t):
            r = 0.25 + 0.05*t
            return np.vstack([r*np.cos(3*t), r*np.sin(3*t), 0.15*t])
        return tube_from_curve(c, radius=0.045, n=260)

    # 08 sferiche deformate
    if "sfera ondulata" in name or "sfera con rumore" in name or "sfera armonica" in name:
        U, V = np.meshgrid(np.linspace(0, 2*np.pi, 120), np.linspace(0, np.pi, 80))
        R = 1 + 0.18*np.sin(5*U)*np.sin(4*V)
        return R*np.sin(V)*np.cos(U), R*np.sin(V)*np.sin(U), R*np.cos(V)

    # 09 superquadriche
    if "superellissoide" in name:
        U, V = np.meshgrid(np.linspace(-np.pi, np.pi, 120), np.linspace(-np.pi/2, np.pi/2, 80))
        e1, e2 = 0.45, 0.45
        X = spow(np.cos(V), e1) * spow(np.cos(U), e2)
        Y = spow(np.cos(V), e1) * spow(np.sin(U), e2)
        Z = spow(np.sin(V), e1)
        return X, Y, Z

    if "supercilindro" in name:
        U, V = np.meshgrid(np.linspace(0, 2*np.pi, 100), np.linspace(-1.2, 1.2, 60))
        e = 0.35
        return spow(np.cos(U), e), spow(np.sin(U), e), V

    if "supertoroide" in name:
        R, r = 2.0, 0.55
        e1, e2 = 0.45, 0.45
        X = (R + r*spow(np.cos(V), e1))*spow(np.cos(U), e2)
        Y = (R + r*spow(np.cos(V), e1))*spow(np.sin(U), e2)
        Z = r*spow(np.sin(V), e1)
        return X, Y, Z

    if "superformula" in name:
        U, V = np.meshgrid(np.linspace(0, 2*np.pi, 180), np.linspace(-0.2, 0.2, 12))
        m, n1, n2, n3 = 7, 0.3, 1.7, 1.7
        r = (np.abs(np.cos(m*U/4))**n2 + np.abs(np.sin(m*U/4))**n3)**(-1/n1)
        return r*np.cos(U), r*np.sin(U), V

    # 10 singolari/implicite
    if "whitney" in name:
        U, V = np.meshgrid(np.linspace(-1, 1, 80), np.linspace(-1, 1, 80))
        return U*V, U, V**2

    if "monkey saddle" in name:
        U, V = np.meshgrid(np.linspace(-1.4, 1.4, 90), np.linspace(-1.4, 1.4, 90))
        return U, V, U**3 - 3*U*V**2

    if "metaballs" in name:
        U, V = np.meshgrid(np.linspace(-2, 2, 100), np.linspace(-2, 2, 100))
        Z = (
            np.exp(-((U+0.8)**2 + V**2)) +
            np.exp(-((U-0.8)**2 + V**2)) +
            0.7*np.exp(-(U**2 + (V-0.9)**2))
        )
        return U, V, Z

    # 12 onde/campi
    if "griglia sinusoidale" in name:
        U, V = np.meshgrid(np.linspace(-3, 3, 120), np.linspace(-3, 3, 120))
        return U, V, 0.35*np.sin(3*U)*np.cos(3*V)

    if "interferenza radiale" in name:
        U, V = np.meshgrid(np.linspace(-4, 4, 140), np.linspace(-4, 4, 140))
        R1 = np.sqrt((U+1.2)**2 + V**2)
        R2 = np.sqrt((U-1.2)**2 + V**2)
        return U, V, 0.25*np.sin(5*R1) + 0.25*np.sin(5*R2)

    if "bessel" in name:
        U, V = np.meshgrid(np.linspace(-8, 8, 140), np.linspace(-8, 8, 140))
        R = np.sqrt(U**2 + V**2) + 1e-6
        return U, V, np.sin(R) / R

    if "gaussian" in name:
        U, V = np.meshgrid(np.linspace(-3, 3, 120), np.linspace(-3, 3, 120))
        Z = (
            1.0*np.exp(-((U+1.0)**2 + (V+0.3)**2)) +
            0.8*np.exp(-((U-1.0)**2 + (V-0.5)**2)/0.4) +
            0.5*np.exp(-((U)**2 + (V-1.2)**2)/0.7)
        )
        return U, V, Z

    # 13 CAD patch dimostrative
    if "bezier" in name or "b-spline" in name or "nurbs" in name or "coons" in name:
        U, V = np.meshgrid(np.linspace(-1, 1, 80), np.linspace(-1, 1, 80))
        return U, V, 0.35*np.sin(np.pi*U)*np.sin(np.pi*V)

    # 17 tubi
    if "tube surface" in name or "pipe" in name:
        def c(t):
            return np.vstack([np.cos(t), np.sin(t), 0.25*np.sin(3*t)])
        return tube_from_curve(c, radius=0.10)

    # 18 SDF dimostrative
    if "sdf sfera" in name:
        U, V = np.meshgrid(np.linspace(0, 2*np.pi, 100), np.linspace(0, np.pi, 70))
        return np.sin(V)*np.cos(U), np.sin(V)*np.sin(U), np.cos(V)

    if "sdf toro" in name:
        R, r = 2.0, 0.55
        return (R+r*np.cos(V))*np.cos(U), (R+r*np.cos(V))*np.sin(U), r*np.sin(V)

    return None


def set_axes_equal(ax):
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])

    x_mid = sum(x_limits) / 2
    y_mid = sum(y_limits) / 2
    z_mid = sum(z_limits) / 2

    radius = max(x_range, y_range, z_range) / 2

    ax.set_xlim3d([x_mid - radius, x_mid + radius])
    ax.set_ylim3d([y_mid - radius, y_mid + radius])
    ax.set_zlim3d([z_mid - radius, z_mid + radius])


def main(shape_dir: Path):
    shape_dir = Path(shape_dir)
    metadata_path = shape_dir / "metadata.json"

    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.json non trovato in {shape_dir}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    nome = metadata.get("nome", shape_dir.name)
    categoria = metadata.get("categoria", "")
    stato = metadata.get("stato", "")

    print("=" * 72)
    print(f"FORMA: {nome}")
    print(f"CATEGORIA: {categoria}")
    print(f"STATO: {stato}")
    print("=" * 72)

    result = surface_by_name(nome)

    if result is None:
        print("Questa geometria non ha ancora una formula di visualizzazione implementata.")
        print("Il file visualizza.py esiste, ma serve compilare la formula nel viewer comune.")
        print("Cartella:", shape_dir)
        return

    X, Y, Z = result

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot_surface(
        X, Y, Z,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=True,
        alpha=0.92,
    )

    ax.set_title(nome)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    set_axes_equal(ax)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main(Path.cwd())
