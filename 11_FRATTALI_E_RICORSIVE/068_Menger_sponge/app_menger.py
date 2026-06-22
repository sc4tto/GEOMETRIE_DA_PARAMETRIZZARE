from __future__ import annotations

"""
app_menger.py

Interfaccia Streamlit per esplorare il Menger sponge e alcune varianti.

Uso:
    streamlit run app_menger.py

Installazione:
    pip install streamlit plotly numpy

Parametri principali:
- level: profondità ricorsiva
- remove_threshold:
    1 = forma molto svuotata
    2 = Menger classico
    3 = rimuove solo i centri interni
- scale_x, scale_y, scale_z: deformazione anisotropa
- show_edges: mostra/nasconde spigoli
"""

import io
from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go
import streamlit as st


@dataclass
class MeshData:
    vertices: np.ndarray
    faces: np.ndarray


def menger_voxels(level: int, remove_threshold: int = 2) -> np.ndarray:
    """
    Genera matrice booleana 3D:
    True  = cubo presente
    False = cubo rimosso

    Regola:
    a ogni livello, guardiamo la posizione locale nella griglia 3x3x3.
    Se almeno remove_threshold coordinate locali sono centrali, rimuoviamo il cubo.

    remove_threshold = 2 produce il Menger classico.
    """
    if level < 0:
        raise ValueError("level deve essere >= 0")

    if remove_threshold < 1 or remove_threshold > 3:
        raise ValueError("remove_threshold deve essere 1, 2 o 3")

    size = 3 ** level
    voxels = np.ones((size, size, size), dtype=bool)

    for x in range(size):
        for y in range(size):
            for z in range(size):
                a, b, c = x, y, z

                for _ in range(level):
                    cx = a % 3
                    cy = b % 3
                    cz = c % 3

                    if [cx, cy, cz].count(1) >= remove_threshold:
                        voxels[x, y, z] = False
                        break

                    a //= 3
                    b //= 3
                    c //= 3

    return voxels


def voxels_to_surface_mesh(
    voxels: np.ndarray,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    scale_z: float = 1.0,
) -> MeshData:
    """
    Converte i voxel pieni in una mesh superficiale.
    Genera solo le facce esterne, così la visualizzazione è più leggera.
    """
    sx, sy, sz = voxels.shape
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []

    def occupied(i: int, j: int, k: int) -> bool:
        if i < 0 or j < 0 or k < 0 or i >= sx or j >= sy or k >= sz:
            return False
        return bool(voxels[i, j, k])

    def add_quad(corners: list[tuple[float, float, float]]) -> None:
        base = len(vertices)
        vertices.extend(corners)
        faces.append((base + 0, base + 1, base + 2))
        faces.append((base + 0, base + 2, base + 3))

    # centriamo la forma intorno all'origine
    ox, oy, oz = sx / 2, sy / 2, sz / 2

    def P(x: float, y: float, z: float) -> tuple[float, float, float]:
        return (
            (x - ox) / sx * scale_x,
            (y - oy) / sy * scale_y,
            (z - oz) / sz * scale_z,
        )

    for i in range(sx):
        for j in range(sy):
            for k in range(sz):
                if not voxels[i, j, k]:
                    continue

                x0, x1 = i, i + 1
                y0, y1 = j, j + 1
                z0, z1 = k, k + 1

                # -X
                if not occupied(i - 1, j, k):
                    add_quad([P(x0, y0, z0), P(x0, y0, z1), P(x0, y1, z1), P(x0, y1, z0)])

                # +X
                if not occupied(i + 1, j, k):
                    add_quad([P(x1, y0, z0), P(x1, y1, z0), P(x1, y1, z1), P(x1, y0, z1)])

                # -Y
                if not occupied(i, j - 1, k):
                    add_quad([P(x0, y0, z0), P(x1, y0, z0), P(x1, y0, z1), P(x0, y0, z1)])

                # +Y
                if not occupied(i, j + 1, k):
                    add_quad([P(x0, y1, z0), P(x0, y1, z1), P(x1, y1, z1), P(x1, y1, z0)])

                # -Z
                if not occupied(i, j, k - 1):
                    add_quad([P(x0, y0, z0), P(x0, y1, z0), P(x1, y1, z0), P(x1, y0, z0)])

                # +Z
                if not occupied(i, j, k + 1):
                    add_quad([P(x0, y0, z1), P(x1, y0, z1), P(x1, y1, z1), P(x0, y1, z1)])

    return MeshData(
        vertices=np.array(vertices, dtype=float),
        faces=np.array(faces, dtype=int),
    )


def mesh_to_obj(mesh: MeshData) -> str:
    """
    Esporta la mesh in formato OBJ testuale.
    """
    out = io.StringIO()

    for v in mesh.vertices:
        out.write(f"v {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}\n")

    for f in mesh.faces:
        # OBJ usa indici da 1
        out.write(f"f {f[0] + 1} {f[1] + 1} {f[2] + 1}\n")

    return out.getvalue()


def make_figure(mesh: MeshData, show_edges: bool, opacity: float) -> go.Figure:
    v = mesh.vertices
    f = mesh.faces

    fig = go.Figure()

    fig.add_trace(
        go.Mesh3d(
            x=v[:, 0],
            y=v[:, 1],
            z=v[:, 2],
            i=f[:, 0],
            j=f[:, 1],
            k=f[:, 2],
            opacity=opacity,
            intensity=v[:, 2],
            colorscale="Viridis",
            showscale=False,
            flatshading=True,
        )
    )

    if show_edges:
        # linee degli spigoli triangolari
        xe, ye, ze = [], [], []

        for tri in f:
            pts = v[list(tri)]
            closed = np.vstack([pts, pts[0]])
            xe += list(closed[:, 0]) + [None]
            ye += list(closed[:, 1]) + [None]
            ze += list(closed[:, 2]) + [None]

        fig.add_trace(
            go.Scatter3d(
                x=xe,
                y=ye,
                z=ze,
                mode="lines",
                line=dict(width=1, color="black"),
                showlegend=False,
            )
        )

    fig.update_layout(
        scene=dict(
            aspectmode="data",
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
        ),
        margin=dict(l=0, r=0, b=0, t=35),
    )

    return fig


def main() -> None:
    st.set_page_config(page_title="Menger Sponge Generator", layout="wide")

    st.title("Menger sponge — schema generativo")
    st.caption("Frattale ricorsivo basato su suddivisione 3×3×3 e regole di rimozione.")

    with st.sidebar:
        st.header("Parametri")

        level = st.slider(
            "Livello ricorsivo",
            min_value=0,
            max_value=3,
            value=2,
            step=1,
            help="Più alto = più dettagli, ma più pesante.",
        )

        remove_threshold = st.slider(
            "Soglia di rimozione",
            min_value=1,
            max_value=3,
            value=2,
            step=1,
            help="2 = Menger classico. 1 svuota molto. 3 rimuove solo centri interni.",
        )

        st.divider()

        scale_x = st.slider("Scala X", 0.2, 3.0, 1.0, 0.1)
        scale_y = st.slider("Scala Y", 0.2, 3.0, 1.0, 0.1)
        scale_z = st.slider("Scala Z", 0.2, 3.0, 1.0, 0.1)

        st.divider()

        show_edges = st.checkbox("Mostra spigoli", value=False)
        opacity = st.slider("Opacità", 0.15, 1.0, 1.0, 0.05)

    voxels = menger_voxels(level=level, remove_threshold=remove_threshold)
    mesh = voxels_to_surface_mesh(
        voxels,
        scale_x=scale_x,
        scale_y=scale_y,
        scale_z=scale_z,
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Griglia", f"{voxels.shape[0]}³")
    col2.metric("Cubi presenti", f"{int(voxels.sum())}")
    col3.metric("Vertici mesh", f"{len(mesh.vertices)}")
    col4.metric("Triangoli mesh", f"{len(mesh.faces)}")

    fig = make_figure(mesh, show_edges=show_edges, opacity=opacity)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Interpretazione dei parametri")

    if remove_threshold == 1:
        st.write(
            "La soglia 1 rimuove ogni cella che passa per una posizione centrale. "
            "La forma diventa molto rarefatta."
        )
    elif remove_threshold == 2:
        st.write(
            "La soglia 2 è la regola classica del Menger sponge: "
            "rimuove il centro e i centri delle facce a ogni iterazione."
        )
    else:
        st.write(
            "La soglia 3 rimuove solo le celle che sono centrali in tutte e tre le direzioni. "
            "La forma resta molto più piena."
        )

    obj_text = mesh_to_obj(mesh)

    st.download_button(
        "Scarica OBJ della variante corrente",
        data=obj_text,
        file_name=f"menger_level_{level}_threshold_{remove_threshold}.obj",
        mime="text/plain",
    )


if __name__ == "__main__":
    main()
