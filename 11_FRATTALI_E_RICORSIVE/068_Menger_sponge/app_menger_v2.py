from __future__ import annotations

"""
app_menger_v2.py

Interfaccia Streamlit per esplorare Menger sponge e varianti generative.

Uso:
    streamlit run app_menger_v2.py

Installazione:
    pip install streamlit plotly numpy

Novità rispetto alla prima versione:
- regole di rimozione alternative
- divisione 3, 4, 5
- scala X/Y/Z
- rotazione X/Y/Z
- traslazione X/Y/Z
- tagli selettivi lungo X/Y/Z
- taglio radiale interno/esterno
- erosione/dilatazione voxel
- colore per Z, distanza, X, Y
- esportazione OBJ
- esportazione CSV vertici/facce
"""

import io
import math
from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go
import streamlit as st


@dataclass
class MeshData:
    vertices: np.ndarray
    faces: np.ndarray


# ------------------------------------------------------------
# REGOLE GENERATIVE
# ------------------------------------------------------------

def center_positions(division: int) -> set[int]:
    """
    Restituisce le posizioni considerate "centrali" nella suddivisione locale.
    division = 3 -> {1}
    division = 4 -> {1, 2}
    division = 5 -> {2}
    """
    if division % 2 == 1:
        return {division // 2}
    return {division // 2 - 1, division // 2}


def local_remove_decision(
    cx: int,
    cy: int,
    cz: int,
    division: int,
    rule: str,
    threshold: int,
) -> bool:
    """
    Decide se rimuovere una cella in base alla posizione locale
    nella griglia division x division x division.
    """
    centers = center_positions(division)
    count_center = int(cx in centers) + int(cy in centers) + int(cz in centers)

    if rule == "Menger classico / soglia":
        return count_center >= threshold

    if rule == "Solo centro interno":
        return count_center == 3

    if rule == "Solo centri delle facce":
        return count_center == 2

    if rule == "Assi centrali":
        return count_center >= 1

    if rule == "Cornice esterna":
        # Rimuove tutto ciò che non sta sulla cornice locale.
        # Conserva solo celle dove almeno una coordinata è sul bordo locale.
        on_boundary = (
            cx == 0 or cy == 0 or cz == 0 or
            cx == division - 1 or cy == division - 1 or cz == division - 1
        )
        return not on_boundary

    if rule == "Diagonali locali":
        # Conserva celle vicine alle diagonali principali del cubo locale.
        # Rimuove il resto.
        d1 = (cx == cy == cz)
        d2 = (cx == cy == division - 1 - cz)
        d3 = (cx == division - 1 - cy == cz)
        d4 = (division - 1 - cx == cy == cz)
        return not (d1 or d2 or d3 or d4)

    return count_center >= threshold


def generate_voxels(
    level: int,
    division: int,
    rule: str,
    threshold: int,
    random_remove: float,
    random_add: float,
    seed: int,
) -> np.ndarray:
    """
    Genera una matrice voxel booleana.
    True = cubo presente
    False = cubo rimosso
    """
    size = division ** level
    voxels = np.ones((size, size, size), dtype=bool)

    for x in range(size):
        for y in range(size):
            for z in range(size):
                a, b, c = x, y, z

                for _ in range(level):
                    cx = a % division
                    cy = b % division
                    cz = c % division

                    if local_remove_decision(cx, cy, cz, division, rule, threshold):
                        voxels[x, y, z] = False
                        break

                    a //= division
                    b //= division
                    c //= division

    # Varianti stocastiche dopo la generazione deterministica
    if random_remove > 0 or random_add > 0:
        rng = np.random.default_rng(seed)

        if random_remove > 0:
            remove_mask = rng.random(voxels.shape) < random_remove
            voxels[remove_mask] = False

        if random_add > 0:
            add_mask = rng.random(voxels.shape) < random_add
            voxels[add_mask] = True

    return voxels


# ------------------------------------------------------------
# OPERAZIONI MORFOLOGICHE SUI VOXEL
# ------------------------------------------------------------

def dilate_voxels(voxels: np.ndarray, iterations: int = 1) -> np.ndarray:
    out = voxels.copy()

    for _ in range(iterations):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        new = out.copy()

        for dx, dy, dz in [
            (0, 0, 0),
            (1, 0, 0), (-1, 0, 0),
            (0, 1, 0), (0, -1, 0),
            (0, 0, 1), (0, 0, -1),
        ]:
            xs = 1 + dx
            ys = 1 + dy
            zs = 1 + dz
            new |= padded[
                xs:xs + out.shape[0],
                ys:ys + out.shape[1],
                zs:zs + out.shape[2],
            ]

        out = new

    return out


def erode_voxels(voxels: np.ndarray, iterations: int = 1) -> np.ndarray:
    out = voxels.copy()

    for _ in range(iterations):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        new = out.copy()

        for dx, dy, dz in [
            (0, 0, 0),
            (1, 0, 0), (-1, 0, 0),
            (0, 1, 0), (0, -1, 0),
            (0, 0, 1), (0, 0, -1),
        ]:
            xs = 1 + dx
            ys = 1 + dy
            zs = 1 + dz
            new &= padded[
                xs:xs + out.shape[0],
                ys:ys + out.shape[1],
                zs:zs + out.shape[2],
            ]

        out = new

    return out


# ------------------------------------------------------------
# TAGLI / FILTRI
# ------------------------------------------------------------

def apply_clipping(
    voxels: np.ndarray,
    use_clip_x: bool,
    x_min: float,
    x_max: float,
    use_clip_y: bool,
    y_min: float,
    y_max: float,
    use_clip_z: bool,
    z_min: float,
    z_max: float,
    radial_mode: str,
    radial_value: float,
) -> np.ndarray:
    """
    Applica tagli selettivi nello spazio normalizzato [-0.5, 0.5].
    """
    sx, sy, sz = voxels.shape
    xs = (np.arange(sx) + 0.5) / sx - 0.5
    ys = (np.arange(sy) + 0.5) / sy - 0.5
    zs = (np.arange(sz) + 0.5) / sz - 0.5

    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    mask = np.ones_like(voxels, dtype=bool)

    if use_clip_x:
        mask &= (X >= x_min) & (X <= x_max)

    if use_clip_y:
        mask &= (Y >= y_min) & (Y <= y_max)

    if use_clip_z:
        mask &= (Z >= z_min) & (Z <= z_max)

    if radial_mode != "Nessuno":
        R = np.sqrt(X**2 + Y**2 + Z**2)

        if radial_mode == "Tieni interno":
            mask &= R <= radial_value

        if radial_mode == "Tieni esterno":
            mask &= R >= radial_value

    return voxels & mask


# ------------------------------------------------------------
# MESH
# ------------------------------------------------------------

def rotation_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    ax = math.radians(rx)
    ay = math.radians(ry)
    az = math.radians(rz)

    Rx = np.array([
        [1, 0, 0],
        [0, math.cos(ax), -math.sin(ax)],
        [0, math.sin(ax), math.cos(ax)],
    ])

    Ry = np.array([
        [math.cos(ay), 0, math.sin(ay)],
        [0, 1, 0],
        [-math.sin(ay), 0, math.cos(ay)],
    ])

    Rz = np.array([
        [math.cos(az), -math.sin(az), 0],
        [math.sin(az), math.cos(az), 0],
        [0, 0, 1],
    ])

    return Rz @ Ry @ Rx


def voxels_to_surface_mesh(
    voxels: np.ndarray,
    scale_x: float,
    scale_y: float,
    scale_z: float,
    rotate_x: float,
    rotate_y: float,
    rotate_z: float,
    move_x: float,
    move_y: float,
    move_z: float,
) -> MeshData:
    """
    Converte i voxel pieni in mesh superficiale triangolare.
    Genera solo facce esterne.
    """
    sx, sy, sz = voxels.shape
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []

    R = rotation_matrix(rotate_x, rotate_y, rotate_z)
    T = np.array([move_x, move_y, move_z], dtype=float)

    def occupied(i: int, j: int, k: int) -> bool:
        if i < 0 or j < 0 or k < 0 or i >= sx or j >= sy or k >= sz:
            return False
        return bool(voxels[i, j, k])

    ox, oy, oz = sx / 2, sy / 2, sz / 2

    def P(x: float, y: float, z: float) -> tuple[float, float, float]:
        p = np.array([
            (x - ox) / sx * scale_x,
            (y - oy) / sy * scale_y,
            (z - oz) / sz * scale_z,
        ])
        p = R @ p + T
        return float(p[0]), float(p[1]), float(p[2])

    def add_quad(corners: list[tuple[float, float, float]]) -> None:
        base = len(vertices)
        vertices.extend(corners)
        faces.append((base + 0, base + 1, base + 2))
        faces.append((base + 0, base + 2, base + 3))

    for i in range(sx):
        for j in range(sy):
            for k in range(sz):
                if not voxels[i, j, k]:
                    continue

                x0, x1 = i, i + 1
                y0, y1 = j, j + 1
                z0, z1 = k, k + 1

                if not occupied(i - 1, j, k):
                    add_quad([P(x0, y0, z0), P(x0, y0, z1), P(x0, y1, z1), P(x0, y1, z0)])
                if not occupied(i + 1, j, k):
                    add_quad([P(x1, y0, z0), P(x1, y1, z0), P(x1, y1, z1), P(x1, y0, z1)])
                if not occupied(i, j - 1, k):
                    add_quad([P(x0, y0, z0), P(x1, y0, z0), P(x1, y0, z1), P(x0, y0, z1)])
                if not occupied(i, j + 1, k):
                    add_quad([P(x0, y1, z0), P(x0, y1, z1), P(x1, y1, z1), P(x1, y1, z0)])
                if not occupied(i, j, k - 1):
                    add_quad([P(x0, y0, z0), P(x0, y1, z0), P(x1, y1, z0), P(x1, y0, z0)])
                if not occupied(i, j, k + 1):
                    add_quad([P(x0, y0, z1), P(x1, y0, z1), P(x1, y1, z1), P(x0, y1, z1)])

    if not vertices:
        return MeshData(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))

    return MeshData(
        vertices=np.array(vertices, dtype=float),
        faces=np.array(faces, dtype=int),
    )


# ------------------------------------------------------------
# EXPORT
# ------------------------------------------------------------

def mesh_to_obj(mesh: MeshData) -> str:
    out = io.StringIO()

    for v in mesh.vertices:
        out.write(f"v {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}\n")

    for f in mesh.faces:
        out.write(f"f {f[0] + 1} {f[1] + 1} {f[2] + 1}\n")

    return out.getvalue()


def vertices_csv(mesh: MeshData) -> str:
    out = io.StringIO()
    out.write("id,x,y,z\n")

    for i, v in enumerate(mesh.vertices):
        out.write(f"{i},{v[0]:.8f},{v[1]:.8f},{v[2]:.8f}\n")

    return out.getvalue()


def faces_csv(mesh: MeshData) -> str:
    out = io.StringIO()
    out.write("face_id,v0,v1,v2\n")

    for i, f in enumerate(mesh.faces):
        out.write(f"{i},{f[0]},{f[1]},{f[2]}\n")

    return out.getvalue()


# ------------------------------------------------------------
# VISUALIZZAZIONE
# ------------------------------------------------------------

def vertex_intensity(vertices: np.ndarray, mode: str) -> np.ndarray:
    if len(vertices) == 0:
        return np.array([])

    if mode == "Altezza Z":
        return vertices[:, 2]

    if mode == "Coordinata X":
        return vertices[:, 0]

    if mode == "Coordinata Y":
        return vertices[:, 1]

    if mode == "Distanza dal centro":
        return np.linalg.norm(vertices, axis=1)

    return np.zeros(len(vertices))


def make_figure(mesh: MeshData, show_edges: bool, opacity: float, color_mode: str) -> go.Figure:
    fig = go.Figure()

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        fig.update_layout(title="Nessuna geometria visibile con questi parametri")
        return fig

    v = mesh.vertices
    f = mesh.faces

    fig.add_trace(
        go.Mesh3d(
            x=v[:, 0],
            y=v[:, 1],
            z=v[:, 2],
            i=f[:, 0],
            j=f[:, 1],
            k=f[:, 2],
            opacity=opacity,
            intensity=vertex_intensity(v, color_mode),
            colorscale="Viridis",
            showscale=False,
            flatshading=True,
        )
    )

    if show_edges:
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


# ------------------------------------------------------------
# APP
# ------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="Menger Sponge Generator V2", layout="wide")

    st.title("Menger sponge — generatore parametrico V2")
    st.caption("Una forma frattale ricorsiva modificabile attraverso regole generative, tagli e trasformazioni.")

    with st.sidebar:
        st.header("1. Schema generativo")

        division = st.select_slider(
            "Suddivisione locale",
            options=[3, 4, 5],
            value=3,
            help="Il Menger classico usa 3×3×3.",
        )

        max_level = 3 if division == 3 else 2

        level = st.slider(
            "Livello ricorsivo",
            min_value=0,
            max_value=max_level,
            value=min(2, max_level),
            step=1,
        )

        rule = st.selectbox(
            "Regola di rimozione",
            [
                "Menger classico / soglia",
                "Solo centro interno",
                "Solo centri delle facce",
                "Assi centrali",
                "Cornice esterna",
                "Diagonali locali",
            ],
        )

        threshold = st.slider(
            "Soglia centri",
            min_value=1,
            max_value=3,
            value=2,
            step=1,
            disabled=(rule != "Menger classico / soglia"),
        )

        st.header("2. Random controllato")
        random_remove = st.slider("Rimozione casuale", 0.0, 0.5, 0.0, 0.01)
        random_add = st.slider("Aggiunta casuale", 0.0, 0.5, 0.0, 0.01)
        seed = st.number_input("Seed", value=1, step=1)

        st.header("3. Morfologia voxel")
        morph = st.selectbox("Operazione", ["Nessuna", "Dilata", "Erodi"])
        morph_iterations = st.slider("Iterazioni morfologiche", 0, 2, 0)

        st.header("4. Tagli selettivi")

        use_clip_x = st.checkbox("Taglia lungo X", value=False)
        x_min, x_max = st.slider("Intervallo X", -0.5, 0.5, (-0.5, 0.5), 0.01, disabled=not use_clip_x)

        use_clip_y = st.checkbox("Taglia lungo Y", value=False)
        y_min, y_max = st.slider("Intervallo Y", -0.5, 0.5, (-0.5, 0.5), 0.01, disabled=not use_clip_y)

        use_clip_z = st.checkbox("Taglia lungo Z", value=False)
        z_min, z_max = st.slider("Intervallo Z", -0.5, 0.5, (-0.5, 0.5), 0.01, disabled=not use_clip_z)

        radial_mode = st.selectbox("Taglio radiale", ["Nessuno", "Tieni interno", "Tieni esterno"])
        radial_value = st.slider("Raggio taglio", 0.0, 0.9, 0.35, 0.01, disabled=(radial_mode == "Nessuno"))

        st.header("5. Trasformazioni geometriche")

        scale_x = st.slider("Scala X", 0.2, 3.0, 1.0, 0.1)
        scale_y = st.slider("Scala Y", 0.2, 3.0, 1.0, 0.1)
        scale_z = st.slider("Scala Z", 0.2, 3.0, 1.0, 0.1)

        rotate_x = st.slider("Rotazione X", -180, 180, 0, 5)
        rotate_y = st.slider("Rotazione Y", -180, 180, 0, 5)
        rotate_z = st.slider("Rotazione Z", -180, 180, 0, 5)

        move_x = st.slider("Traslazione X", -2.0, 2.0, 0.0, 0.05)
        move_y = st.slider("Traslazione Y", -2.0, 2.0, 0.0, 0.05)
        move_z = st.slider("Traslazione Z", -2.0, 2.0, 0.0, 0.05)

        st.header("6. Visualizzazione")
        show_edges = st.checkbox("Mostra spigoli", value=False)
        opacity = st.slider("Opacità", 0.15, 1.0, 1.0, 0.05)
        color_mode = st.selectbox(
            "Colore",
            ["Altezza Z", "Distanza dal centro", "Coordinata X", "Coordinata Y", "Uniforme"],
        )

    voxels = generate_voxels(
        level=level,
        division=division,
        rule=rule,
        threshold=threshold,
        random_remove=random_remove,
        random_add=random_add,
        seed=int(seed),
    )

    voxels = apply_clipping(
        voxels,
        use_clip_x=use_clip_x,
        x_min=x_min,
        x_max=x_max,
        use_clip_y=use_clip_y,
        y_min=y_min,
        y_max=y_max,
        use_clip_z=use_clip_z,
        z_min=z_min,
        z_max=z_max,
        radial_mode=radial_mode,
        radial_value=radial_value,
    )

    if morph == "Dilata" and morph_iterations > 0:
        voxels = dilate_voxels(voxels, morph_iterations)

    if morph == "Erodi" and morph_iterations > 0:
        voxels = erode_voxels(voxels, morph_iterations)

    mesh = voxels_to_surface_mesh(
        voxels,
        scale_x=scale_x,
        scale_y=scale_y,
        scale_z=scale_z,
        rotate_x=rotate_x,
        rotate_y=rotate_y,
        rotate_z=rotate_z,
        move_x=move_x,
        move_y=move_y,
        move_z=move_z,
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Griglia", f"{voxels.shape[0]}³")
    col2.metric("Cubi presenti", f"{int(voxels.sum())}")
    col3.metric("Vertici mesh", f"{len(mesh.vertices)}")
    col4.metric("Triangoli mesh", f"{len(mesh.faces)}")

    fig = make_figure(mesh, show_edges=show_edges, opacity=opacity, color_mode=color_mode)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Leggi interpretazione della regola"):
        st.write(f"**Regola attiva:** {rule}")

        if rule == "Menger classico / soglia":
            st.write(
                "Rimuove le celle in cui un certo numero di coordinate locali cade nella posizione centrale. "
                "Con divisione 3 e soglia 2 ottieni il Menger classico."
            )
        elif rule == "Solo centro interno":
            st.write("Rimuove solo il cubo centrale di ogni suddivisione locale.")
        elif rule == "Solo centri delle facce":
            st.write("Rimuove i centri delle facce, ma non necessariamente il centro interno.")
        elif rule == "Assi centrali":
            st.write("Rimuove qualunque cella che attraversa un asse centrale locale. È una regola molto aggressiva.")
        elif rule == "Cornice esterna":
            st.write("Conserva soprattutto la cornice esterna di ogni suddivisione.")
        elif rule == "Diagonali locali":
            st.write("Conserva solo celle vicine alle diagonali locali del cubo.")

    st.subheader("Esportazione")

    obj_text = mesh_to_obj(mesh)
    v_csv = vertices_csv(mesh)
    f_csv = faces_csv(mesh)

    c1, c2, c3 = st.columns(3)

    c1.download_button(
        "Scarica OBJ",
        data=obj_text,
        file_name=f"menger_v2_level_{level}_division_{division}.obj",
        mime="text/plain",
    )

    c2.download_button(
        "Scarica vertices.csv",
        data=v_csv,
        file_name="vertices.csv",
        mime="text/csv",
    )

    c3.download_button(
        "Scarica faces.csv",
        data=f_csv,
        file_name="faces.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
