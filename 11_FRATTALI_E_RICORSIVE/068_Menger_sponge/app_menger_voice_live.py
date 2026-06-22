from __future__ import annotations

"""
app_menger_voice_live.py

Visualizzatore Streamlit con aggiornamento automatico da voice_params.json.

Uso:
    streamlit run app_menger_voice_live.py

Da usare insieme a:
    python voice_menger_controller.py

Funzionamento:
    voce -> voice_params.json -> questo visualizzatore rilegge il file ogni N secondi
"""

import json
import time
from pathlib import Path

import streamlit as st

from app_menger_v2 import (
    apply_clipping,
    generate_voxels,
    make_figure,
    voxels_to_surface_mesh,
)


PARAMS_PATH = Path("voice_params.json")


DEFAULT_PARAMS = {
    "level": 2,
    "division": 3,
    "remove_threshold": 2,
    "rule": "Menger classico / soglia",
    "scale_x": 1.0,
    "scale_y": 1.0,
    "scale_z": 1.0,
    "rotate_x": 0,
    "rotate_y": 0,
    "rotate_z": 0,
    "move_x": 0.0,
    "move_y": 0.0,
    "move_z": 0.0,
}


def load_voice_params() -> dict:
    if not PARAMS_PATH.exists():
        return DEFAULT_PARAMS.copy()

    try:
        data = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
        params = DEFAULT_PARAMS.copy()
        params.update(data)
        return params
    except Exception:
        return DEFAULT_PARAMS.copy()


def clamp_params(params: dict) -> dict:
    params = params.copy()

    division = int(params.get("division", 3))
    if division not in [3, 4, 5]:
        division = 3

    max_level = 3 if division == 3 else 2
    level = int(params.get("level", 2))
    level = max(0, min(level, max_level))

    threshold = int(params.get("remove_threshold", 2))
    threshold = max(1, min(threshold, 3))

    params["division"] = division
    params["level"] = level
    params["remove_threshold"] = threshold

    return params


def main() -> None:
    st.set_page_config(page_title="Menger voice live", layout="wide")

    st.title("Menger sponge — controllo vocale live")
    st.caption("Il grafico rilegge automaticamente voice_params.json.")

    with st.sidebar:
        st.header("Aggiornamento")
        auto_refresh = st.checkbox("Aggiorna automaticamente", value=True)
        refresh_seconds = st.slider("Intervallo aggiornamento", 0.5, 5.0, 1.0, 0.5)

        st.divider()

        show_edges = st.checkbox("Mostra spigoli", value=False)
        opacity = st.slider("Opacità", 0.15, 1.0, 1.0, 0.05)
        color_mode = st.selectbox(
            "Colore",
            ["Altezza Z", "Distanza dal centro", "Coordinata X", "Coordinata Y", "Uniforme"],
        )

    params = clamp_params(load_voice_params())

    col_a, col_b = st.columns([1, 3])

    with col_a:
        st.subheader("Parametri vocali")
        st.json(params)

        if PARAMS_PATH.exists():
            modified = PARAMS_PATH.stat().st_mtime
            st.caption(f"Ultimo aggiornamento file: {time.strftime('%H:%M:%S', time.localtime(modified))}")
        else:
            st.warning("voice_params.json non esiste ancora. Avvia prima il controllo vocale.")

        st.info(
            "Tieni aperta un'altra PowerShell con voice_menger_controller.py. "
            "Quando dici un comando e viene salvato, questo grafico si aggiorna."
        )

    voxels = generate_voxels(
        level=params["level"],
        division=params["division"],
        rule=str(params.get("rule", "Menger classico / soglia")),
        threshold=params["remove_threshold"],
        random_remove=0.0,
        random_add=0.0,
        seed=1,
    )

    voxels = apply_clipping(
        voxels,
        use_clip_x=False,
        x_min=-0.5,
        x_max=0.5,
        use_clip_y=False,
        y_min=-0.5,
        y_max=0.5,
        use_clip_z=False,
        z_min=-0.5,
        z_max=0.5,
        radial_mode="Nessuno",
        radial_value=0.35,
    )

    mesh = voxels_to_surface_mesh(
        voxels,
        scale_x=float(params.get("scale_x", 1.0)),
        scale_y=float(params.get("scale_y", 1.0)),
        scale_z=float(params.get("scale_z", 1.0)),
        rotate_x=float(params.get("rotate_x", 0)),
        rotate_y=float(params.get("rotate_y", 0)),
        rotate_z=float(params.get("rotate_z", 0)),
        move_x=float(params.get("move_x", 0.0)),
        move_y=float(params.get("move_y", 0.0)),
        move_z=float(params.get("move_z", 0.0)),
    )

    with col_b:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Livello", params["level"])
        c2.metric("Divisione", params["division"])
        c3.metric("Cubi", int(voxels.sum()))
        c4.metric("Triangoli", len(mesh.faces))

        fig = make_figure(
            mesh,
            show_edges=show_edges,
            opacity=opacity,
            color_mode=color_mode,
        )
        st.plotly_chart(fig, use_container_width=True)

    if auto_refresh:
        time.sleep(float(refresh_seconds))
        st.rerun()


if __name__ == "__main__":
    main()
