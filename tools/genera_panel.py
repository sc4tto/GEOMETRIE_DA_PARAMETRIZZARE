#!/usr/bin/env python3
"""Genera il testo da incollare nei panel Grasshopper a partire dal catalogo.

Esempi:
  python tools/genera_panel.py --id sfera
  python tools/genera_panel.py --index 20
  python tools/genera_panel.py --list
  python tools/genera_panel.py --id sfera --output output/sfera_panel.txt
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CATALOG_CANDIDATES = (
    ROOT / "catalogo" / "geometrie.json",
    ROOT / "00_DOCUMENTAZIONE_E_INDICI" / "catalogo_geometrie.json",
)


def slugify(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    ascii_value = normalized.encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", "-", ascii_value).strip("-")


def load_catalog() -> list[dict[str, Any]]:
    for path in CATALOG_CANDIDATES:
        if path.exists():
            with path.open(encoding="utf-8") as source:
                return json.load(source)
    names = ", ".join(str(path.relative_to(ROOT)) for path in CATALOG_CANDIDATES)
    raise FileNotFoundError(f"Catalogo non trovato. Percorsi cercati: {names}")


def panel_value(shape: dict[str, Any], key: str, fallback: str = "DA_COMPILARE") -> str:
    formula = shape.get("formula", {})
    if isinstance(formula, dict) and formula.get(key):
        return str(formula[key])
    return fallback


def render_panel(shape: dict[str, Any]) -> str:
    fields = [
        ("INDICE GLOBALE", shape["indice_globale"]),
        ("CATEGORIA", shape["categoria"]),
        ("NOME FORMA", shape["nome"]),
        ("FAMIGLIA", shape["famiglia"]),
        ("RAPPRESENTAZIONE TARGET", shape["rappresentazione"]),
        ("STATO PARAMETRIZZAZIONE", shape["stato"]),
        ("PANEL X", panel_value(shape, "x")),
        ("PANEL Y", panel_value(shape, "y")),
        ("PANEL Z", panel_value(shape, "z")),
        ("PANEL U DOMAIN", panel_value(shape, "u_domain")),
        ("PANEL V DOMAIN", panel_value(shape, "v_domain")),
        ("PARAMETRI / SLIDERS FUTURI", panel_value(shape, "parameters")),
        ("NOTE", shape.get("note") or shape.get("note".capitalize()) or shape.get("note", "DA_COMPILARE")),
    ]
    return "\n\n".join(f"{title}\n{'-' * len(title)}\n{value}" for title, value in fields) + "\n"


def find_shape(catalog: list[dict[str, Any]], *, shape_id: str | None, index: int | None) -> dict[str, Any]:
    if index is not None:
        for shape in catalog:
            if shape.get("indice_globale") == index:
                return shape
        raise LookupError(f"Nessuna forma con indice globale {index}.")

    requested = slugify(shape_id or "")
    matches = [shape for shape in catalog if slugify(str(shape.get("nome", ""))) == requested]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise LookupError(f"Nessuna forma con id '{shape_id}'. Usa --list per vedere gli id disponibili.")
    names = ", ".join(str(shape["nome"]) for shape in matches)
    raise LookupError(f"Id ambiguo '{shape_id}': {names}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    selector = parser.add_mutually_exclusive_group(required=False)
    selector.add_argument("--id", help="Id leggibile della forma, ad esempio sfera o trefoil-knot-tube.")
    selector.add_argument("--index", type=int, help="Indice globale della forma nel catalogo.")
    parser.add_argument("--list", action="store_true", help="Elenca indice, id e nome di tutte le forme.")
    parser.add_argument("--output", type=Path, help="Scrive il risultato in un file invece che sul terminale.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    catalog = load_catalog()

    if args.list:
        for shape in catalog:
            print(f'{shape["indice_globale"]:03d}  {slugify(str(shape["nome"])):<42}  {shape["nome"]}')
        return

    if args.id is None and args.index is None:
        raise SystemExit("Indica --id, --index oppure --list.")

    shape = find_shape(catalog, shape_id=args.id, index=args.index)
    text = render_panel(shape)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"Panel creato: {args.output}")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
