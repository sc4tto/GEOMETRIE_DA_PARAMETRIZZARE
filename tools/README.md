# Strumenti

## Generatore di panel

`genera_panel.py` legge `catalogo/geometrie.json` e genera il testo ordinato da incollare nei panel Grasshopper.

```powershell
python tools/genera_panel.py --id sfera
python tools/genera_panel.py --index 20
python tools/genera_panel.py --list
python tools/genera_panel.py --id sfera --output output/sfera_panel.txt
```

L'id è il nome della forma in minuscolo, con spazi e segni sostituiti da trattini. I campi formula X/Y/Z e domini restano `DA_COMPILARE` finché non vengono aggiunti al catalogo.
