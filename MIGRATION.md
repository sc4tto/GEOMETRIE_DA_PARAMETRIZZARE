# Migrazione verso il catalogo canonico

Questo branch prepara una struttura semplificata senza eliminare ancora i file storici.

## Sorgenti canoniche

- `catalogo/geometrie.json`: le 104 voci dell'atlante.
- `catalogo/categorie.json`: conteggio e stati per famiglia.

## Riduzioni previste dopo la verifica

- rimuovere le 104 copie di `metadata.json`: i loro dati sono già nel catalogo canonico;
- rimuovere le 104 copie di `panel_content.txt`: verranno generati dal catalogo quando servono in Grasshopper;
- rimuovere le 104 copie di `visualizza.py`: il viewer comune resta in `_common/geometry_viewer.py`;
- mantenere come eccezione le forme con script propri, per esempio la famiglia Menger.

## Regola per i nuovi asset

Aggiungere formula, STL, GLB o anteprima soltanto quando esistono davvero. Nessuna cartella vuota per una forma non ancora sviluppata.
