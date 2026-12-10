# Classificació de peces d’escacs

Projecte acadèmic de processament d’imatges per preparar anotacions COCO i entrenar una xarxa neuronal convolucional (CNN) que classifica retalls de peces d’escacs en 12 classes.

> **Estat del projecte:** implementa una partició de dades per grups, la generació de retalls i l’entrenament d’una CNN de referència. Encara no avalua el conjunt de test ni detecta peces en un tauler complet.

## Contingut

- `main.py`: codi del procés de preparació de dades i entrenament.
- `requirements.txt`: dependències de Python.
- `New Dataset.v2i.coco.zip`: conjunt de dades necessari, no inclòs al repositori.

## Requisits

- Windows 10 o 11.
- Python 3.11.
- Visual Studio Code amb l’extensió **Python** de Microsoft.
- Espai de disc suficient per al conjunt de dades i els retalls generats. El ZIP original ocupa aproximadament 1,82 GB; la carpeta de retalls pot ocupar espai addicional.

## Preparació de l’entorn

1. Clona el repositori i obre’n la carpeta a VS Code.
2. Obtén una còpia autoritzada del conjunt de dades. El fitxer no es distribueix a GitHub per la seva mida.
3. Col·loca el ZIP a la carpeta arrel del projecte amb aquest nom exacte:

   ```text
   New Dataset.v2i.coco.zip
   ```

   Ha de quedar al mateix nivell que `main.py`. El codi espera que el ZIP contingui les imatges i els fitxers d’anotacions COCO `_annotations.coco.json`, amb noms d’imatge que comencin pel codi de grup (per exemple, `G006`).
4. Obre un terminal de PowerShell a VS Code i crea l’entorn virtual:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python --version
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

   Si PowerShell bloqueja l’activació de l’entorn, pots executar el programa amb l’intèrpret directament:

   ```powershell
   .\.venv\Scripts\python.exe main.py
   ```

5. A VS Code, selecciona l’intèrpret de Python de `.venv` amb **Python: Select Interpreter**.

## Execució

Amb `.venv` activat i el ZIP a la carpeta arrel, executa:

```powershell
python main.py
```

El programa llegeix les anotacions i imatges del ZIP, mostra gràfics i exemples durant l’anàlisi, crea els retalls i entrena la CNN durant cinc èpoques. La primera execució pot trigar, especialment mentre es processen totes les imatges i s’escriuen els retalls.

## Procés de dades i model

1. Llegeix les imatges i les anotacions COCO del ZIP.
2. Assigna els grups d’imatges a tres particions, evitant separar imatges d’un mateix grup:
   - entrenament: 14 grups;
   - validació: 3 grups;
   - test: els grups restants (3 amb la distribució esperada del conjunt actual).
3. Desa un manifest amb la partició de cada imatge i crea un retall per anotació. Cada retall es converteix a RGB i s’ajusta a 96 × 96 píxels, amb farciment gris quan cal.
4. Entrena una CNN de referència amb lots de 32 imatges, optimitzador Adam i cinc èpoques. Desa el checkpoint amb la menor pèrdua de validació.

La CNN té dues capes convolucionals, dues capes de max-pooling i capes denses, amb una sortida de 12 classes. El conjunt de test queda separat, però **el codi actual no l’avalua**.

## Fitxers generats

| Ruta | Contingut |
|---|---|
| `particions_escacs.csv` | Manifest d’imatges, grups i particions. |
| `recortes_96/` | Retalls PNG organitzats per partició i classe. |
| `cnn_base.keras` | Checkpoint de la CNN amb la millor pèrdua de validació observada durant l’entrenament. |

Aquests fitxers i l’entorn virtual són locals i estan exclosos de Git. També s’ignoren els arxius ZIP.

## Reproduïbilitat

La barreja dels grups per a la partició utilitza la llavor `42`; la càrrega de dades de TensorFlow també especifica `seed=42`. Això fa que l’assignació dels grups i l’ordre aleatori configurat a la càrrega de dades siguin repetibles amb les mateixes dades. No es fixen totes les fonts d’atzar de TensorFlow ni es força una execució determinista, de manera que els pesos i resultats de l’entrenament poden variar.

## Limitacions i treball pendent

- És un classificador que opera sobre retalls anotats; no localitza ni classifica peces directament en una imatge d’un tauler.
- No s’ha implementat la integració del classificador amb un detector o amb un tauler d’escacs.
- Tot i que es crea la partició de test, no s’hi calculen mètriques.
- No es publiquen resultats de precisió o rendiment: s’han de mesurar en executar i avaluar el model.
- El cost i la durada de l’entrenament depenen de l’equip. No s’assumeix ni es garanteix acceleració per GPU.
