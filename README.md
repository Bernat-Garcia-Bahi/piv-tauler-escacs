# Classificació de peces d'escacs

Projecte de processament d'imatges COCO i classificació de peces amb una CNN. El codi s'executa localment a Windows des de VS Code.

## Preparació

1. Instal·la Python 3.10 o posterior i l'extensió Python de VS Code.
2. Desa `New Dataset.v2i.coco.zip` a la carpeta del projecte, al costat de `untitled0.py`. L'arxiu de dades no es puja a GitHub.
3. Obre aquesta carpeta a VS Code i crea un entorn virtual al terminal de PowerShell:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

4. A VS Code, selecciona l'intèrpret de Python de `.venv` i executa `untitled0.py`.

El programa llegeix el ZIP des de la carpeta del projecte, desa els retalls a `recortes_96/`, el manifest a `particions_escacs.csv` i el millor model a `cnn_base.keras`. L'execució completa també entrena la CNN durant cinc èpoques i pot trigar; la preparació d'aquest projecte no executa l'entrenament.
