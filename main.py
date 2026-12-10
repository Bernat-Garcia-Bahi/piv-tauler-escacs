# -*- coding: utf-8 -*-
"""Analyze a COCO chess-piece dataset and train a classification CNN."""

from zipfile import ZipFile
from PIL import Image
from io import BytesIO
from pathlib import Path, PurePosixPath
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent
ruta_zip = PROJECT_DIR / "New Dataset.v2i.coco.zip"


def mostrar(objeto):
    if isinstance(objeto, Image.Image):
        plt.figure()
        plt.imshow(objeto)
        plt.axis("off")
        plt.show()
    else:
        print(objeto)

with ZipFile(ruta_zip) as archivo:
    fotos = [nombre for nombre in archivo.namelist()
             if nombre.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print('Fotos encontradas:', len(fotos))
    print('Primera foto:', fotos[0])
    mostrar(Image.open(BytesIO(archivo.read(fotos[0]))))

import json
from PIL import ImageDraw

# Abrimos la foto y el archivo de anotaciones de su carpeta
ruta_foto = PurePosixPath(fotos[0])
with ZipFile(ruta_zip) as archivo:
    foto = Image.open(BytesIO(archivo.read(fotos[0]))).convert("RGB")
    datos = json.loads(archivo.read(str(ruta_foto.with_name("_annotations.coco.json"))))

# Buscamos la foto por su nombre y una de sus piezas por el ID de la foto
imagen = next(i for i in datos["images"] if i["file_name"] == ruta_foto.name)
pieza = next(p for p in datos["annotations"] if p["image_id"] == imagen["id"])

# Dibujamos la caja y mostramos el nombre de la pieza
x, y, ancho, alto = pieza["bbox"]
dibujo = ImageDraw.Draw(foto)
dibujo.rectangle([x, y, x + ancho, y + alto], outline="red", width=5)

categoria = next(c for c in datos["categories"] if c["id"] == pieza["category_id"])
print("Pieza marcada:", categoria["name"])
mostrar(foto)

# Reunimos todas las anotaciones de esta foto
piezas = [p for p in datos["annotations"] if p["image_id"] == imagen["id"]]

# Abrimos la foto original para dibujar sobre ella
with ZipFile(ruta_zip) as archivo:
    foto = Image.open(BytesIO(archivo.read(fotos[0]))).convert("RGB")

dibujo = ImageDraw.Draw(foto)

for pieza in piezas:
    x, y, ancho, alto = pieza["bbox"]
    dibujo.rectangle([x, y, x + ancho, y + alto], outline="red", width=5)

print("Piezas anotadas en esta foto:", len(piezas))
mostrar(foto)

from collections import Counter

# Cada anotación representa una pieza. Las contamos por categoría.
recuento = Counter(pieza["category_id"] for pieza in datos["annotations"])

print("Total de imágenes:", len(datos["images"]))
print("Total de piezas anotadas:", len(datos["annotations"]))

for categoria in datos["categories"]:
    print(categoria["name"], "→", recuento[categoria["id"]])

# Buscamos el nombre de cada categoría a partir de su ID
nombres = {c["id"]: c["name"] for c in datos["categories"]}

plt.figure(figsize=(8, 5))
for id_clase, cantidad in recuento.most_common():
    plt.barh(nombres[id_clase], cantidad)

plt.gca().invert_yaxis()  # La categoría más frecuente queda arriba
plt.xlabel("Nombre de peces anotades")
plt.title("Distribució de les 12 classes")
plt.tight_layout()
plt.show()

import re
from collections import Counter

grupos = Counter()
sin_grupo = []

for imagen in datos["images"]:
    nombre = imagen["file_name"]
    coincidencia = re.match(r"G[0-9]{3}", nombre)  # Busca G + tres cifras al inicio

    if coincidencia:
        grupo = coincidencia.group()
        grupos[grupo] += 1
    else:
        sin_grupo.append(nombre)

for grupo, cantidad in sorted(grupos.items()):
    print(grupo, "→", cantidad, "fotos")

print("Total de grupos:", len(grupos))
print("Fotos sin grupo:", len(sin_grupo))

import random

lista_grupos = sorted(grupos)
random.Random(42).shuffle(lista_grupos)

particiones = {
    "entrenamiento": lista_grupos[:14],  # Primeros 14 grupos
    "validacion": lista_grupos[14:17],   # Siguientes 3
    "test": lista_grupos[17:]            # Últimos 3
}

for nombre, lista in particiones.items():
    num_fotos = sum(grupos[g] for g in lista)
    print(nombre, "→", num_fotos, "fotos")
    print("Grupos:", ", ".join(sorted(lista)))

import pandas as pd

# 1. Indicamos a qué partición pertenece cada grupo
particion_por_grupo = {}
for particion, lista in particiones.items():
    for grupo in lista:
        particion_por_grupo[grupo] = particion

# 2. Cada foto pertenece a la misma partición que su grupo
particion_por_imagen = {}
for imagen in datos["images"]:
    grupo = imagen["file_name"][:4]  # Por ejemplo, G006
    particion_por_imagen[imagen["id"]] = particion_por_grupo[grupo]

# 3. Contamos las piezas de cada clase en su partición
recuentos = {particion: Counter() for particion in particiones}
for pieza in datos["annotations"]:
    particion = particion_por_imagen[pieza["image_id"]]
    clase = nombres[pieza["category_id"]]
    recuentos[particion][clase] += 1

tabla = pd.DataFrame(recuentos).fillna(0).astype(int).sort_index()
mostrar(tabla)

import hashlib

vistas = {}
duplicados = []

with ZipFile(ruta_zip) as archivo:
    for ruta in fotos:
        nombre = PurePosixPath(ruta).name
        particion = particion_por_grupo[nombre[:4]]
        huella = hashlib.sha256(archivo.read(ruta)).hexdigest()

        if huella not in vistas:
            vistas[huella] = (nombre, particion)
        else:
            nombre_anterior, particion_anterior = vistas[huella]
            if particion != particion_anterior:
                duplicados.append((nombre_anterior, nombre))

print("Coincidencias entre particiones:", len(duplicados))
for pareja in duplicados[:5]:
    print(pareja)

filas = []
for imagen in datos["images"]:
    nombre = imagen["file_name"]
    filas.append({
        "imatge": nombre,
        "grup": nombre[:4],
        "particio": particion_por_imagen[imagen["id"]]
    })

manifest = pd.DataFrame(filas)
mostrar(manifest.head())  # Muestra las primeras 5 filas
print("Fotos guardadas:", len(manifest))

manifest.to_csv(PROJECT_DIR / "particions_escacs.csv", index=False)

# Contamos cuántas anotaciones tiene cada foto
por_foto = Counter(pieza["image_id"] for pieza in datos["annotations"])
cantidades = pd.Series([por_foto[imagen["id"]] for imagen in datos["images"]])

print("Mínimo:", cantidades.min())
print("Media:", round(cantidades.mean(), 1))
print("Máximo:", cantidades.max())

# Cada barra indica cuántas fotos tienen ese número de piezas
cantidades.value_counts().sort_index().plot.bar(figsize=(10, 4))
plt.xlabel("Nombre de peces per foto")
plt.ylabel("Nombre de fotos")
plt.tight_layout()
plt.show()

medidas = []

for pieza in datos["annotations"]:
    x, y, ancho, alto = pieza["bbox"]
    medidas.append([ancho, alto])

medidas = pd.DataFrame(medidas, columns=["Ancho (px)", "Alto (px)"])
print(medidas.median().round(1))

diferencias = []

with ZipFile(ruta_zip) as archivo:
    for imagen in datos["images"]:
        ruta = ruta_foto.parent / imagen["file_name"]
        with archivo.open(str(ruta)) as fichero:
            with Image.open(fichero) as foto:
                medida_real = foto.size  # (ancho, alto)

        medida_json = (imagen["width"], imagen["height"])
        if medida_real != medida_json:
            diferencias.append((imagen["file_name"], medida_real, medida_json))

print("Fotos comprobadas:", len(datos["images"]))
print("Fotos con dimensiones distintas:", len(diferencias))

# IDs de las 12 categorías que tienen piezas anotadas
ids_activos = sorted(recuento)

id_a_clase = {}
filas_etiquetas = []

for clase, id_coco in enumerate(ids_activos):
    id_a_clase[id_coco] = clase
    filas_etiquetas.append([id_coco, nombres[id_coco], clase, "peça"])

tabla_etiquetas = pd.DataFrame(
    filas_etiquetas,
    columns=["ID original", "Nom de la peça", "Classe CNN", "Classe detector"]
)
mostrar(tabla_etiquetas)

from PIL import ImageOps

# Elegimos una pieza que pertenezca a entrenamiento
pieza = next(p for p in datos["annotations"]
             if particion_por_imagen[p["image_id"]] == "entrenamiento")
imagen = next(i for i in datos["images"] if i["id"] == pieza["image_id"])

# Abrimos la foto original y recortamos la pieza
with ZipFile(ruta_zip) as archivo:
    ruta = ruta_foto.parent / imagen["file_name"]
    foto = Image.open(BytesIO(archivo.read(str(ruta)))).convert("RGB")

x, y, ancho, alto = pieza["bbox"]
recorte = foto.crop((x, y, x + ancho, y + alto))

# Ajustamos el recorte a 64 × 64 y rellenamos el espacio sobrante en gris
entrada_cnn = ImageOps.pad(recorte, (64, 64), color="gray")

print("Pieza:", nombres[pieza["category_id"]])
print("Recorte original:", recorte.size)
mostrar(recorte)
print("Entrada de la CNN:", entrada_cnn.size)
mostrar(entrada_cnn)

for lado in (64, 96):
    pieza_cnn = ImageOps.pad(recorte, (lado, lado), color="gray")
    print(f"Entrada de {lado} × {lado} píxeles")
    mostrar(pieza_cnn.resize((192, 192), Image.Resampling.NEAREST))

def preparar_recorte(foto, caja):
    x, y, ancho, alto = caja
    recorte = foto.crop((x, y, x + ancho, y + alto))
    return ImageOps.pad(recorte, (96, 96), color="gray")

imagenes_por_id = {i["id"]: i for i in datos["images"]}
fig, ejes = plt.subplots(2, 6, figsize=(12, 5))

with ZipFile(ruta_zip) as archivo:
    for eje, id_coco in zip(ejes.flat, ids_activos):
        # Elegimos un ejemplo de esta clase solo entre las fotos de entrenamiento
        pieza = next(p for p in datos["annotations"]
                     if p["category_id"] == id_coco
                     and particion_por_imagen[p["image_id"]] == "entrenamiento")

        imagen = imagenes_por_id[pieza["image_id"]]
        ruta = ruta_foto.parent / imagen["file_name"]
        foto = Image.open(BytesIO(archivo.read(str(ruta)))).convert("RGB")

        eje.imshow(preparar_recorte(foto, pieza["bbox"]))
        eje.set_title(nombres[id_coco])
        eje.axis("off")

plt.tight_layout()
plt.show()

from pathlib import Path
from collections import defaultdict
from tqdm.auto import tqdm

carpeta_recortes = PROJECT_DIR / "recortes_96"

# Agrupamos las piezas que pertenecen a la misma foto
piezas_por_imagen = defaultdict(list)
for pieza in datos["annotations"]:
    piezas_por_imagen[pieza["image_id"]].append(pieza)

with ZipFile(ruta_zip) as archivo:
    for imagen in tqdm(datos["images"], desc="Recortando piezas"):
        id_imagen = imagen["id"]
        particion = particion_por_imagen[id_imagen]
        ruta = ruta_foto.parent / imagen["file_name"]
        foto = Image.open(BytesIO(archivo.read(str(ruta)))).convert("RGB")

        for pieza in piezas_por_imagen[id_imagen]:
            clase = nombres[pieza["category_id"]]
            carpeta = carpeta_recortes / particion / clase
            carpeta.mkdir(parents=True, exist_ok=True)

            recorte = preparar_recorte(foto, pieza["bbox"])
            recorte.save(carpeta / f"{pieza['id']}.png")

total = sum(1 for ruta in carpeta_recortes.glob("*/*/*.png"))
print("Recortes guardados:", total)

import tensorflow as tf

# Mismo orden de clases que en nuestra tabla de etiquetas 0–11
clases = [nombres[id_coco] for id_coco in ids_activos]

def cargar_recortes(particion, mezclar):
    return tf.keras.utils.image_dataset_from_directory(
        carpeta_recortes / particion,
        class_names=clases,
        image_size=(96, 96),
        batch_size=32,
        shuffle=mezclar,
        seed=42
    )

entrenamiento = cargar_recortes("entrenamiento", True)
validacion = cargar_recortes("validacion", False)

from tensorflow.keras import layers

modelo = tf.keras.Sequential([
    layers.Input(shape=(96, 96, 3)),    # Imagen de 96 × 96 en color
    layers.Rescaling(1./255),           # Pasa los píxeles de 0–255 a 0–1

    layers.Conv2D(16, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(32, activation="relu"),
    layers.Dense(12, activation="softmax")
])

modelo.summary()

modelo.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",  # Nuestras etiquetas son enteros del 0 al 11
    metrics=["accuracy"]
)

# Guardamos la versión con menor pérdida en validación
guardar_mejor = tf.keras.callbacks.ModelCheckpoint(
    PROJECT_DIR / "cnn_base.keras", monitor="val_loss", save_best_only=True
)

historial = modelo.fit(
    entrenamiento,
    validation_data=validacion,
    epochs=5,
    callbacks=[guardar_mejor]
)