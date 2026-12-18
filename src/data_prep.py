import tensorflow as tf

tf.random.set_seed(42)

import kagglehub
import os
# Download latest version
path = kagglehub.dataset_download("orvile/brain-cancer-mri-dataset")

print("Path to dataset files:", path)
print("Contenido de la ruta base:", os.listdir(path))



ruta_dataset = os.path.join(path, 'Brain_Cancer raw MRI data', 'Brain_Cancer')
categorias = ["brain_glioma", "brain_menin", "brain_tumor"]
 # diccionario  y contador para almacenar la distribución de los datos:

contar_clases = {}
total_archivos = 0


for categoria in categorias :
  ruta_categoria= os.path.join(ruta_dataset, categoria)
  if os.path.exists(ruta_categoria):
    numero_archivos =  len(os.listdir(ruta_categoria))
    contar_clases[categoria]= numero_archivos
    total_archivos += numero_archivos
    print(f"Clase '{categoria}':{numero_archivos} archivos")
  else:
    print("No se encuentra la categoria")


print(f"Total de imágenes encontradas: {total_archivos}")

# calculo los porcentajes para verificar el balanceo de clases
if total_archivos > 0:
    for categoria, conteo in contar_clases.items():
        porcentaje = (conteo / total_archivos) * 100
        print(f"{categoria}: {porcentaje:.2f}% del total")

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os

# defino las imagenes que quiero ver de cada clase:
n_imagenes = 5

# creo el lienzo:
fig, axes = plt.subplots(len(categorias), n_imagenes, figsize= (15,8))

# creo un bucle for que recorre las 3 categorias:
for i, categoria in enumerate(categorias):
  ruta_categoria= os.path.join(ruta_dataset, categoria)
# listo todos los archivos de la carpeta y me quedo con los 5 primeros:
  archivos= os.listdir(ruta_categoria)[:n_imagenes]
# recorro las 5 imagenes de la categoria que se recorre en el primer bucle for por orden:
  for j, archivo in enumerate(archivos):
    ruta_img =  os.path.join(ruta_categoria, archivo)
# lectura de imagen
    img =  mpimg.imread(ruta_img)

    # extraigo dimension, valor minimo y maximo:
    dimensiones =  img.shape
    val_min= img.min()
    val_max= img.max()
# muestro los datos
    print(f"[{categoria}] Img {j+1} --> Dimensiones: {dimensiones} | Rango: {val_min} a {val_max}")
    # selecciono la celda cruzando la fila i con la columna j:
    ax = axes[i , j]
    # pinto la matriz matematica en esa celda:
    ax.imshow(img, cmap= "gray")
    # oculto ejes x y para una mejor visualización:
    ax.axis("off")
# si estamos en la primera columna ponemos el nombre de la clase como titulo de la fila:
    if j==0:
      ax.set_title(categoria, fontsize= 14, fontweight='bold')

# ajusta el espacio para que no se solapen, y mostramos las imagennes:
plt.tight_layout()
plt.show()

import tensorflow as tf
# defino los parametros :
IMG_SIZE = (128,128)
BATCH_SIZE = 32
seed = 42

# cargo el 75% de los datos para train
train_ds = tf.keras.utils.image_dataset_from_directory(
    ruta_dataset,
    validation_split=0.25,
    subset= "training",
    seed= seed,
    image_size = IMG_SIZE,
    batch_size = BATCH_SIZE,
    label_mode='int'
)

# cargo el 25 restante que dividire en validation (15) y test (10):

resto_ds = tf.keras.utils.image_dataset_from_directory(
    ruta_dataset,
    validation_split = 0.25,
    subset= "validation",
    seed= seed,
    image_size = IMG_SIZE,
    batch_size = BATCH_SIZE,
    label_mode = "int"

)

# realizo la division de resto_ds en  validation 15% y 10% test:

total_batches_resto =  tf.data.experimental.cardinality(resto_ds).numpy()

val_batches =  int(total_batches_resto * (15/25))

val_ds = resto_ds.take(val_batches)
test_ds = resto_ds.skip(val_batches)

class_names = train_ds.class_names

for label, nombre_clase in enumerate(class_names):
  print(f"Label: {label} => {nombre_clase}")

import matplotlib.pyplot as plt

# configuro el tamaño de la figura:
plt.figure(figsize=(12,9))

# extraigo solo un lote, con uno sera suficiente para sacar las 12 imagenes:
for images, labels in train_ds.take(1):
  # itero sobre las primeras 12 imagenes:
  for i in range(12):
    # creo una cuadricula 3 x 4 y nos posicionamos en i + 1 :
    ax = plt.subplot(3, 4, i +1)
    # convierto el tensor a un array de numpy entero de 0 -255 para que matplotlib pueda pintarlo correctamente
    plt.imshow(images[i].numpy().astype("uint8"))
    # traduzco la etiqueta numerica a su texto que le corresponde utilizando la lista class_names:
    etiqueta_numerica = labels[i].numpy()
    plt.title(class_names[etiqueta_numerica])

plt.tight_layout()
plt.show()

import tensorflow as tf
import matplotlib.pyplot as plt

# pipeline de augmentación:
data_augmentation = tf.keras.Sequential(
    # pequeñas rotaciones hasta 15 grados:
    [tf.keras.layers.RandomRotation(factor=15/360),
     #invertir imagenes en horizontal y vertical:
     tf.keras.layers.RandomFlip(mode="horizontal_and_vertical"),
     # modificar el brillo:
     tf.keras.layers.RandomBrightness(factor=0.2),
     # modificar el contraste:
     tf.keras.layers.RandomContrast(factor=0.2)]

)

# creo una  copia transformada solo del conjunto de entrenamiento train_ds:
train_augmented = train_ds.map(lambda x, y: (data_augmentation(x, training=True),y), num_parallel_calls=tf.data.AUTOTUNE)

# uno el dataset original con el augmentado para augmentar asi los ejemplos de entrenamiento:
train_ds_completo = train_ds.concatenate(train_augmented)
# compruebo el crecimiento del conjunto de entrenamiento:
print(f"Train original: {train_ds.cardinality().numpy()}")
print(f"Train completo: {train_ds_completo.cardinality().numpy()}")

plt.figure(figsize=(12,6))

for images, labels  in train_augmented.take(1):
  for i in range(8):
    ax= plt.subplot(2,4, i+1)
    # convierto a uint8 para evitar problemas de escala de color en matplotlib:
    plt.imshow(images[i].numpy().astype("uint8"))
    plt.title(class_names[labels[i].numpy()])

plt.title("Conjunto de imagenes augmentadas")
plt.tight_layout()
plt.show()