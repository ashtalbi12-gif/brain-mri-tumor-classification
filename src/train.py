from data_prep import train_ds, val_ds, train_ds_completo

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models

modelo_cnn =  models.Sequential([
    # capa de entrada con 128 x 128 px y 3 canales de color
    layers.Input(shape=(128,128,3)),
    # normalizo los datos
    layers.Rescaling(1./255),
    #  primer bloque convolucional  donde se detectan bordes y texturas:
    layers.Conv2D(filters=32, kernel_size=(3, 3), activation='relu'),
    # reducción de imagen con MaxPooling2d:
    layers.MaxPooling2D(pool_size=(2, 2)),
    # segundo bloque convolucionalque detecta formas mas complejas con filters= 64:
    layers.Conv2D(filters=64, kernel_size=(3, 3), activation='relu'),
    # otra reduccion de imagen con MaxPooling2D:
    layers.MaxPooling2D(pool_size=(2, 2)),
    # conversión de los mapas 2D en vectores  1D:
    layers.Flatten(),
    # capa densa  para razonar las caracteristicas :
    layers.Dense(units=128, activation='relu'),
    # capa de salida con 3 neuronas, una para casda clase, utilizamos softmax para calcular las probabilidades
    layers.Dense(units=3, activation='softmax')
])

modelo_cnn.summary()

import tensorflow as tf
from tensorflow.keras import layers, models

modelo_cnn_reg = models.Sequential([
    layers.Input(shape=(128,128,3)),
    layers.Rescaling(1./255),
    #  primer bloque convolucional  donde se detectan bordes y texturas, añadimos kernel_regularizer= "l2" Y BatchNormalization:
    layers.Conv2D(filters=32, kernel_size=(3, 3), activation='relu', kernel_regularizer= "l2"),
    layers.BatchNormalization(),
    # reducción de imagen con MaxPooling2d:
    layers.MaxPooling2D(pool_size=(2, 2)),
    # segundo bloque convolucionalque detecta formas mas complejas con filters= 64, añadimos también kernel_regularizer= "l2" Y BatchNormalization:
    layers.Conv2D(filters=64, kernel_size=(3, 3), activation='relu', kernel_regularizer="l2"),
    layers.BatchNormalization(),
    # otra reduccion de imagen con MaxPooling2D:
    layers.MaxPooling2D(pool_size=(2, 2)),
    # conversión de los mapas 2D en vectores  1D:
    layers.Flatten(),
    # capa densa  para razonar las caracteristicas, añadimos droupout (0.5) :
    layers.Dense(units=128, activation='relu'),
    layers.Dropout(0.5),
    # capa de salida con 3 neuronas, una para casda clase, utilizamos softmax para calcular las probabilidades
    layers.Dense(units=3, activation='softmax')
])

modelo_cnn_reg.summary()

# compilo el modelo con el optimizador , la funcion perdida y larning_rate = 0.001:
modelo_cnn_reg.compile(optimizer= tf.keras.optimizers.Adam(learning_rate= 0.001),
                       loss= "sparse_categorical_crossentropy",
                       metrics=["accuracy"])

# configuro earlystopping con val_loss  patience = 5, utilizo restore_best_weights=True porque se queda con los pesos de la mejor epoca antes de detenerse:
early_stopping = tf.keras.callbacks.EarlyStopping(monitor= "val_loss", patience= 5, restore_best_weights=True)
# entreno el modelo sin usar datos aumentados:
history= modelo_cnn_reg.fit(train_ds ,validation_data= val_ds, epochs= 35, callbacks=[early_stopping])

modelo_cnn_aug = tf.keras.Sequential([
    # defino tamaño de imagenes que entran:
    tf.keras.layers.Input(shape= (128,128,3)),
    # normalizo:
    tf.keras.layers.Rescaling(1./255),
    # 1a capa convolucional:
    tf.keras.layers.Conv2D(32, (3,3), activation="relu", kernel_regularizer= tf.keras.regularizers.l2(0.001)),
    tf.keras.layers.BatchNormalization(),
    # reduzco el tamaño de la imagen a la mitad:
    tf.keras.layers.MaxPooling2D((2,2)),
    # 2a capa convolucional:
    tf.keras.layers.Conv2D(64, (3,3), activation = "relu", kernel_regularizer = tf.keras.regularizers.l2(0.001)),
    tf.keras.layers.BatchNormalization(),
    # volvemos a reducir el tamaño de la imagen a la mitad
    tf.keras.layers.MaxPooling2D((2,2)),

    # se aplana a un vector 1D:
    tf.keras.layers.Flatten(),

    # capa densa con 128 neuronas:
    tf.keras.layers.Dense(128, activation = "relu", kernel_regularizer = tf.keras.regularizers.l2(0.001)),
    # apagamos la mitad de las neuronas en cada paso para evitar el sobreauste:
    tf.keras.layers.Dropout(0.5),
    # capa de 3 neuronas para obtener probabilidad de cada clase:
    tf.keras.layers.Dense(3, activation = "softmax")
])

# utilizmaos el optimizador adam con un learning_rate = 0.001 y la funcion de perdida sparse_categorical_crossentropy:
modelo_cnn_aug.compile(optimizer = tf.keras.optimizers.Adam(learning_rate=0.001),
                       loss = "sparse_categorical_crossentropy",
                       metrics= ["accuracy"])

# configuro primero earlystopping con patience = 10  en val_loss
early_stopping_aug = tf.keras.callbacks.EarlyStopping(monitor= "val_loss", patience = 10, restore_best_weights=True)

# entreno el nuevo modelo:

history_aug = modelo_cnn_aug.fit(train_ds_completo, validation_data = val_ds, epochs=35, callbacks= [early_stopping_aug])

# cargo EggicientNetV25:

base_model = tf.keras.applications.EfficientNetV2S(
    weights="imagenet",
    include_top=False,
    input_shape=(128,128,3)
)

# congelo las capas del modelo base :
base_model.trainable=  False

# descongealamos las ultimas 3 capas

for layer in base_model.layers[-3:]:
  layer.trainable= True

# construyo el modelo completo:
modelo_tl  = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(3, activation = "softmax")
])

# complio el modelo usnado Adam :
modelo_tl.compile(
    optimizer= tf.keras.optimizers.Adam(),
    loss= "sparse_categorical_crossentropy",
    metrics= ["accuracy"])

# entreno con epochs = 10

history_tl = modelo_tl.fit(train_ds, validation_data = val_ds, epochs = 10)

base_model.trainable = True

modelo_tl.compile(
    optimizer= tf.keras.optimizers.Adam(learning_rate= 0.0001),
    loss = "sparse_categorical_crossentropy",
    metrics = ["accuracy"]
)

history_ft = modelo_tl.fit(
    train_ds,
    validation_data = val_ds,
    epochs = 10
)

modelo_tl.save("modelo_tumores_finetuned.keras")

# cargo efficientnet con los pesos de imagenet
base_model_fr = tf.keras.applications.EfficientNetV2S(
    # peso "imagenet" que es el conocimiento visual que  ya ha aprendido millones de imagenes:
    weights="imagenet",
    # quito la capa clasificadora
    include_top = False,
    # indico el tamaño de nuestras imagenes:
    input_shape=(128,128,3)
)
# congelo  todas las capas del modelo base para que no se modifiquen sus pesos preentrenados:
base_model_fr.trainable= False
# descongelamos solo las 3 ultimas capas
for layer in base_model_fr.layers[-3:]:
  layer.trainable = True
# construyo el modelo sequencial
modelo_tl_fr = tf.keras.Sequential([
    base_model_fr,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(3, activation= "softmax")
])

# configuro el aprendizaje utilizando el optimizador Adam con la tasa de aprendizaje 0.001, funcion de perdida sparse_categorical_crossentropy  y monitorizo la precision "accuracy":
modelo_tl_fr.compile(optimizer=  tf.keras.optimizers.Adam(),
                     loss="sparse_categorical_crossentropy",
                     metrics= ["accuracy"])
# entreno sobre datos sin augmentar con 10 epocas:
modelo_tl_fr.fit(train_ds, validation_data= val_ds, epochs = 10)
