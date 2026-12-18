import tensorflow as tf
from data_prep import test_ds
from train import modelo_cnn_reg, modelo_cnn_aug, modelo_tl, modelo_tl_fr, history, history_aug

test_loss,test_accuracy  = modelo_cnn_reg.evaluate(test_ds)

import matplotlib.pyplot as plt

def plot_loss_and_accuracy(history):
  plt.figure(figsize= (10,4))

  plt.subplot(1,2,1)
  # dibujo la linea de precision de  entrenamiento:
  plt.plot(history.history["accuracy"],label= "Train Accuracy")
  # dibujo la linea de precion de validación:
  plt.plot(history.history["val_accuracy"], label="Val Accuracy")
  plt.title("Accuracy")
  plt.legend()
# selecciono el hueco 2:
  plt.subplot(1,2,2)
  # dibujo la linea de error de entrenamiento:
  plt.plot(history.history["loss"], label = "Train Loss")
  # dibujo la linea de errorde validación:
  plt.plot(history.history["val_loss"], label= "Val Loss")
  plt.title("Loss")
  plt.legend()

  plt.show()

plot_loss_and_accuracy(history)

# evaluo el modelo con datos aumentados usando el conjunto de prueba:
test_loss_aug , test_accuracy_aug  = modelo_cnn_aug.evaluate(test_ds)

print(f"La precisión en el conjunto de prueba con data augmentationes {test_accuracy_aug * 100:.2f}%")

plot_loss_and_accuracy(history_aug)

test_loss_tl, test_accuracy_tl = modelo_tl.evaluate(test_ds)

print(f"La precisión en el conjunto de prueba es del {test_accuracy_tl * 100:.2f}%")

# El modelo de Transfer learning alcanza una precisión del 97,57%  sobre el conjunto de prueba, esto significa que el modelo es capaz de clasificar 9,8 de cada 10 imagenes de manera correcta y que además no ha visto nunca , ni en el entrenamiento ni en la validación.

modelo = tf.keras.models.load_model("models/modelo_tumores_finetuned.keras")

modelo.summary()

test_loss_ft , test_accuracy_ft =  modelo.evaluate(test_ds)

print(f"La precisión del conjunto de prueba despues de  fine-tuning es {test_accuracy_ft * 100:.2f}%")

import numpy as np

def obtener_predicciones (modelo1, modelo2, modelo3, test_dataset):
  # creo listas vacias para guardar las etiquetas y predicciones:
  y_true = []
  pred1_list , pred2_list, pred3_list = [],[],[]
  # recorro test_datasert lote a lote donde x_batch es  la imagen y y_batch es la etiqueta real
  # creo un unico bucle para garantizar que los 3 modelos evaluen las mismas imagenes sino da error:
  for x_batch , y_batch in test_dataset :
    # convierto la etiqueta real a numpy y las añado a la lista
    y_true.append(y_batch.numpy())
    # obtengo la probabilidad softmax de cada modelo , utilizo verbose = 0 para  no imprimir barras por cada lote:
    pred1_list.append(modelo1.predict(x_batch, verbose= 0 ))
    pred2_list.append(modelo2.predict(x_batch, verbose= 0))
    pred3_list.append(modelo3.predict(x_batch, verbose= 0))
# uno todos  los lotes verticales para obtener un unico array: para cada variable
  y_true= np.concatenate(y_true, axis= 0)
  pred1= np.concatenate(pred1_list, axis =0)
  pred2= np.concatenate(pred2_list, axis = 0)
  pred3= np.concatenate(pred3_list, axis =  0)



# devuelve las probabilidades:
  return pred1, pred2, pred3, y_true

# llamo a la funcion pasandole los 3 modelos , el modelo cnn desde 0 , el modelo tl congelado y el modelo tl fine tuned:
pred_cnn, pred_tl_fr , pred_tl_ft , y_test = obtener_predicciones( modelo_cnn_reg , modelo_tl_fr, modelo ,  test_ds)

from sklearn.metrics import   accuracy_score , classification_report , confusion_matrix
# calculo el promedio de probabilidades:

pred_ensamble_probs = (pred_cnn + pred_tl_fr + pred_tl_ft)/ 3

# escogemos la clase que tiene mas probabilidad media:
y_pred_ensemble= np.argmax(pred_ensamble_probs, axis = 1)

# calculo accuracy:
accuracy = accuracy_score(y_test, y_pred_ensemble)
print(f"Precisión de ensemblee {accuracy * 100:.2f}%")

# defino manualmente el nombre de las clases:
nombres_clases =  ["Clase 0", "Clase 1", "Clase 2"]
# calculo las metricas por cada clase:
print("Classification Report de Ensamble")
print(classification_report(y_test, y_pred_ensemble, target_names =nombres_clases))

import matplotlib.pyplot as plt
import seaborn as sns
# calculo la matriz de confusion:
matriz_confusion = confusion_matrix(y_test, y_pred_ensemble)


plt.figure(figsize=(6,5))
sns.heatmap(matriz_confusion, annot = True, fmt = "d", cmap = "Blues" ,  xticklabels= nombres_clases, yticklabels= nombres_clases)

plt.xlabel("Prediccion de ensembre")
plt.ylabel("Etiqueta real")
plt.title("Matriz confusion")
plt.show()

import pandas as pd

import numpy as np

# obterngo la clase por cada modelo:

pred_clase_cnn=  np.argmax(pred_cnn, axis = 1)
pred_clase_tl_flr =  np.argmax(pred_tl_fr, axis = 1)
pred_clase_tl_ft= np.argmax(pred_tl_ft, axis = 1)


# localizo donde se equivoco:

indices_errores = np.where(y_pred_ensemble!= y_test)[0]
print(f"Total de errores {len(indices_errores)} de {len(y_test)}")

# contruyo una tabla donde se ve que voto cada modelo:
df_errores =pd.DataFrame({"Indice de imagen": indices_errores, "Real": y_test[indices_errores], "Prediccion Ensemble": y_pred_ensemble[indices_errores],  "Prediccion Cnn": pred_clase_cnn[indices_errores], "Prediccion TL congelado": pred_clase_tl_flr[indices_errores], "Prediccion TL Fine Tuned":  pred_clase_tl_ft[indices_errores],"Probabilidad Ensemble" :  [np.round(p,3) for p in  pred_ensamble_probs[indices_errores]]})

print(df_errores)