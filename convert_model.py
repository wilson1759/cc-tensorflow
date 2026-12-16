
import os
import tensorflow as tf
from tensorflow import keras

SOURCE_MODEL = "best_diamonds_model.keras"
OUTPUT_MODEL = "best_diamonds_model.h5"

print("TensorFlow :", tf.__version__)

if not os.path.exists(SOURCE_MODEL):
    raise FileNotFoundError(
        f"Modèle introuvable : {SOURCE_MODEL}"
    )

print("\n1. Chargement du modèle original...")

model = keras.models.load_model(
    SOURCE_MODEL,
    compile=False
)

print("Modèle chargé avec succès.")
model.summary()

print("\n2. Vérification des poids...")

for layer in model.layers:
    if isinstance(layer, keras.layers.Dense):
        weights = layer.get_weights()

        if len(weights) != 2:
            raise ValueError(
                f"Poids manquants dans la couche : {layer.name}"
            )

        print(
            f"{layer.name} : "
            f"kernel={weights[0].shape}, "
            f"bias={weights[1].shape}"
        )

print("\n3. Sauvegarde au format HDF5...")

model.save(
    OUTPUT_MODEL,
    include_optimizer=False,
    save_format="h5"
)

print("\n4. Vérification du nouveau modèle...")

reloaded_model = keras.models.load_model(
    OUTPUT_MODEL,
    compile=False
)

print("Nouveau modèle chargé avec succès.")
print("Nombre de paramètres :", reloaded_model.count_params())

print("\nCONVERSION TERMINÉE.")
