
import pandas as pd 
import numpy as np
from sklearn.datasets import make_classification

def load_sample_data():
  """
  Genera datos de ejemplo 
  """
  X,y = make_classification(
      n_samples = 1000,
      n_features=20,
      n_informative=15,
      n_redundant=5,
      random_state= 666
  )
  return X,y

def create_dataframe():
  """
  Crea un dataframe de ejemplo
  """
  X,y = load_sample_data()
  feature_names = [f"feature{i}" for i in range(X.shape[1])]
  df = pd.DataFrame(X, columns = feature_names)
  df["target"] = y
  return df

# Actualizacion en la rama de preprocesamiento 
def get_preprocessed_data():
  """
  Datos preprocesados listos para ML 
  """
  df = create_dataframe()
  preprocessor = DataPreprocessor()

  # Separar caracteristicas y  target 
  X = df.drop("target", axis = 1)
  y = df["target"]

  # Preprocesar 
  X_scaled = preprocessor.scale_feature(X)

  return X_scaled, y, preprocessor

# <<<<<<< HEAD
# def get_simple_data():
#   """
#   version simplificada para pruebas rapidas 
#   """
#   X,y = make_classification(
#       n_sample = 500, 
#       n_features = 10,
#       n_informative = 8,
#       n_redundant = 2,
#       random_state = 2025                         
#   )
#   return X,y
# =======
def get_enhaced_data():
  """
  version mejorada con mas caracteristicas 
  """
  X,y = make_classification(
      n_samples = 2000,
      n_features = 25,
      n_informative=20,
      n_redundant= 5,
      random_state = 666
  )
  return X, y
# >>>>>>> feature/data-preprocessing
