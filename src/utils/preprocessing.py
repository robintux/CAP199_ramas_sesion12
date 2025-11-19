
# Desarrollo de un modulo de preprocesamiento

import pandas as pd 
import numpy as np 
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split 

class DataPreprocessor:
  """
  clase de preprocesamiento de datos ML
  """

  def __init__(self):
    self.scaler = StandardScaler()
    self.encoders = {}

  def handle_missing_values(self, df, strategy = "mean"):
    """
    Metodo que maneja valores faltantes 
    """
    if strategy == "mean":
      return df.fillna(df.mean())
    elif strategy == "median":
      return df.fillna(df.median())
    elif strategy == "drop":
      return df.dropna()
    else:
      return df.fillna(0)

  def scale_feature(self, X, fit = True):
    """ 
    Metodo que estandariza caracteristicas
    """
    if fit:
      return self.scaler.fit_transform(X)

  def split_data(self,X,y,test_size = 0.2, random_state = 666):
    """
    Metodo para dividir datos en entrenamiento y prueba 
    """
    return train_test_split(X,y,
                            test_size = test_size,
                            random_state=random_state,
                            stratify=y)
