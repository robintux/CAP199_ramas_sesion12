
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
