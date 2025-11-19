
# Crear modulo de modelos 
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

class MLClassifier:
  """
  Clase para entrenar y evaluar multiples clasificadores de un pool de clasificadores 
  """
  def __init__(self):
    self.models = {
        "random_forest" : RandomForestClassifier(n_estimators=120, random_state=667),
        "gradient_boosting" : GradientBoostingClassifier(n_estimators=180, random_state=667),
        "svm" : SVC(random_state=668),
        "logistic_regression" : LogisticRegression(max_iter=10000, random_state = 666)
    }
    self.trained_models = {}

  def train_models(self, X_train, y_train):
    """
    Entrena todos los modelos
    """
    for name, model in self.models.items():
      print(f"Entrenando el modelo : {name} ...")
      model.fit(X_train,y_train)
      self.trained_models[name] = model

  def evaliate_models(self, X_test, y_test):
    """
    evaluacion de todos los modelos entrenados 
    """
    results = {}
    # logica de 
    # implementacion
    # para obtener el diccionario results
    return results

  def cross_validate(self,X,v, cv = 5):
    """
    metodo para realizar validacion cruzada a todos los modelos 
    """
    cv_results = {}
    # toda una logica de desarrollo 
    return cv_results

