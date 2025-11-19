
#!/usr/bin/env python3
import sys 
import os 
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.utils.data_loader import get_preprocessed_data
from src.utils.preprocessing import DataPreprocessor 
from src.models.classifiers import MLClassifier

def main():
  print("cargando y preprocesando datos ...")
  X,y, preprocessor = get_preprocessed_data()

  print("Dividiendo datos ...")
  X_train, X_test, y_train, y_test = preprocessor.split_data(X,y)

  print("Entrenando modelos")
  classifier = MLClassifier()
  classifier.train_models(X_train, y_train)

  print("Evaluacion de modelos ...")
  results = classifier.evaluate_models(X_test, y_test)

  print("Validacion cruzada ...")
  cv_results = classifier.cross_validate(X,y)

  return classifier, results, cv_results

if __name__ = "__main__":
  classifier, results, cv_results = main()

