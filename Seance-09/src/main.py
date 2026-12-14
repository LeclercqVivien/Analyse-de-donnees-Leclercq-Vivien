#coding:utf8

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS
import scipy
import scipy.stats
import math

def ouvrirUnFichier(nom):
    with open(nom, "r", encoding = "utf-8") as fichier:
        contenu = pd.read_csv(fichier)
    return contenu
def regressionMultiple(y, x):
    modele = sm.OLS(y, sm.add_constant(x)).fit()
    print("Coefficients :")
    print(modele.params)
    print("R² :", round(modele.rsquared, 4))
    print(modele.summary())
    print("p-values :")
    print(modele.pvalues)
    return modele

# Question 1
print("Question 1")
temperature = ouvrirUnFichier("./data/temperature.csv")

# Question 1 - Premier tiret
print("Question 1 - Premier tiret")
print(temperature.corr(numeric_only = True).round(2))

# Question 1 - Deuxième tiret
print("Question 1 - Deuxième tiret")
print(temperature.describe().round(2))

# Question 1 - Troisième tiret
print("Question 1 - Troisième tiret")
villes = temperature["Ville"]
yTemperature = temperature["Température_en_janvier"]
xTemperature = temperature[["Latitude", "Longitude", "Altitude"]]

# Question 1 - Quatrième tiret
print("Question 1 - Quatrième tiret")
modeleTemperature = regressionMultiple(yTemperature, xTemperature)

# Question 1 - Cinquième tiret
print("Question 1 - Cinquième tiret")
# Coefficients, R², résumé et p-values sont affichés par regressionMultiple()

# Question 1 - Sixième tiret
print("Question 1 - Sixième tiret")
regressionSklearn = LinearRegression().fit(xTemperature, yTemperature)
print("Coefficients :", regressionSklearn.coef_)
print("Constante :", regressionSklearn.intercept_)

# Question 1 - Septième tiret
print("Question 1 - Septième tiret")
# Commentaire dans le rapport

# Question 2
print("Question 2")
geomarketing = ouvrirUnFichier("./data/geomarketing.csv")

# Question 2 - Premier tiret
print("Question 2 - Premier tiret")
# L'A.C.P. a déjà été faite : elle fournit la liste des variables retenues

# Question 2 - Deuxième tiret
print("Question 2 - Deuxième tiret")
yChiffreAffaires = geomarketing["ca"]
variablesRetenues = ["surface_totale", "potentiel_Z20", "nb_primaire_Z10", "nb_primaire_Z20", "nb_gsa_Z10",
                     "nb_pharmacie_Z5", "nb_conc2_Z10", "nb_conc2_Z20", "P10_POP_Z15", "P10_MEN_Z10"]
xSelection = geomarketing[variablesRetenues]

# Question 2 - Troisième tiret
print("Question 2 - Troisième tiret")
modeleSelection = regressionMultiple(yChiffreAffaires, xSelection)

# Question 2 - Quatrième tiret
print("Question 2 - Quatrième tiret")
# Commentaire dans le rapport

print("Question bonus")
xToutes = geomarketing.drop(columns = ["enseigne", "ca"])
modeleToutes = regressionMultiple(yChiffreAffaires, xToutes)
comparaison = pd.DataFrame({
    "Variables": [len(variablesRetenues), xToutes.shape[1]],
    "R²": [modeleSelection.rsquared, modeleToutes.rsquared],
    "R² ajusté": [modeleSelection.rsquared_adj, modeleToutes.rsquared_adj],
    "AIC": [modeleSelection.aic, modeleToutes.aic]
}, index = ["Sélection A.C.P.", "Toutes les variables"])
print(comparaison.round(4))