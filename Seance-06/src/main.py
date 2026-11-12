#coding:utf8

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy
import scipy.stats

def ouvrirUnFichier(nom):
    with open(nom, "r", encoding = "utf-8") as fichier:
        contenu = pd.read_csv(fichier)
    return contenu

# Question 1
print("Question 1")
# Visualisation des données
# Pour résoudre le problème posé dans la question 1, il faut utiliser l'opérateur NaN de la bibliothèque Numpy dans une boucle.
donnees = ouvrirUnFichier("data/pib-vs-energie.csv")
selection = donnees [["PIB_2022", "Utilisation_d_energie_2022"]]
print(selection)
# Question 2
print("Question 2")

# Question 3
print("Question 3")

# Question 4
print("Question 4")

# Question 5
print("Question 5")

# Question 6
print("Question 6")
