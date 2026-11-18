#coding:utf8

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy
import scipy.stats
from scipy import stats 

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
pib_complet = []
energie_complet = []
for pib, energie in zip(selection["PIB_2022"], selection["Utilisation_d_energie_2022"]):
    if not np.isnan(pib) and not np.isnan(energie) :
        pib_complet.append(pib)
        energie_complet.append(energie)
print(len(pib_complet), len(energie_complet))
resultat = stats.linregress(pib_complet, energie_complet)
print(resultat)

# Question 3
print("Question 3")
print("Pente :", resultat.slope)
print("Ordonnée à l'origine :", resultat.intercept)
print("Coefficient r :", round(resultat.rvalue, 3))
print("r² :", round(resultat.rvalue ** 2, 3))

# Question 4
print("Question 4")
resultat_corr = stats.pearsonr(pib_complet, energie_complet)
print("Correlation de Pearson :", resultat_corr.statistic)

# Question 5
print("Question 5")
energie_predite = resultat.slope * np.array(pib_complet) + resultat.intercept
plt.plot(pib_complet, energie_predite, color="red")
plt.scatter(pib_complet, energie_complet)
plt.title("PIB et consommation énergétique des pays (2022)")
plt.xlabel("PIB (en dollars US courants)")
plt.ylabel("Consommation énergétique (en kilogrammes équivalent pétrole)")
plt.savefig("PIB-energie.png", bbox_inches="tight")
plt.close()

# Question 6
print("Question 6")
classement = donnees.sort_values("PIB_2022", ascending=False)
print(classement[["Nom_du_territoire", "PIB_2022", "Utilisation_d_energie_2022"]].head())

# Bonus
import os

def couplesComplets(donnees, annee):
    colonne_pib = f"PIB_{annee}"
    colonne_energie = f"Utilisation_d_energie_{annee}"
    pib_complet = []
    energie_complet = []
    for pib, energie in zip(pd.to_numeric(donnees[colonne_pib], errors="coerce"),
                            pd.to_numeric(donnees[colonne_energie], errors="coerce")):
        if not np.isnan(pib) and not np.isnan(energie) :
                pib_complet.append(pib)
                energie_complet.append(energie)
    return pib_complet, energie_complet
os.makedirs("graphiques", exist_ok=True)
resultats = []

for annee in range(1962, 2023):
    pib_annee, energie_annee = couplesComplets(donnees, annee)
    reg = stats.linregress(pib_annee, energie_annee)
    resultats.append({
        "annee": annee,
        "nb_pays": len(pib_annee),
        "pente": reg.slope,
        "ordonnee": reg.intercept,
        "r": reg.rvalue,
        "r2": reg.rvalue ** 2,
    })

    energie_predite = reg.slope * np.array(pib_annee) + reg.intercept
    plt.plot(pib_annee, energie_predite, color="red")
    plt.scatter(pib_annee, energie_annee)
    plt.title(f"PIB et consommation énergétique des pays ({annee})")
    plt.xlabel("PIB (en dollars US courants)")
    plt.ylabel("Consommation énergétique (en kilogrammes équivalent pétrole)")
    plt.savefig(f"graphiques/PIB-energie-{annee}.png", bbox_inches="tight")
    plt.close()

tableau = pd.DataFrame(resultats)
tableau.to_csv("resultats-regression-1962-2022.csv", index=False)
print(tableau)