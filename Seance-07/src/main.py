#coding:utf8

import numpy as np
import pandas as pd
import scipy
import scipy.stats

def ouvrirUnFichier(nom):
    with open(nom, "r", encoding = "utf-8") as fichier:
        contenu = pd.read_csv(fichier)
    return contenu

def tableauDeContingence(nom, donnees):
    indexValeurs = {}
    for element in range(0,len(nom)):
        indexValeurs.update({element: nom[element]})
    return pd.DataFrame(donnees).rename(index = indexValeurs)

def sommeDesColonnes(tableau):
    colonne = list(tableau.head(0))
    sommeColonne = []
    for element in colonne:
        sommeColonne.append(tableau[element].sum())
    return sommeColonne

def sommeDesLignes(tableau):
    colonne = list(tableau.head(0))
    sommeLigne = []
    for element1 in range(0,len(tableau)):
        ligne = []
        for element2 in range(0,len(colonne)):
            ligne.append(tableau.iloc[element1, element2])
        sommeLigne.append(np.sum(list(ligne)))
    return sommeLigne

# Source des données : https://www.data.gouv.fr/datasets/election-presidentielle-des-10-et-24-avril-2022-resultats-definitifs-du-1er-tour/
data = pd.DataFrame(ouvrirUnFichier("./data/resultats-elections-presidentielles-2022-1er-tour.csv"))
# print(data)

# "Code_du_département"
# "Libellé_du_département"
# "Inscrits"
# "Abstentions"
# "Votants"
# "Blancs"
# "Nuls"
# "Exprimés"
# "Nathalie_ARTHAUD"
# "Fabien_ROUSSEL"
# "Emmanuel_MACRON"
# "Jean_LASSALLE"
# "Marine_LE_PEN"
# "Éric_ZEMMOUR"
# "Jean_Luc_MÉLENCHON"
# "Anne_HIDALGO"
# "Yannick_JADOT"
# "Valérie_PÉCRESSE"
# "Philippe_POUTOU"
# "Nicolas_DUPONT_AIGNAN"

# Création du tableau de contingence
# Contrairement à l'usage, vous ne devez pas créer de tableau croisé dynamique, puisque le fichier est déjà un tableau de contingence
nomdescolonnes = ["Libellé_du_département", "Nathalie_ARTHAUD", "Fabien_ROUSSEL", "Emmanuel_MACRON", "Jean_LASSALLE", "Marine_LE_PEN", "Éric_ZEMMOUR", "Jean_Luc_MÉLENCHON", "Anne_HIDALGO", "Yannick_JADOT", "Valérie_PÉCRESSE", "Philippe_POUTOU", "Nicolas_DUPONT_AIGNAN"]
# print(nomdescolonnes)
dictionnaire = {}
for element in range(1, len(nomdescolonnes)):
    dictionnaire[nomdescolonnes[element]] = data[nomdescolonnes[element]]
tableauDeContingence = tableauDeContingence(data[nomdescolonnes[0]], dictionnaire)
# print(tableauDeContingence)

# Question 1
print("Question 1")
# Calculer les marges
margeLignes = sommeDesLignes(tableauDeContingence)
margeColonnes = sommeDesColonnes(tableauDeContingence)
print(len(margeLignes), len(margeColonnes))

# Question 2
print("Question 2")
totalLignes = sum(margeLignes)
totalColonnes = sum(margeColonnes)

if totalLignes == totalColonnes:
    print("les totaux sont identiques :", totalLignes)
else:
    print("les totaux sont différents :", totalLignes, totalColonnes)

# Question 3
print("Question 3")
# Faire le test du chi2 avec les outils Scipy.stats
resultatChi2 = scipy.stats.chi2_contingency(tableauDeContingence)

print("χ² :", resultatChi2.statistic)
print("p-value :", resultatChi2.pvalue)
print("degrés de liberté :", resultatChi2.dof)

if resultatChi2.pvalue < 0.05:
    print("H0 rejetée : le choix du candidat dépend du département ")
else:
    print("H0 non rejetée : on ne peut pas montrer de lien entre le département et le choix du candidat")

# Question 4
print("Question 4")
phi2 = (resultatChi2.statistic)/totalLignes
print("φ² =", round(phi2, 2))

# Question bonus
print("Question bonus")
echantillons = ouvrirUnFichier("./data/Echantillonnage-100-Echantillons.csv")

resultatAnova = scipy.stats.f_oneway(echantillons["Pour"], echantillons["Contre"], echantillons["Sans opinion"])

print("F =", resultatAnova.statistic)
print("p-value :", resultatAnova.pvalue)

if resultatAnova.pvalue < 0.05:
    print("H0 rejetée : en moyenne, les trois réponses ne recueillent pas le même nombre de personnes")
else:
    print("H0 non rejetée : on ne peut pas montrer de différence entre les moyennes des trois réponses")
