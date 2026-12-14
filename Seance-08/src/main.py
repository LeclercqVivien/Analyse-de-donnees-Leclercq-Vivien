#coding:utf8

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import pandas as pd
import scipy
import scipy.stats
import prince
import matplotlib.pyplot as plt
import os
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

def ouvrirUnFichier(nom):
    with open(nom, "r", encoding="utf-8") as fichier:
        contenu = pd.read_csv(fichier)
    return contenu
def nommerColonnes(prefixe, nombre):
    noms = []
    for numero in range(1, nombre + 1):
        noms.append(prefixe + str(numero))
    return noms

os.makedirs("img", exist_ok=True)

# Question 1
print("Question 1 : Analyse en composantes principales")
# Analyse en composantes principales
sipri = ouvrirUnFichier("./data/SIPRI-1949-2025.csv")

# Question 1b
print("Question 1b")

# "Code ISO" : code ISO du territoire
# "Country" : territory name
# "État" : nom du territoire
# "Continent" : Continent
# "1949","1950","1951","1952","1953","1954","1955","1956","1957","1958","1959","1960","1961","1962","1963","1964","1965","1966","1967","1968","1969","1970","1971","1972","1973","1974","1975","1976","1977","1978","1979","1980","1981","1982","1983","1984","1985","1986","1987","1988","1989","1990","1991","1992","1993","1994","1995","1996","1997","1998","1999","2000","2001","2002","2003","2004","2005","2006","2007","2008","2009","2010","2011","2012","2013","2014","2015","2016","2017","2018","2019","2020","2021","2022","2023","2024","2025" : 77 colonnes des différentes années

# Centrer-réduire
individus = sipri["Code ISO"]
donnees = sipri.drop(columns=["Code ISO"]).drop(columns=["Country"]).drop(columns=["État"]).drop(columns=["Continent"])
print(donnees.shape)

# Question 1c
print("Question 1c")
# Remplacement des NaN par 0
# ACP
donnees = donnees.fillna(0)
donneesCR = StandardScaler().fit_transform(donnees)
n, p = donneesCR.shape

# Question 1d
print("Question 1d")
# Affichage de l'A.C.P.
# Variance expliquée
facteurs = nommerColonnes("F", p)
acp = PCA(n_components=p)
acp.fit(donneesCR)
print(acp)

# Question 1e
print("Question 1e")
# print(pca.explained_variance_)
# Variance expliquée en pourcentage
# Calcul des valeurs propres
print(acp.explained_variance_)
print(acp.explained_variance_ratio_ * 100)
valeursPropres = acp.explained_variance_ * (n - 1) / n
print(valeursPropres)

# Question 1f
print("Question 1f")
# Coordonnées des individus
resultatACP = pd.DataFrame({
    "Valeur propre": valeursPropres,
    "Variance (%)": acp.explained_variance_ratio_ * 100,
    "Variance cumulée (%)": np.cumsum(acp.explained_variance_ratio_) * 100
}, index=facteurs)
print(resultatACP.head(10).round(2))

# Question 1g
print("Question 1g")

# Visualisation des individus

# Contribution des individus
coordonnees = pd.DataFrame(acp.transform(donneesCR), index=individus, columns=facteurs)
print(coordonnees[["F1", "F2"]].round(2))
plt.figure(figsize=(10, 8))
plt.scatter(coordonnees["F1"], coordonnees["F2"], s=10)
for code in coordonnees.index:
    plt.annotate(code, (coordonnees.loc[code, "F1"], coordonnees.loc[code, "F2"]), fontsize=7)
plt.axhline(0, color="grey", linewidth=0.5)
plt.axvline(0, color="grey", linewidth=0.5)
plt.xlabel("F1")
plt.ylabel("F2")
plt.title("A.C.P. des dépenses militaires (1949-2025) : mapping des individus")
plt.savefig("img/ACP-individus.png", dpi=150)
plt.close()

# Question 1h
print("Question 1h")

# Qualité de représentation (cosinus carré) des individus

# Coordonnées des variables : cercle de corrélation
coordonneesCarre = coordonnees ** 2
contributions = coordonneesCarre / (n * valeursPropres) * 100
contributions.columns = nommerColonnes("CTR_F", p)
print(contributions["CTR_F1"].sort_values(ascending=False).head(10).round(2))
cosinusCarres = coordonneesCarre.div(coordonneesCarre.sum(axis=1), axis=0)
cosinusCarres.columns = nommerColonnes("COS2_F", p)
print((cosinusCarres["COS2_F1"] + cosinusCarres["COS2_F2"]).sort_values().head(10).round(2))

# Question 1i
print("Question 1i")
# Racine carrée des valeurs propres
# Matrice vide pour avoir les coordonnées
# Création d'un DataFrame
# Visualisation du cercle de corrélation
coordonneesVariables = pd.DataFrame(acp.components_.T * np.sqrt(valeursPropres), index=donnees.columns, columns=facteurs)
print(coordonneesVariables[["F1", "F2"]].round(2))
fig, ax = plt.subplots(figsize=(8, 8))
for annee in coordonneesVariables.index:
    x = coordonneesVariables.loc[annee, "F1"]
    y = coordonneesVariables.loc[annee, "F2"]
    ax.arrow(0, 0, x, y, head_width=0.01, color="steelblue", alpha=0.5)
    if int(annee) % 10 == 0:
        ax.annotate(annee, (x, y), fontsize=8)
ax.add_patch(plt.Circle((0, 0), 1, fill=False))
ax.set_xlim(-1.1, 1.1)
ax.set_ylim(-1.1, 1.1)
ax.set_xlabel("F1")
ax.set_ylabel("F2")
ax.set_title("Cercle des corrélations (années 1949-2025)")
plt.savefig("img/ACP-cercle-correlations.png", dpi=150)
plt.close()

# Question 2
print("Question 2 : Analyse factorielle de correspondances multiples")
# Analyse factorielle de correspondances multiples
# Question 2a
# Question 2b
chiens = ouvrirUnFichier("./data/chiens.csv")
races = chiens["Race"]
variables = chiens[["Taille", "Poids", "Vitesse", "Intelligence", "Affection", "Agressivité", "Fonction", "Origine"]]

# Question 2c
print("Question 2c")
# Calcul du tableau disjonctif complet
tdc = pd.get_dummies(variables, dtype=int)
tdc.index = races
print(tdc)

# Question 2d
print("Question 2d")
acm = prince.MCA(n_components=8, one_hot=False, random_state=0)
acm = acm.fit(tdc)

# Question 2e
print("Question 2e")
# Calcul des valeurs propres
print(acm.eigenvalues_summary)

# Question 2f
print("Question 2f")
# Coordonnées des lignes et des colonnes
coordonneesLignes = acm.row_coordinates(tdc)
coordonneesColonnes = acm.column_coordinates(tdc)
print(coordonneesLignes.round(2))
print(coordonneesColonnes.round(2))

# Question 2g
print("Question 2g")
# Visualiser les deux premiers facteurs
plt.figure(figsize=(10, 8))
plt.scatter(coordonneesLignes[0], coordonneesLignes[1], s=12, color="steelblue", label="Races")
for race in coordonneesLignes.index:
    plt.annotate(race, (coordonneesLignes.loc[race, 0], coordonneesLignes.loc[race, 1]), fontsize=7, color="steelblue")
plt.scatter(coordonneesColonnes[0], coordonneesColonnes[1], s=12, color="firebrick", marker="^", label="Modalités")
for modalite in coordonneesColonnes.index:
    plt.annotate(modalite, (coordonneesColonnes.loc[modalite, 0], coordonneesColonnes.loc[modalite, 1]), fontsize=7, color="firebrick")
plt.axhline(0, color="grey", linewidth=0.5)
plt.axvline(0, color="grey", linewidth=0.5)
plt.xlabel("F1")
plt.ylabel("F2")
plt.title("A.C.M. des races de chiens : deux premiers facteurs")
plt.legend()
plt.savefig("img/ACM-facteurs-1-2.png", dpi=150)
plt.close()

# Question 2h
print("Question 2h")
# Calculer la contribution de l'A.C.M. avec `Prince` des lignes
# Calculer la contribution de l'A.C.M. avec `Prince` des colonnes
print(acm.row_cosine_similarities(tdc).round(2))
print(acm.column_cosine_similarities(tdc).round(2))

# Question bonus
print("Question bonus")
arbre = linkage(coordonnees[["F1", "F2", "F3"]], method="ward")
plt.figure(figsize=(14, 6))
dendrogram(arbre, labels=coordonnees.index.tolist(), leaf_font_size=5)
plt.title("C.A.H. des États (Ward, facteurs F1 à F3 de l'A.C.P.)")
plt.savefig("img/CAH-dendrogramme.png", dpi=150)
plt.close()
classes = pd.Series(fcluster(arbre, t=4, criterion="maxclust"), index=coordonnees.index)
for numero in sorted(classes.unique()):
    print(numero, classes[classes == numero].index.tolist())