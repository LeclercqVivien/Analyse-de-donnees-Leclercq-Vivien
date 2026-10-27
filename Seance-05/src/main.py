#coding:utf8

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy
import scipy.stats
import math

def ouvrirUnFichier(nom):
    with open(nom, "r", encoding='utf-8') as fichier:
        contenu = pd.read_csv(fichier)
    return contenu

def conversionLog(liste):
    log = []
    for element in liste:
        log.append(math.log(element))
    return log

def ordreDecroissant(liste):
    liste.sort(reverse = True)
    return liste

def ordrePopulation(pop, etat):
    ordrepop = []
    for element in range(0, len(pop)):
        if np.isnan(pop[element]) == False:
            ordrepop.append([float(pop[element]), etat[element]])
    ordrepop = ordreDecroissant(ordrepop)
    for element in range(0, len(ordrepop)):
        ordrepop[element] = [element + 1, ordrepop[element][1]]
    return ordrepop

def classementPays(ordre1, ordre2):
    classement = []
    if len(ordre1) <= len(ordre2):
        for element1 in range(0, len(ordre2) - 1):
            for element2 in range(0, len(ordre1) - 1):
                if ordre2[element1][1] == ordre1[element2][1]:
                    classement.append([ordre1[element2][0], ordre2[element1][0], ordre1[element2][1]])
    else:
        for element1 in range(0, len(ordre1) - 1):
            for element2 in range(0, len(ordre2) - 1):
                if ordre2[element2][1] == ordre1[element1][1]:
                    classement.append([ordre1[element1][0], ordre2[element2][0], ordre1[element][1]])
    return classement

# Question 2
print("Question 2")
sipri = ouvrirUnFichier("data/SIPRI-1949-2025.csv")
print(sipri.head())

# Question 3
print("Question 3")
colonne2025 = sipri["2025"]
valeurs2025 = []
for valeur in colonne2025:
    if np.isnan(valeur) == False and valeur != 0:
        valeurs2025.append(valeur)
print(len(valeurs2025))
# "Code ISO" : code ISO du territoire
# "Country" : territory name
# "État" : nom du territoire
# "Continent" : Continent
# "1949","1950","1951","1952","1953","1954","1955","1956","1957","1958","1959","1960","1961","1962","1963","1964","1965","1966","1967","1968","1969","1970","1971","1972","1973","1974","1975","1976","1977","1978","1979","1980","1981","1982","1983","1984","1985","1986","1987","1988","1989","1990","1991","1992","1993","1994","1995","1996","1997","1998","1999","2000","2001","2002","2003","2004","2005","2006","2007","2008","2009","2010","2011","2012","2013","2014","2015","2016","2017","2018","2019","2020","2021","2022","2023","2024","2025" : 77 colonnes des différentes années

# Question 4
print("Question 4")
valeursTriees = ordreDecroissant(valeurs2025)
print(valeursTriees [0], valeursTriees[-1])

# Question 5
print("Question 5")
rangs = list(range(1, len(valeursTriees) + 1))
plt.plot(rangs, valeursTriees)
plt.title("Loi rang-taille des dépenses militaires des États (2025)")
plt.xlabel("Rang")
plt.ylabel("Dépenses militaires (en millions USD courants)")
plt.savefig("rang-taille-2025.png", bbox_inches="tight")
plt.close()

# Question 6
print("Question 6")
logRangs = conversionLog(rangs)
logValeurs = conversionLog(valeursTriees)
plt.plot(logRangs, logValeurs)
plt.title("Loi rang-taille des dépenses militaires des États (2025), échelle log-log")
plt.xlabel("ln(Rang)")
plt.ylabel("ln(Dépenses militaires, millions USD)")
plt.savefig("rang-taille-2025-log.png", bbox_inches="tight")
plt.close()
# Question 7
print("Question 7")
# Mettre ici votre réponse argumentée

# Non, pas avec un seul classement, car dans un test comme celui de Spearman ou Kendall, c'est l'écart de rang d'un même pays entre deux classements qui est comparé.
# Alors, il faudrait réaliser d'autres classements suivant les dépenses militaires des mêmes États pour d'autres années afin de créer les conditions nécessaires à la réalisation d'un test.
# Toutefois, certains pays n'ont pas de données certaines années ; il faut alors les retirer de l'ensemble des tests, ce qui réduit sa représentativité.

# Question 9
print("Question 9")
monde = ouvrirUnFichier("data/Le-Monde-HS-Etats-du-monde-2007-2026.csv")
print(monde.head())

# Question 10
print("Question 10")
etats = list(monde["État"])
pop2007 = list(pd.to_numeric(monde["Pop 2007"], errors="coerce"))
pop2026 = list(monde["Pop 2026"])
densite2007 = list(pd.to_numeric(monde["Densité 2007"], errors="coerce"))
densite2026 = list(monde["Densité 2026"])
print (etats[0:3])
print(pop2007[0:3])

# Question 11
print("Question 11")
ordrePop2007 = ordrePopulation(pop2007, etats)
ordrePop2026 = ordrePopulation(pop2026, etats)
ordreDens2007 = ordrePopulation(densite2007, etats)
ordreDens2026 = ordrePopulation(densite2026, etats)
print(len(ordrePop2007), ordrePop2007[0:3])
print(len(ordrePop2026), ordrePop2026[0:3])
print(len(ordreDens2007), ordreDens2007[0:3])
print(len(ordreDens2026), ordreDens2026[0:3])

# Question 12
print("Question 12")
comparaison2007 = classementPays(ordrePop2007, ordreDens2007)
comparaison2007.sort()
print(len(comparaison2007), comparaison2007[0:3])
comparaison2026 = classementPays(ordrePop2026, ordreDens2026)
comparaison2026.sort()
print(len(comparaison2026), comparaison2026[0:3])

# Question 13
print("Question 13")
rangsPop2007 = []
rangsDens2007 = []
for triplet in comparaison2007:
    rangsPop2007.append(triplet[0])
    rangsDens2007.append(triplet[1])
print(rangsPop2007[0:3], rangsDens2007[0:3])
rangsPop2026 = []
rangsDens2026 = []
for triplet in comparaison2026:
    rangsPop2026.append(triplet[0])
    rangsDens2026.append(triplet[1])
print(rangsPop2026[0:3], rangsDens2026[0:3])

# Question 14
print("Question 14")
spearman2007 = scipy.stats.spearmanr(rangsPop2007, rangsDens2007)
kendall2007 = scipy.stats.kendalltau(rangsPop2007, rangsDens2007)
print("Spearman 2007 : rs =", round(spearman2007.statistic, 2), "p =", round(spearman2007.pvalue, 2))
spearman2026 = scipy.stats.spearmanr(rangsPop2026, rangsDens2026)
kendall2026 = scipy.stats.kendalltau(rangsPop2026, rangsDens2026)
print("Spearman 2026 : rs =", round(spearman2026.statistic, 2), "p =", round(spearman2026.pvalue, 2))