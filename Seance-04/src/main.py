#coding:utf8

import pandas as pd
import math
import scipy
import scipy.stats
import matplotlib.pyplot as plt

# C'est la partie la plus importante dans l'analyse de données. D'une part, elle n'est pas simple à comprendre tant mathématiquement que pratiquement. D'autre, elle constitue une application des probabilités. L'idée consiste à comparer une distribution de probabilité (théorique) avec des observations concrètes. De fait, il faut bien connaître les distributions vues dans la séance précédente afin de bien pratiquer cette comparaison. Les probabilités permettent de définir une probabilité critique à partir de laquelle les résultats ne sont pas conformes à la théorie probabiliste.
# Il n'est pas facile de proposer des analyses de données uniquement dans un cadre univarié. Vous utiliserez la statistique inférentielle principalement dans le cadre d'analyses multivariées. La statistique univariée est une statistique descriptive. Bien que les tests y soient possibles, comprendre leur intérêt et leur puissance d'analyse dans un tel cadre peut être déroutant.
# Peu importe dans quelle théorie vous êtes, l'idée de la statistique inférentielle est de vérifier si ce que vous avez trouvé par une méthode de calcul est intelligent ou stupide. Est-ce que l'on peut valider le résultat obtenu ou est-ce que l'incertitude qu'il présente ne permet pas de conclure ? Peu importe également l'outil, à chaque mesure statistique, on vous proposera un test pour vous aider à prendre une décision sur vos résultats. Il faut juste être capable de le lire.

# Par convention, on place les fonctions locales au début du code après les bibliothèques.
def ouvrirUnFichier(nom):
    with open(nom, "r", encoding="utf-8") as fichier:
        contenu = pd.read_csv(fichier)
    return contenu

def intervalleFluctuation(p, n):
    marge = 1.96*math.sqrt(p*(1-p)/n) 
    bornInf = p-marge 
    bornSup = p+marge
    return round(bornInf, 2), round(bornSup, 2)

def intervalleConfiance (f, n) :
    marge = 1/math.sqrt(n)
    icInf = f-marge 
    icSup = f+marge
    return round(icInf, 2), round(icSup, 2)

# Question 1 : Théorie de l'échantillonnage (intervalles de fluctuation)
# L'échantillonnage se base sur la répétitivité.
print("Question 1")
print("Résultat sur le calcul d'un intervalle de fluctuation")
echantillons = ouvrirUnFichier("data/Echantillonnage-100-Echantillons.csv")
#print(echantillons)
moyennePour = echantillons["Pour"].mean()
moyennePour = round(moyennePour)
print("moyennePour :", moyennePour)
moyenneContre = echantillons["Contre"].mean()
moyenneContre = round(moyenneContre)
print("moyenneContre :", moyenneContre)
moyenneSansOpinion = echantillons["Sans opinion"].mean()
moyenneSansOpinion = round(moyenneSansOpinion)
print("moyenneSansOpinion :", moyenneSansOpinion)
somme = moyennePour + moyenneContre + moyenneSansOpinion
print("somme :", somme)
frequencePour = moyennePour / somme
frequenceContre = moyenneContre / somme
frequenceSansOpinion = moyenneSansOpinion / somme
print("fréquence Pour :", round(frequencePour, 2))
print("fréquence Contre :", round(frequenceContre, 2))
print("fréquence Sans opinion :", round(frequenceSansOpinion, 2))
popPour = 852
popContre = 911
popSansOpinion = 422
sommePop = popPour + popContre + popSansOpinion
print("sommePop :", sommePop)
frequencePopPour = popPour / sommePop
frequencePopContre = popContre / sommePop
frequencePopSansOpinion = popSansOpinion / sommePop
print("fréquence Pop Pour :", round(frequencePopPour, 2))
print("fréquence Pop Contre :", round(frequencePopContre, 2))
print("fréquence Pop Sans opinion :", round(frequencePopSansOpinion, 2))
bornInfPour, bornSupPour = intervalleFluctuation(frequencePopPour, somme)
bornInfContre, bornSupContre = intervalleFluctuation(frequencePopContre, somme)
bornInfSansOpinion, bornSupSansOpinion = intervalleFluctuation(frequencePopSansOpinion, somme)
print("Pour :", bornInfPour, bornSupPour)
print("Contre :", bornInfContre, bornSupContre)
print("Sans opinion :", bornInfSansOpinion, bornSupSansOpinion)
# Question 2 : Théorie de l'estimation (intervalles de confiance)
#L'estimation se base sur l'effectif.
print("Question 2")
print("Résultat sur le calcul d'un intervalle de confiance")
premierEchantillon = list(echantillons.iloc[0])
print(premierEchantillon)
nEchantillon = sum(premierEchantillon)
print(nEchantillon)
fPour = premierEchantillon[0]/nEchantillon
fContre = premierEchantillon[1]/nEchantillon
fSansOpinion = premierEchantillon[2]/nEchantillon
print("fPour :", fPour)
print("fContre :", fContre)
print("fSansOpinion :", fSansOpinion)
icInfPour, icSupPour = intervalleConfiance(fPour, nEchantillon)
icInfContre, icSupContre = intervalleConfiance(fContre, nEchantillon)
icInfSansOpinion, icSupSansOpinion = intervalleConfiance(fSansOpinion, nEchantillon)
print("Pour :", icInfPour, icSupPour)
print("Contre :", icInfContre, icSupContre)
print("Sans opinion :", icInfSansOpinion, icSupSansOpinion)
# Question 3 : Théorie de la décision (tests d'hypothèse)
# La décision se base sur la notion de risques alpha et bêta.
# Comme à la séance précédente, l'ensemble des tests se trouve au lien : https://docs.scipy.org/doc/scipy/reference/stats.html
print("Question 3")
print("Théorie de la décision")
test1 = ouvrirUnFichier("data/Loi-normale-Test-1.csv")
test2 = ouvrirUnFichier("data/Loi-normale-Test-2.csv")
stat1, pvalue1 = scipy.stats.shapiro(test1["Test"])
stat2, pvalue2 = scipy.stats.shapiro(test2["Test"])
print("p-value test 1 :", pvalue1)
print("p-value test 2 :", pvalue2)
print(stat1, stat2)
print(test1["Test"].describe())
print(test2["Test"].describe())
print(test2["Test"].value_counts().sort_index())
plt.hist(test1["Test"], bins=range(-2, 12), align="left", edgecolor="white")
plt.title("Histogramme de la série 1")
plt.xlabel("Valeur")
plt.ylabel("Nombre d'apparitions")
plt.savefig("Histogramme-Serie-1.png")
plt.close()
plt.hist(test2["Test"], bins=range(1, 16), align="left", edgecolor="white")
plt.title("Histogramme de la série 2 (échelle logarithmique)")
plt.xlabel("Valeur")
plt.ylabel("Nombre d'apparitions")
plt.yscale("log")
plt.savefig("Histogramme-Serie-2.png")
plt.close()
# Question bonus
print("Question bonus")
