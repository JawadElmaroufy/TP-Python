import numpy as np
import timeit
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_sample_image
import matplotlib.pyplot as plt
rng = np.random.default_rng(0)


print("=========================================================tp1=========================================================")
print("=======================tp1_Exercice 1=======================")
print("1-\n")

a=np.array([1,2,3,4,5,6,7,8,9,10,11,12])
M=a.reshape(3,4)
print(a,"\n")
print(M,"\n")

print("2-\n")

print(M.shape , "\n" , M.dtype , "\n", M.ndim ,"\n" , M.itemsize ,"\n" )


print("3-\n")

l= np.linspace(0,1,5)
print(l,"\n")

print("4-\n")

I=np.identity(3)
print(I,"\n")
tab = np.full((2,3),7)
print(tab,"\n")

print("=======================tp1_Exercice 2=======================")

print("1-\n")
print(M[1],"\n")
print(M[:,-1],"\n")
print(M[0:2,1:3],"\n")

print("2-\n")
masque_pairs = M % 2 == 0
pairs = M[masque_pairs]
print("elements pairs :", pairs)
print("Nombre d'elements pairs :", pairs.size)

print("2-\n")
masque=M.copy()
masque[masque > 9] = 0
print(masque,"\n")

print("3-\n")
M_tran=M[:,::-1]
print(M_tran,"\n")

print("=======================tp1_Exercice 3=======================")
notes = np.array([[12, 14, 9], [15, 11, 16], [8, 7, 10], [18, 17, 19],
[10, 12, 11], [13, 9, 14], [6, 10, 8], [16, 15, 12]], dtype=float)

print("1-\n")

moy_matieres = notes.mean(axis=0)
moy_etudiants = notes.mean(axis=1)
print("Moyenne par matiere:", moy_matieres)
print("Moyenne par etudiant:", moy_etudiants)

print("2-\n")

coeffs = np.array([3, 2, 2])
moy_ponderee = (notes @ coeffs) / coeffs.sum()
print( moy_ponderee)

print("3-\n")

index=np.argmax(moy_ponderee)
print(index)
nb=np.sum(moy_ponderee>=10)
print(nb)

print("4-\n")
notes_std = (notes - notes.mean(axis=0)) / notes.std(axis=0)
print("Nouvelles moyennes ", notes_std.mean(axis=0))
print("Nouveaux écarts-types :", notes_std.std(axis=0))

print("=======================tp1_Exercice 4=======================")

print("1-\n")
A = np.array([[2, 1, -1], [1, -1, 2], [3, 2, 1]], dtype=float)
b = np.array([3, 1, 10], dtype=float)

x = np.linalg.solve(A, b)
print(x,"\n")
print("verifier Ax == b :", np.allclose(A @ x, b))

print("2-\n")

det_A = np.linalg.det(A)
print(det_A,"\n")
A_inv = np.linalg.inv(A)
print(A_inv,"\n")
print(np.allclose(A @ A_inv , np.eye(3)))

print("3-\n")

S = np.array([[2, 1], [1, 2]], dtype=float)
vp,vp=np.linalg.eigh(S)
print(vp,"\n")

print("=======================tp1_Exercice 5=======================")

print("1-\n")
tir = rng.normal(loc=10, scale=2, size=100_000)
print("Moyenne  :", tir.mean())
print("ecart-type  :", tir.std())
print("Proportion > 12 :", np.mean(tir > 12))

print("2-\n")

N = 1_000_000
points = rng.uniform(0, 1, size=(N, 2))
dans_quart_disque = (points[:, 0] ** 2 + points[:, 1] ** 2) <= 1
pi_estime = 4 * np.mean(dans_quart_disque)
print(f"Estimation de pi : {pi_estime} (erreur : {abs(pi_estime - np.pi):.5f})")

print("3-\n")

def somme_carres_python():
    total = 0
    for i in range(1_000_000):
        total += i**2
    return total


def somme_carres_numpy():
    arr = np.arange(1_000_000, dtype=np.int64)
    return np.sum(arr**2)


t_python = timeit.timeit(somme_carres_python, number=10)
t_numpy = timeit.timeit(somme_carres_numpy, number=10)

print(f"Temps Python (10 exécutions) : {t_python:.4f} s")
print(f"Temps NumPy  (10 exécutions) : {t_numpy:.4f} s")
print(f"Facteur de gain (speedup) : {t_python / t_numpy:.1f}x plus rapide")

print("=======================tp1_Exercice 6=======================")

print("1-\n")

china = load_sample_image("china.jpg")
img_gris = china.mean(axis=2)

print("2-\n")

U, S, Vt = np.linalg.svd(img_gris, full_matrices=False)

energie_totale = np.sum(S**2)

for k in [10, 50]:
   
    img_reconstruite = (U[:, :k] * S[:k]) @ Vt[:k, :]

   
    energie_k = np.sum(S[:k] ** 2) / energie_totale
    print(f"k = {k:2d} -> eenergiee conservee : {energie_k * 100:.2f} %")





print("=========================================================tp2=========================================================")







import numpy as np
import pandas as pd

print("=======================tp2_Exercice 1=======================")
print("1-\n")

etu = pd.read_csv("donnees\etudiants.csv", parse_dates=["date_inscription"])

print("2-\n")

print("dimensions :\n",etu.shape ,"\n" ,"\ntypes :\n", etu.dtypes , "\n","\n les 3 lignes :\n", etu.head(3) ,"\n" ,"\n le resume statique des colonnes numeriques :\n", etu.describe ,"\n")

print("3-\n") 

print("Valeurs manquantes",etu.isna().sum(), "\n")
print("lignes dupliquées",etu.duplicated().sum(), "\n")
etu = etu.drop_duplicates()

print("4-\n") 

print("effictif : \n",etu["filiere"].value_counts) 
print("effictif : \n",etu["filiere"].value_counts(normalize=True).round(3).to_dict()) 

print("=======================tp2_Exercice 2=======================")

print("1-\n") 

print(etu.loc[:5, ["matricule", "filiere", "note_info"]])

print("2-\n")

print(etu[(etu["note_info"]>= 14)&(etu["filiere"] == "Informatique")])
print("il sont : \n",len(etu[(etu["note_info"]>= 14)&(etu["filiere"] == "Informatique")]))

print("3-\n")

print(etu.query("age> 22 and ville in ['Rabat','Casablanca'] and sexe =='F'"),"\n")

print("4-\n")

print(etu.nlargest(3,"heures_etude"))

print("=======================tp2_Exercice 3=======================")

print("1-\n")

matieres = ["note_info", "note_math", "note_phys"]  
etu[matieres] = etu[matieres].fillna(
    etu.groupby("filiere")[matieres].transform("median"))

print("2-\n")

etu['moyenne'] = etu[['note_info', 'note_math', 'note_phys']].mean(axis=1)
etu['admis'] = etu['moyenne'] >= 10
bins = [0, 10, 12, 14, 16, 20]
labels = ["Ajourné", "Passable", "Assez Bien", "Bien", "Très Bien"]

etu["mention"] = pd.cut(etu["moyenne"], bins=bins, labels=labels, right=False)
print("3-\n")

etu['moyenne'] = pd.cut(etu['moyenne'] , bins = [-np.inf, 10, 12, 14, 16, np.inf] , labels=['Ajourné', 'Passable', 'AB', 'Bien', 'TB'] , right=False)


print("4-\n")

print("Taux d'admission par filière (%) :\n", etu.groupby('filiere')['admis'].mean() * 100)

print("\nRépartition des mentions :\n", etu['mention'].value_counts())



print("=======================tp2_Exercice 4=======================")


print("1-\n")

etu['moyenne'] = pd.to_numeric(etu['moyenne'], errors='coerce')
etu['heures_etude'] = pd.to_numeric(etu['heures_etude'], errors='coerce')
stats_filiere = etu.groupby('filiere').agg(
    effectif=('matricule', 'count'),
    moyenne_generale=('moyenne', 'mean'),
    meilleure_moyenne=('moyenne', 'max'),
    heures_etude_moyen=('heures_etude', 'mean')
)
print(stats_filiere)

print("2-\n")

tableau_croise = etu.pivot_table(
    values='moyenne',
    index='filiere',
    columns='sexe',
    aggfunc='mean'
)
print(tableau_croise)

print("3-\n")


print(f"Corrélation globale : " , etu['heures_etude'].corr(etu['moyenne']))




print("=======================tp2_Exercice 5=======================")
print("1-\n")

fil = pd.read_csv("donnees/filieres.csv")

nb_ligne = len(etu)

merged = pd.merge(
    etu, 
    fil, 
    on="filiere", 
    how="left", 
    validate="many_to_one"
)


assert len(merged) == nb_ligne , "nb ligne changee !!!!!!!!!!!!!!"
print("nb des lignes verifie sont : ", len(merged))

print("2-\n")

effectifs = etu.groupby("filiere").size().reset_index(name="effectif")
bilan_filieres = pd.merge(fil, effectifs, on="filiere", how="left")
bilan_filieres["effectif"] = bilan_filieres["effectif"].fillna(0)


bilan_filieres["taux_remplissage"] = bilan_filieres["effectif"] / bilan_filieres["capacite"]
print(bilan_filieres[["filiere", "taux_remplissage"]])

print("=======================tp2_Exercice 6=======================")

print("1-\n")

ventes = pd.read_csv("donnees/ventes.csv", parse_dates=["date"])
print("Valeurs manquantes par colonne :\n", ventes.isna().sum())
ventes = ventes.dropna(subset=["quantite"])
ventes["ca"] = ventes["quantite"] * ventes["prix_unitaire"]

print("2-\n")

ventes_index_date = ventes.set_index("date")
ca_mensuel = ventes_index_date["ca"].resample("ME").sum()

meilleur_mois = ca_mensuel.idxmax()
meilleur_ca = ca_mensuel.max()
print("Chiffre d'affaires mensuel :\n", ca_mensuel)
print(f"Meilleur mois : {meilleur_mois.strftime('%Y-%m')} avec un CA de {meilleur_ca}")

print("3-\n")
ca_cat_reg = pd.pivot_table(
    ventes, 
    values="ca", 
    index="categorie", 
    columns="region", 
    aggfunc="sum", 
    fill_value=0
)
print("CA par catégorie et région :\n", ca_cat_reg)


produit_top = ventes.groupby("produit")["quantite"].sum().idxmax()
print("Produit le plus vendu en quantité :", produit_top)

print("4#-\n")
ca_hebdo = ventes_index_date["ca"].resample("W").sum()
moyenne_glissante_4s = ca_hebdo.rolling(window=4).mean()
print("Moyenne glissante sur 4 semaines :\n", moyenne_glissante_4s)





print("=========================================================tp3=========================================================")







print("=======================tp3_Exercice 1=======================")

x = np.linspace(0, 4 * np.pi, 500)
f = np.exp(-x / 4) * np.cos(2 * x)
sup = np.exp(-x / 4)
inf = -np.exp(-x / 4)

fig, ax = plt.subplots(figsize=(6, 3.2))

ax.plot(x, f, label=r"$f(x) = e^{-x/4}\cos(2x)$", lw=2)
ax.plot(x, sup, label=r"enveloppe $\pm e^{-x/4}$", ls="--", color="gray", lw=1.2)
ax.plot(x, inf, ls="--", color="gray", lw=1.2)

x_max = np.pi - 0.124
y_max = np.exp(-x_max / 4) * np.cos(2 * x_max)
ax.annotate(
    "Premier max local",
    xy=(x_max, y_max),
    xytext=(x_max + 1.2, y_max + 0.35),
    arrowprops=dict(arrowstyle="->", color="black", lw=0.8)
)

ax.set(xlabel="x (rad)", ylabel="amplitude", title="Oscillation amortie et son enveloppe")
ax.legend(loc="upper right")
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig("exercice1.png", dpi=150)
plt.show()

print("=======================tp3_Exercice 2=======================")

met = pd.read_csv("donnees/meteo.csv", parse_dates=["date"]).set_index("date")
fig, ax = plt.subplots(figsize=(8, 3.2)) 
ax.plot(met.index, met["temp_max"], color="lightcoral", lw=0.8 , label="Température max")
ax.plot(met.index, met["temp_max"].rolling(15, center= True).mean(), color="darkred", lw=2 , label="Moyenne glissante (15 j)")
ax.set(xlabel="Date", ylabel="Température (°C)", title="Température maximale et pluie quotidienne")
ax.legend(loc="upper left")
ax2 = ax.twinx()
b1 = ax2.bar(met.index, met["pluie_mm"], color="steelblue", alpha=0.6, label="Pluie (mm)")
ax2.set_ylabel("Pluie (mm)", color="steelblue")

fig.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].hist(met["temp_max"], bins=20, color="coral", edgecolor="white")
axes[0].set(xlabel="Température max (°C)", ylabel="Effectif", title="Distribution des températures max")


met["mois"] = met.index.month
sns.boxplot(data=met, x="mois", y="temp_max", ax=axes[1], color="lightblue")
axes[1].set(xlabel="Mois", ylabel="Température max (°C)", title="Température max par mois")

fig.tight_layout()
plt.show()

mois_chaud = met.groupby("mois")["temp_max"].mean().idxmax()
mois_pluvieux = met.groupby("mois")["pluie_mm"].sum().idxmax()

print(f"Le mois le plus chaud est le mois : {mois_chaud}")
print(f"Le mois le plus pluvieux (total) est le mois : {mois_pluvieux}")

print("=======================tp3_Exercice 3=======================")

etu = pd.read_csv("donnees/etudiants.csv").drop_duplicates()
etu["moyenne"] = etu[["note_math", "note_info", "note_phys"]].mean(axis=1)

fig, ax = plt.subplots(figsize=(6.5, 4))
sns.boxplot(data=etu, x="filiere", y="moyenne", ax=ax)
ax.set(xlabel="Filière", ylabel="Moyenne (/20)", title="Répartition des moyennes par filière")
fig.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(6.5, 4))
sns.histplot(data=etu, x="moyenne", hue="sexe", kde=True, ax=ax)
ax.set(xlabel="Moyenne (/20)", ylabel="Effectif", title="Distribution de la moyenne par sexe")
fig.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(6.5, 4))
sns.countplot(data=etu, x="filiere", hue="sexe", ax=ax)
ax.set(xlabel="Filière", ylabel="Nombre d'étudiants", title="Effectifs par filière et par sexe")
fig.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(6.5, 4))
sns.regplot(data=etu, x="heures_etude", y="moyenne", ax=ax)
ax.set(
    xlabel="Heures d'étude / semaine (h)",
    ylabel="Moyenne (/20)",
    title="Relation entre heures d'étude et moyenne"
)
fig.tight_layout()
plt.show()

print("=======================tp3_Exercice 4=======================")


vars_num = ["age", "heures_etude", "absences", "note_math", "note_info", "note_phys", "moyenne"]
corr = etu[vars_num].corr()

fig, ax = plt.subplots(figsize=(7, 5.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, center=0, ax=ax)
ax.set_title("Matrice de corrélation des variables numériques")
fig.tight_layout()
plt.show()


corr_sans_moy = corr.drop(index="moyenne", columns="moyenne")

np.fill_diagonal(corr_sans_moy.values, 0)
max_pair = corr_sans_moy.abs().unstack().idxmax()
val_corr = corr_sans_moy.loc[max_pair]
print(f"Variables les plus corrélées (hors moyenne) : {max_pair[0]} et {max_pair[1]} (r = {val_corr:.2f})")


sns.pairplot(
    etu,
    vars=["heures_etude", "note_math", "note_info", "note_phys"],
    hue="filiere",
    corner=True
)
plt.show()

print("=======================tp3_Exercice 5========================")

categories = ["Option A", "Option B"]
valeurs = [97, 99]

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))


axes[0].bar(categories, valeurs, color=["red", "blue"], width=0.5)
axes[0].set_ylim(95, 100)
axes[0].set(xlabel="Catégorie", ylabel="Score (%)", title="Version tronquée (axe y à 95)")


axes[1].bar(categories, valeurs, color=["#5cb85c", "#428bca"], width=0.5)
axes[1].set_ylim(0, 105)
axes[1].set(xlabel="Catégorie", ylabel="Score (%)", title="Version honnête (axe y à 0)")

fig.tight_layout()
fig.savefig("exercice5_critique.png", dpi=150)
plt.show()















