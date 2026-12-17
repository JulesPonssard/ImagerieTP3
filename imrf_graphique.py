import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import nibabel as nib
import numpy as np


# On met chaque courbe à la même échelle pour comparer sa forme au signal idéal
def normaliser(courbes):
    centrees = courbes - courbes.mean(axis=0)
    return centrees / np.maximum(centrees.std(axis=0), 1e-12)


# On charge les cartes dans une orientation commune pour faciliter la lecture des coupes
def charger_volume(chemin):
    return nib.as_closest_canonical(nib.load(chemin)).get_fdata()


# On montre le prétraitement et les régions sur les coupes qui contiennent le plus de voxels retenus
# Les figures restent dans l'espace IRMf et la vue 3D demandée se fait dans MI-Brain
def generer_figures(resultats):
    brute = charger_volume(resultats / "moyenne_brute.nii.gz")
    lissee = charger_volume(resultats / "moyenne_lissee.nii.gz")
    masque = charger_volume(resultats / "masque.nii.gz") > 0
    regions = charger_volume(resultats / "regions.nii.gz").astype(int)
    nombre = int(regions.max())
    couleurs = plt.get_cmap("tab20")(np.linspace(0, 1, max(nombre, 1)))
    palette = ListedColormap(couleurs)
    norme = BoundaryNorm(np.arange(0.5, max(nombre, 1) + 1.5), palette.N)
    vmax = np.percentile(brute[masque], 99)
    z = int(masque.sum(axis=(0, 1)).argmax())
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for axe, volume, titre in zip(axes, (brute, masque, lissee), ("Moyenne brute", "Masque", "Moyenne lissée")):
        axe.imshow(volume[:, :, z].T, origin="lower", cmap="gray", vmin=0, vmax=1 if titre == "Masque" else vmax)
        axe.set_title(titre)
        axe.set_axis_off()
    fig.savefig(resultats / "pretraitement.png", dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for dimension, (axe, titre) in enumerate(zip(axes, ("Sagittale", "Coronale", "Axiale"))):
        autres_axes = tuple(i for i in range(3) if i != dimension)
        poids = (regions > 0).sum(axis=autres_axes)
        coupe = int(poids.argmax()) if nombre else brute.shape[dimension] // 2
        fond = np.take(brute, coupe, axis=dimension).T
        labels = np.take(regions, coupe, axis=dimension).T
        axe.imshow(fond, origin="lower", cmap="gray", vmin=0, vmax=vmax)
        couche = axe.imshow(
            np.ma.masked_equal(labels, 0), origin="lower", cmap=palette,
            norm=norme, alpha=0.8, interpolation="nearest",
        )
        axe.set_title(f"{titre} — coupe {coupe}")
        axe.set_axis_off()
    if nombre:
        fig.colorbar(couche, ax=axes, ticks=np.arange(1, nombre + 1), label="Étiquette de région", shrink=0.7)
    fig.savefig(resultats / "regions_2d.png", dpi=200)
    plt.close(fig)
    with np.load(resultats / "courbes.npz") as courbes:
        fig, axe = plt.subplots(figsize=(11, 4), constrained_layout=True)
        axe.plot(normaliser(courbes["ideal"]), color="black", linestyle="--", label="Signal idéal", linewidth=2)
        for indice, nom in enumerate(courbes["noms"]):
            axe.plot(normaliser(courbes["signaux"][:, indice]), color=couleurs[indice], label=nom)
        axe.set(xlabel="Indice du volume temporel", ylabel="Signal centré réduit", title="Signaux après retrait de la dérive")
        axe.legend()
        fig.savefig(resultats / "courbes_regions.png", dpi=200)
        plt.close(fig)
    print(f"Figures enregistrées dans {resultats}")


# On donne le dossier produit par main pour générer les figures séparément
def main():
    parser = argparse.ArgumentParser(description="Figures de la question 1 du TP3")
    parser.add_argument("resultats", type=Path, help="Dossier des résultats de main")
    args = parser.parse_args()
    generer_figures(args.resultats)


if __name__ == "__main__":
    main()
