import argparse
import json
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


# On sépare les étiquettes en masques 0 et 1 pour charger chaque région comme une ROI
# On garde la grille native et l'affine pour les superposer à la moyenne brute
def exporter_rois_mibrain(resultats):
    image = nib.load(resultats / "regions.nii.gz")
    regions = image.get_fdata()
    dossier = resultats / "rois_mibrain"
    dossier.mkdir(parents=True, exist_ok=True)
    chemins = []
    for etiquette in np.unique(regions[regions > 0]).astype(int):
        masque = (regions == etiquette).astype(np.uint8)
        entete = image.header.copy()
        entete.set_data_dtype(np.uint8)
        entete.set_intent("none")
        entete.set_slope_inter(1, 0)
        chemin = dossier / f"region_{etiquette:02d}.nii.gz"
        nib.save(nib.Nifti1Image(masque, image.affine, entete), chemin)
        chemins.append(chemin)
        print(f"ROI à ouvrir dans MI-Brain : {chemin}")
    (dossier / "liste_rois.txt").write_text(
        "\n".join(chemin.name for chemin in chemins), encoding="utf-8"
    )
    if not chemins:
        print("Aucune région positive à exporter")


# On respecte la taille réelle des voxels pour ne pas écraser les coupes
def afficher_coupe(axe, volume, dimension, indice, zooms, **options):
    directions = [i for i in range(3) if i != dimension]
    coupe = np.take(volume, indice, axis=dimension).T
    return axe.imshow(
        coupe, origin="lower", aspect=zooms[directions[1]] / zooms[directions[0]],
        interpolation="nearest", **options,
    )


# On compare le signal moyen avant correction, sa tendance et le signal corrigé
# La courbe globale sert au contrôle du traitement et ne représente pas une région particulière
def tracer_pretraitement_temporel(courbes, resultats):
    if "signal_brut_moyen" not in courbes:
        print("Relancer l'analyse IRMf pour obtenir la figure de prétraitement temporel")
        return
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), constrained_layout=True)
    brut = courbes["signal_brut_moyen"]
    lisse = courbes["signal_lisse_moyen"]
    corrige = courbes["signal_corrige_moyen"]
    axes[0].plot(brut, label="Moyenne brute")
    axes[0].plot(lisse, label="Moyenne après lissage")
    axes[0].plot(lisse - corrige, "--", label="Constante et tendance retirées")
    axes[0].set(ylabel="Intensité moyenne", title="Contrôle du prétraitement temporel")
    axes[1].plot(corrige, label="Moyenne corrigée")
    axes[1].axhline(0, color="black", linewidth=0.7)
    axes[1].set_ylabel("Intensité résiduelle")
    axes[2].plot(courbes["ideal_brut"], label="Signal idéal fourni")
    axes[2].plot(courbes["ideal"], label="Signal idéal corrigé")
    axes[2].set(xlabel="Indice du volume", ylabel="Amplitude du modèle")
    for axe in axes:
        axe.legend()
    fig.savefig(resultats / "pretraitement_temporel.png", dpi=200)
    plt.close(fig)


# On montre le prétraitement et les régions sur les coupes qui contiennent le plus de voxels retenus
# Les figures restent dans l'espace IRMf et la vue 3D demandée se fait dans MI-Brain
def generer_figures(resultats):
    exporter_rois_mibrain(resultats)
    reference = nib.as_closest_canonical(nib.load(resultats / "moyenne_brute.nii.gz"))
    zooms = reference.header.get_zooms()[:3]
    brute = charger_volume(resultats / "moyenne_brute.nii.gz")
    lissee = charger_volume(resultats / "moyenne_lissee.nii.gz")
    masque = charger_volume(resultats / "masque.nii.gz") > 0
    regions = charger_volume(resultats / "regions.nii.gz").astype(int)
    correlations = charger_volume(resultats / "correlations.nii.gz")
    parametres = json.loads((resultats / "parametres.json").read_text(encoding="utf-8"))
    nombre = int(regions.max())
    couleurs = plt.get_cmap("tab20")(np.linspace(0, 1, max(nombre, 1)))
    palette = ListedColormap(couleurs)
    norme = BoundaryNorm(np.arange(0.5, max(nombre, 1) + 1.5), palette.N)
    vmax = np.percentile(brute[masque], 99)
    z = int(masque.sum(axis=(0, 1)).argmax())
    fig, axes = plt.subplots(3, 3, figsize=(12, 10), constrained_layout=True)
    for dimension, ligne in enumerate(axes):
        autres_axes = tuple(i for i in range(3) if i != dimension)
        indice = int(masque.sum(axis=autres_axes).argmax())
        for axe, volume, titre in zip(ligne, (brute, masque, lissee), ("Moyenne brute", "Masque", "Moyenne lissée")):
            afficher_coupe(axe, volume, dimension, indice, zooms, cmap="gray", vmin=0, vmax=1 if titre == "Masque" else vmax)
            axe.set_title(f"{titre} — {'SCA'[dimension]}")
            axe.set_axis_off()
    fig.savefig(resultats / "pretraitement.png", dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for dimension, (axe, titre) in enumerate(zip(axes, ("Sagittale", "Coronale", "Axiale"))):
        autres_axes = tuple(i for i in range(3) if i != dimension)
        poids = (regions > 0).sum(axis=autres_axes)
        coupe = int(poids.argmax()) if nombre else brute.shape[dimension] // 2
        afficher_coupe(axe, brute, dimension, coupe, zooms, cmap="gray", vmin=0, vmax=vmax)
        couche = afficher_coupe(
            axe, np.ma.masked_equal(regions, 0), dimension, coupe, zooms, cmap=palette,
            norm=norme, alpha=0.8,
        )
        axe.set_title(f"{titre} — coupe {coupe}")
        axe.set_axis_off()
    if nombre:
        fig.colorbar(couche, ax=axes, ticks=np.arange(1, nombre + 1), label="Étiquette de région", shrink=0.7)
    fig.savefig(resultats / "regions_2d.png", dpi=200)
    plt.close(fig)
    if nombre:
        fig, axes = plt.subplots(nombre, 3, figsize=(12, 3.5 * nombre), squeeze=False, constrained_layout=True)
        for etiquette, ligne in enumerate(axes, start=1):
            zone = regions == etiquette
            pic = np.unravel_index(np.argmax(np.where(zone, correlations, -np.inf)), regions.shape)
            for dimension, axe in enumerate(ligne):
                afficher_coupe(axe, brute, dimension, pic[dimension], zooms, cmap="gray", vmin=0, vmax=vmax)
                afficher_coupe(
                    axe, np.ma.masked_where(~zone, regions), dimension, pic[dimension], zooms,
                    cmap=palette, norm=norme, alpha=0.8,
                )
                axe.set_title(f"Région {etiquette} — {'SCA'[dimension]} — coupe {pic[dimension]}")
                axe.set_axis_off()
        fig.savefig(resultats / "regions_detail.png", dpi=180)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    afficher_coupe(axes[0], brute, 2, z, zooms, cmap="gray", vmin=0, vmax=vmax)
    couche = afficher_coupe(
        axes[0], np.ma.masked_where(~masque, correlations), 2, z, zooms,
        cmap="coolwarm", vmin=-1, vmax=1, alpha=0.8,
    )
    axes[0].set(title=f"Corrélations — coupe axiale {z}")
    axes[0].set_axis_off()
    fig.colorbar(couche, ax=axes[0], label="Corrélation r")
    axes[1].hist(correlations[masque], bins=60, color="steelblue")
    axes[1].axvline(parametres["seuil_correlation"], color="red", linestyle="--", label="Seuil retenu")
    axes[1].set(xlabel="Corrélation r", ylabel="Nombre de voxels", title="Distribution dans le masque")
    axes[1].legend()
    fig.savefig(resultats / "correlations.png", dpi=200)
    plt.close(fig)
    with np.load(resultats / "courbes.npz") as courbes:
        tracer_pretraitement_temporel(courbes, resultats)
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
    parser.add_argument("--rois-seulement", action="store_true", help="Exporter uniquement les masques individuels pour MI-Brain")
    args = parser.parse_args()
    if args.rois_seulement:
        exporter_rois_mibrain(args.resultats)
    else:
        generer_figures(args.resultats)


if __name__ == "__main__":
    main()
