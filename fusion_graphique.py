import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


# On remet les images dans les mêmes axes pour lire les coupes facilement
def lire(chemin):
    image = nib.as_closest_canonical(nib.load(chemin))
    return image.get_fdata(), np.asarray(image.header.get_zooms()[:3])


# On normalise le contraste pour comparer des modalités aux intensités différentes
def contraste(volume):
    valeurs = volume[volume > 0]
    if valeurs.size == 0:
        return np.zeros_like(volume)
    bas, haut = np.percentile(valeurs, [2, 98])
    return np.clip((volume - bas) / max(haut - bas, 1e-8), 0, 1)


# On affiche une coupe sans déformer la taille physique des voxels
def afficher(ax, volume, axe, indice, zooms, **options):
    autres = [i for i in range(3) if i != axe]
    ax.imshow(np.take(volume, indice, axis=axe).T, origin="lower",
              aspect=zooms[autres[1]] / zooms[autres[0]], **options)
    ax.set_xticks([])
    ax.set_yticks([])


# On montre les contours du b0 avant et après recalage pour repérer les décalages
def controle_recalage(dossier):
    b0, zooms = lire(dossier / "b0.nii.gz")
    b0 = contraste(b0)
    positions = (0.35, 0.5, 0.65)
    for modalite in ("irmf", "t1"):
        avant, _ = lire(dossier / f"{modalite}_avant_sur_b0.nii.gz")
        apres, _ = lire(dossier / f"{modalite}_sur_b0.nii.gz")
        fig, axes = plt.subplots(6, 3, figsize=(12, 18))
        for axe, plan in enumerate(("Sagittal", "Coronal", "Axial")):
            for colonne, fraction in enumerate(positions):
                indice = int((b0.shape[axe] - 1) * fraction)
                for ligne, volume in enumerate((avant, apres)):
                    ax = axes[2 * axe + ligne, colonne]
                    afficher(ax, contraste(volume), axe, indice, zooms, cmap="gray", vmin=0, vmax=1)
                    coupe = np.take(b0, indice, axis=axe).T
                    if coupe.max() > 0.55:
                        ax.contour(coupe, levels=[0.25, 0.55], colors=["cyan", "yellow"], linewidths=0.45)
                    ax.set_title(f"{plan} {indice} — {'avant' if ligne == 0 else 'après'}", fontsize=9)
        fig.suptitle(f"{modalite.upper()} sur la grille b0 — contours b0 cyan et jaune\nContrôle visuel, pas une validation automatique")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(dossier / f"controle_recalage_{modalite}.png", dpi=160)
        plt.close(fig)


# On localise chaque région sur la T1 recalée et on affiche les deux critères de connexion
def figures_connexions(dossier):
    t1, zooms = lire(dossier / "t1_sur_b0.nii.gz")
    regions, _ = lire(dossier / "regions_sur_b0.nii.gz")
    with np.load(dossier / "connectivite.npz") as donnees:
        labels = donnees["etiquettes"]
        noms = donnees["noms"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, cle, titre in zip(axes, ("passage", "extremites"), ("Passage dans les deux régions", "Extrémités dans les deux régions")):
            matrice = donnees[cle]
            image = ax.imshow(np.log1p(matrice), cmap="viridis")
            for i in range(len(labels)):
                for j in range(len(labels)):
                    ax.text(j, i, str(matrice[i, j]), ha="center", va="center", color="white", fontsize=9)
            ax.set_xticks(range(len(labels)), labels, rotation=45)
            ax.set_yticks(range(len(labels)), labels)
            ax.set_title(titre)
            ax.set_xlabel("Numéro de région")
            fig.colorbar(image, ax=ax, label="log(1 + nombre de trajectoires)", shrink=0.7)
        fig.tight_layout()
        fig.savefig(dossier / "connectivite.png", dpi=180)
        plt.close(fig)
        fig, axes = plt.subplots(len(labels), 3, figsize=(10, 3 * len(labels)), squeeze=False)
        fond = contraste(t1)
        for ligne, (label, nom) in enumerate(zip(labels, noms)):
            masque = regions == label
            points = np.argwhere(masque)
            if not len(points):
                for ax in axes[ligne]:
                    ax.text(0.5, 0.5, f"{nom} : absente après recalage", ha="center")
                    ax.axis("off")
                continue
            centre = points.mean(axis=0)
            centre = points[np.argmin(np.sum((points - centre) ** 2, axis=1))]
            for axe, plan in enumerate(("Sagittal", "Coronal", "Axial")):
                ax = axes[ligne, axe]
                afficher(ax, fond, axe, centre[axe], zooms, cmap="gray", vmin=0, vmax=1)
                afficher(ax, np.ma.masked_where(~masque, masque), axe, centre[axe], zooms,
                         cmap="autumn", vmin=0, vmax=1, alpha=0.65, interpolation="nearest")
                ax.set_title(f"{nom} — {plan}")
        fig.tight_layout()
        fig.savefig(dossier / "regions_sur_t1.png", dpi=160)
        plt.close(fig)


# On produit les figures à partir des résultats sans refaire le recalage
def main():
    parser = argparse.ArgumentParser(description="Figures de la question 3")
    parser.add_argument("dossier", type=Path)
    args = parser.parse_args()
    controle_recalage(args.dossier)
    figures_connexions(args.dossier)


if __name__ == "__main__":
    main()
