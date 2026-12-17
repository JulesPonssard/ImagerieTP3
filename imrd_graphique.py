import argparse
import os
from pathlib import Path
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


# on lit les arguments pour generer les figures sans hardcoder les fichiers
def parser_arguments():
    parser = argparse.ArgumentParser(description="Generation des figures FA, ADC et RGB pour le TP3")
    parser.add_argument("fa", help="Chemin vers fa.nii.gz")
    parser.add_argument("adc", help="Chemin vers adc.nii.gz")
    parser.add_argument("rgb", help="Chemin vers rgb.nii.gz")
    parser.add_argument("--out_dir", default="resultats", help="Dossier ou enregistrer les images PNG")
    parser.add_argument("--show", action="store_true", help="Afficher les figures a l'ecran")
    parser.add_argument("--tenseurs", help="Tenseurs pour illustrer les six coefficients")
    parser.add_argument("--format_tenseur", choices=["mrtrix", "fsl", "dipy", "nifti"], default="mrtrix")
    parser.add_argument("--longueurs", help="Fichier longueurs.npy produit par l'analyse")
    return parser.parse_args()


# petite fonction pour couper un volume 3D ou RGB selon les 3 plans orthogonaux
def extraire_coupes(volume):
    cx, cy, cz = [s // 2 for s in volume.shape[:3]]
    if volume.ndim == 3:
        sagittale = volume[cx, :, :].T
        coronale = volume[:, cy, :].T
        axiale = volume[:, :, cz].T
    else:
        sagittale = np.transpose(volume[cx, :, :, :], (1, 0, 2))
        coronale = np.transpose(volume[:, cy, :, :], (1, 0, 2))
        axiale = np.transpose(volume[:, :, cz, :], (1, 0, 2))
    return [("Sagittale", sagittale), ("Coronale", coronale), ("Axiale", axiale)]


# on trace les cartes de FA et d'ADC cote a cote avec leurs echelles et unites
def tracer_fa_et_adc(fa, adc, chemin_sortie, zooms=(1, 1, 1)):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    coupes_fa = extraire_coupes(fa)
    coupes_adc = extraire_coupes(adc)

    for j, (titre, img_fa) in enumerate(coupes_fa):
        autres_axes = [i for i in range(3) if i != j]
        aspect = zooms[autres_axes[1]] / zooms[autres_axes[0]]
        im_fa = axes[0, j].imshow(img_fa, cmap="gray", origin="lower", vmin=0.0, vmax=1.0, aspect=aspect)
        axes[0, j].set_title(f"FA - {titre}")
        axes[0, j].axis("off")

    for j, (titre, img_adc) in enumerate(coupes_adc):
        autres_axes = [i for i in range(3) if i != j]
        aspect = zooms[autres_axes[1]] / zooms[autres_axes[0]]
        im_adc = axes[1, j].imshow(img_adc, cmap="gray", origin="lower", vmin=0.0, vmax=0.003, aspect=aspect)
        axes[1, j].set_title(f"ADC - {titre}")
        axes[1, j].axis("off")

    cbar_fa = fig.colorbar(im_fa, ax=axes[0, :], fraction=0.02, pad=0.02)
    cbar_fa.set_label("FA (sans unite)")
    cbar_adc = fig.colorbar(im_adc, ax=axes[1, :], fraction=0.02, pad=0.02)
    cbar_adc.set_label("ADC (mm^2/s)")

    fig.suptitle("Cartes de FA et d'ADC", fontsize=14)
    fig.savefig(chemin_sortie, dpi=200, bbox_inches="tight")
    return fig


# on affiche les 3 vues de la carte RGB directionnelle pour le bonus
def tracer_carte_rgb(rgb, chemin_sortie, zooms=(1, 1, 1)):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    coupes_rgb = extraire_coupes(np.clip(rgb, 0.0, 1.0))

    for j, (titre, img_rgb) in enumerate(coupes_rgb):
        autres_axes = [i for i in range(3) if i != j]
        aspect = zooms[autres_axes[1]] / zooms[autres_axes[0]]
        axes[j].imshow(img_rgb, origin="lower", aspect=aspect)
        axes[j].set_title(f"RGB - {titre}")
        axes[j].axis("off")

    fig.suptitle("Carte RGB (Rouge: G-D, Vert: A-P, Bleu: S-I)", fontsize=13)
    fig.savefig(chemin_sortie, dpi=200, bbox_inches="tight")
    return fig


# On affiche les six coefficients avec la même échelle pour repérer les valeurs incohérentes
# Cette figure complète la visualisation des glyphes dans mrview
def tracer_tenseurs(chemin, format_tenseur, sortie):
    image = nib.as_closest_canonical(nib.load(chemin))
    tenseurs = image.get_fdata()
    if tenseurs.ndim == 5:
        tenseurs = tenseurs[..., 0, :]
    if tenseurs.ndim != 4 or tenseurs.shape[-1] != 6:
        raise ValueError("Le fichier doit contenir six coefficients par voxel")
    ordres = {
        "mrtrix": [0, 1, 2, 3, 4, 5], "fsl": [0, 3, 5, 1, 2, 4],
        "dipy": [0, 2, 5, 1, 3, 4], "nifti": [0, 2, 5, 1, 3, 4],
    }
    tenseurs = tenseurs[..., ordres[format_tenseur]]
    z = tenseurs.shape[2] // 2
    limite = max(float(np.percentile(np.abs(tenseurs[tenseurs != 0]), 98)), 1e-8) if np.any(tenseurs) else 1e-3
    zooms = image.header.get_zooms()
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), constrained_layout=True)
    for indice, (axe, nom) in enumerate(zip(axes.flat, ("Dxx", "Dyy", "Dzz", "Dxy", "Dxz", "Dyz"))):
        couche = axe.imshow(
            tenseurs[:, :, z, indice].T, origin="lower", cmap="coolwarm",
            vmin=-limite, vmax=limite, aspect=zooms[1] / zooms[0],
        )
        axe.set_title(nom)
        axe.set_axis_off()
    fig.colorbar(couche, ax=axes.ravel().tolist(), label="Coefficient (mm²/s)", shrink=0.7)
    fig.suptitle(f"Coefficients du tenseur — coupe axiale {z}")
    fig.savefig(sortie / "coefficients_tenseurs.png", dpi=200)


# On contrôle le masque, les seeds et les valeurs propres négatives sur le b0
def tracer_controle(dossier, sortie):
    noms = ("b0", "masque", "masque_seeding", "valeurs_propres_negatives")
    chemins = [dossier / f"{nom}.nii.gz" for nom in noms]
    if not all(chemin.exists() for chemin in chemins):
        print("Relancer l'analyse IRMd pour obtenir les cartes de contrôle")
        return
    images = [nib.as_closest_canonical(nib.load(chemin)) for chemin in chemins]
    volumes = [image.get_fdata() for image in images]
    zooms = images[0].header.get_zooms()
    vmax = np.percentile(volumes[0][volumes[1] > 0], 99)
    fig, axes = plt.subplots(3, 4, figsize=(15, 10), constrained_layout=True)
    titres = ("b0", "Masque cérébral approché", "Voxels candidats aux seeds", "Valeur propre négative")
    for dimension, ligne in enumerate(axes):
        autres_axes = tuple(i for i in range(3) if i != dimension)
        coupe = int(volumes[1].sum(axis=autres_axes).argmax())
        aspect = zooms[autres_axes[1]] / zooms[autres_axes[0]]
        for indice, (axe, titre) in enumerate(zip(ligne, titres)):
            fond = np.take(volumes[0], coupe, axis=dimension).T
            axe.imshow(fond, origin="lower", cmap="gray", vmax=vmax, vmin=0, aspect=aspect)
            if indice:
                zone = np.ma.masked_equal(np.take(volumes[indice], coupe, axis=dimension).T, 0)
                axe.imshow(zone, origin="lower", cmap="autumn", vmin=0, vmax=1, alpha=0.6, aspect=aspect)
            axe.set_title(f"{titre} — {'SCA'[dimension]}")
            axe.set_axis_off()
    fig.savefig(sortie / "controle_irmd.png", dpi=200)


# On montre les longueurs pour repérer l'effet des limites imposées au suivi
def tracer_longueurs(chemin, sortie):
    longueurs = np.load(chemin)
    fig, axe = plt.subplots(figsize=(9, 4), constrained_layout=True)
    axe.hist(longueurs, bins=50, color="steelblue")
    axe.set(xlabel="Longueur de trajectoire (mm)", ylabel="Nombre de trajectoires", title=f"{longueurs.size} trajectoires conservées")
    fig.savefig(sortie / "longueurs_fibres.png", dpi=200)


# fonction principale qui charge les nifti et sauvegarde les graphiques
def main():
    args = parser_arguments()
    os.makedirs(args.out_dir, exist_ok=True)

    images = [nib.as_closest_canonical(nib.load(chemin)) for chemin in (args.fa, args.adc, args.rgb)]
    if any(image.shape[:3] != images[0].shape[:3] or not np.allclose(image.affine, images[0].affine) for image in images[1:]):
        raise ValueError("Les trois cartes doivent avoir la même grille")
    fa, adc, rgb = [image.get_fdata() for image in images]
    zooms = images[0].header.get_zooms()[:3]

    tracer_fa_et_adc(fa, adc, os.path.join(args.out_dir, "carte_fa_adc.png"), zooms)
    tracer_carte_rgb(rgb, os.path.join(args.out_dir, "carte_rgb.png"), zooms)
    sortie = Path(args.out_dir)
    tracer_controle(Path(args.fa).parent, sortie)
    if args.tenseurs:
        tracer_tenseurs(args.tenseurs, args.format_tenseur, sortie)
    if args.longueurs:
        tracer_longueurs(args.longueurs, sortie)

    if args.show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
