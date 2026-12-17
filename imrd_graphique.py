import argparse
import os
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
def tracer_fa_et_adc(fa, adc, chemin_sortie):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    coupes_fa = extraire_coupes(fa)
    coupes_adc = extraire_coupes(adc)

    for j, (titre, img_fa) in enumerate(coupes_fa):
        im_fa = axes[0, j].imshow(img_fa, cmap="gray", origin="lower", vmin=0.0, vmax=1.0)
        axes[0, j].set_title(f"FA - {titre}")
        axes[0, j].axis("off")

    for j, (titre, img_adc) in enumerate(coupes_adc):
        im_adc = axes[1, j].imshow(img_adc, cmap="gray", origin="lower", vmin=0.0, vmax=0.003)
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
def tracer_carte_rgb(rgb, chemin_sortie):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    coupes_rgb = extraire_coupes(np.clip(rgb, 0.0, 1.0))

    for j, (titre, img_rgb) in enumerate(coupes_rgb):
        axes[j].imshow(img_rgb, origin="lower")
        axes[j].set_title(f"RGB - {titre}")
        axes[j].axis("off")

    fig.suptitle("Carte RGB (Rouge: G-D, Vert: A-P, Bleu: S-I)", fontsize=13)
    fig.savefig(chemin_sortie, dpi=200, bbox_inches="tight")
    return fig


# fonction principale qui charge les nifti et sauvegarde les graphiques
def main():
    args = parser_arguments()
    os.makedirs(args.out_dir, exist_ok=True)

    fa = nib.load(args.fa).get_fdata()
    adc = nib.load(args.adc).get_fdata()
    rgb = nib.load(args.rgb).get_fdata()

    tracer_fa_et_adc(fa, adc, os.path.join(args.out_dir, "carte_fa_adc.png"))
    tracer_carte_rgb(rgb, os.path.join(args.out_dir, "carte_rgb.png"))

    if args.show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
