import argparse
import os
import sys
from pathlib import Path

# On récupère les chemins et les réglages pour lancer la question 1
def parser_arguments_irmf():
    parser = argparse.ArgumentParser(description="TP3 - Question 1 : analyse IRMf")
    parser.add_argument("fmri", type=Path, help="Image IRMf 4D au format NIfTI")
    parser.add_argument("ideal", type=Path, help="Fichier texte du signal idéal")
    parser.add_argument("sortie", type=Path, help="Dossier des résultats")
    parser.add_argument("--fwhm", type=float, default=5.0, help="Lissage spatial en mm, 0 pour le désactiver")
    parser.add_argument("--seuil", type=float, default=0.5, help="Corrélation positive minimale")
    parser.add_argument("--taille-min", type=int, default=20, help="Nombre minimal de voxels par région")
    parser.add_argument("--nb-regions", type=int, default=5, help="Nombre maximal de régions conservées")
    parser.add_argument("--noms", nargs="+", help="Noms des régions dans l'ordre de corrélation moyenne décroissante")
    return parser.parse_args(sys.argv[2:])


# fonction pour gerer les arguments passes en ligne de commande
def parser_arguments():
    parser = argparse.ArgumentParser(description="Pipeline IRM de diffusion TP3 question 2")
    parser.add_argument("dmri", help="Chemin vers l'image dmri.nii.gz")
    parser.add_argument("grad", help="Chemin vers gradient_directions_b-values.txt")
    parser.add_argument("--out_dir", default="resultats", help="Dossier de sortie")
    parser.add_argument(
        "--format_tenseur",
        choices=["mrtrix", "fsl", "dipy", "nifti"],
        default="mrtrix",
        help="Format d'ordre des coefficients du tenseur",
    )
    parser.add_argument("--n_seeds", type=int, default=100000, help="Nombre de seeds")
    parser.add_argument("--seuil_fa", type=float, default=0.2, help="Seuil de FA pour la matiere blanche")
    parser.add_argument("--angle_max", type=float, default=45.0, help="Angle maximal par pas en degres")
    parser.add_argument("--pas_mm", type=float, default=0.5, help="Taille d'un pas en mm")
    parser.add_argument("--max_etapes", type=int, default=300, help="Nombre max de pas par direction")
    parser.add_argument("--longueur_min", type=float, default=20.0, help="Longueur minimale des fibres en mm")
    return parser.parse_args()


# On lance la question 1 avec irmf ou le traitement de diffusion avec ses arguments habituels
def main():
    if sys.argv[1:2] == ["irmf"]:
        from irmf import analyser_irmf

        analyser_irmf(**vars(parser_arguments_irmf()))
        return

    import irmd

    args = parser_arguments()

    data, affine, zooms, ref_3d, bvecs, bvals = irmd.charger_dmri(args.dmri, args.grad)
    mask = irmd.creer_masque_cerveau(data, bvals)

    tenseurs = irmd.estimer_tenseurs_ols(data, bvecs, bvals, mask)
    tenseurs_fmt = irmd.formater_tenseurs(tenseurs, fmt=args.format_tenseur)
    irmd.sauvegarder_nifti(tenseurs_fmt, affine, os.path.join(args.out_dir, "tenseurs.nii.gz"))

    peaks, fa, adc, rgb = irmd.calculer_parametres_dti(tenseurs, mask)
    irmd.sauvegarder_nifti(peaks, affine, os.path.join(args.out_dir, "peaks.nii.gz"))
    irmd.sauvegarder_nifti(fa, affine, os.path.join(args.out_dir, "fa.nii.gz"))
    irmd.sauvegarder_nifti(adc, affine, os.path.join(args.out_dir, "adc.nii.gz"))
    irmd.sauvegarder_nifti(rgb, affine, os.path.join(args.out_dir, "rgb.nii.gz"))

    print(f"FA moyenne (cerveau) : {fa[mask].mean():.4f} | max : {fa[mask].max():.4f}")
    print(f"ADC moyenne (cerveau) : {adc[mask].mean():.6f} mm^2/s")

    streamlines = irmd.tractographie_deterministe(
        peaks,
        fa,
        zooms,
        n_seeds=args.n_seeds,
        seuil_fa=args.seuil_fa,
        angle_max=args.angle_max,
        pas_mm=args.pas_mm,
        max_etapes=args.max_etapes,
        longueur_min_mm=args.longueur_min,
    )
    print(f"Nombre de streamlines conservees : {len(streamlines)}")

    chemin_trk = os.path.join(args.out_dir, "tractogramme.trk")
    irmd.sauvegarder_tractogramme(streamlines, ref_3d, chemin_trk)


if __name__ == "__main__":
    main()
