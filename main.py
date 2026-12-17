import argparse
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
    parser.add_argument("--masque", type=Path, help="Masque cérébral vérifié sur la grille IRMf")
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
    parser.add_argument("--masque", type=Path, help="Masque cérébral vérifié sur la grille IRMd")
    return parser.parse_args()


# On récupère les résultats précédents pour les fusionner dans l'espace de diffusion
def parser_arguments_fusion():
    parser = argparse.ArgumentParser(description="TP3 - Question 3 : fusion multimodale")
    parser.add_argument("t1", type=Path)
    parser.add_argument("irmf", type=Path, help="Dossier des résultats de la question 1")
    parser.add_argument("irmd", type=Path, help="Dossier des résultats de la question 2")
    parser.add_argument("sortie", type=Path)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--pas-mm", type=float, default=0.5, help="Pas maximal pour tester les passages dans les régions")
    parser.add_argument("--exclure", type=int, nargs="*", default=[], help="Labels à exclure après vérification anatomique")
    return parser.parse_args(sys.argv[2:])


# On choisit la question sans changer les commandes déjà utilisées
def main():
    if sys.argv[1:2] == ["fusion"]:
        from fusion import analyser_fusion

        analyser_fusion(**vars(parser_arguments_fusion()))
        return

    if sys.argv[1:2] == ["irmf"]:
        from irmf import analyser_irmf

        analyser_irmf(**vars(parser_arguments_irmf()))
        return

    import irmd

    args = parser_arguments()

    irmd.analyser_irmd(**vars(args))


if __name__ == "__main__":
    main()
