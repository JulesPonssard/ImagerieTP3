import csv
import json
from itertools import combinations
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk


# On vérifie les volumes avant de calculer les transformations
def charger_volume(chemin):
    image = nib.load(chemin)
    valeurs = image.get_fdata(dtype=np.float32)
    if valeurs.ndim != 3 or not np.isfinite(valeurs).all():
        raise ValueError(f"Volume 3D fini attendu : {chemin}")
    if not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3, :3])) < 1e-10:
        raise ValueError(f"Affine invalide : {chemin}")
    return image, valeurs


# On garde des intensités comparables pour l'optimisation sans modifier les images originales
def normaliser(image):
    valeurs = sitk.GetArrayFromImage(image)
    positives = valeurs[valeurs > 0]
    if positives.size == 0:
        raise ValueError("Le volume ne contient aucune intensité positive")
    bas, haut = np.percentile(positives, [1, 99])
    if haut <= bas:
        raise ValueError("Le contraste est insuffisant pour le recalage")
    sortie = sitk.GetImageFromArray(np.clip((valeurs - bas) / (haut - bas), 0, 1).astype(np.float32))
    sortie.CopyInformation(image)
    return sortie


# On aligne chaque modalité sur le b0 avec six paramètres et une information mutuelle
def recaler(fixe, mobile, masque, iterations):
    fixe_norm, mobile_norm = normaliser(fixe), normaliser(mobile)
    initiale = sitk.CenteredTransformInitializer(
        fixe_norm, mobile_norm, sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )
    methode = sitk.ImageRegistrationMethod()
    methode.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    methode.SetMetricSamplingStrategy(methode.RANDOM)
    methode.SetMetricSamplingPercentage(0.25, 42)
    methode.SetMetricFixedMask(masque)
    methode.SetInterpolator(sitk.sitkLinear)
    methode.SetOptimizerAsRegularStepGradientDescent(
        learningRate=2.0, minStep=0.001, numberOfIterations=iterations,
        gradientMagnitudeTolerance=1e-6,
    )
    methode.SetOptimizerScalesFromPhysicalShift()
    methode.SetShrinkFactorsPerLevel([4, 2, 1])
    methode.SetSmoothingSigmasPerLevel([2, 1, 0])
    methode.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    methode.SetInitialTransform(initiale, inPlace=False)
    transformation = methode.Execute(fixe_norm, mobile_norm)
    if not np.isfinite(methode.GetMetricValue()) or methode.GetMetricNumberOfValidPoints() == 0:
        raise ValueError("Le recalage ne fournit pas de métrique finie avec des points valides")
    diagnostic = {
        "metrique_finale_moins_information_mutuelle": float(methode.GetMetricValue()),
        "arret": methode.GetOptimizerStopConditionDescription(),
        "points_valides_finaux": int(methode.GetMetricNumberOfValidPoints()),
        "sens": "coordonnees physiques LPS du b0 vers le volume mobile",
    }
    return transformation, diagnostic


# On applique la même transformation aux intensités et aux labels avec la bonne interpolation
def reechantillonner(chemin, reference, transformation, sortie, labels=False):
    image = sitk.ReadImage(str(chemin))
    interpolation = sitk.sitkNearestNeighbor if labels else sitk.sitkLinear
    type_pixel = sitk.sitkUInt16 if labels else sitk.sitkFloat32
    resultat = sitk.Resample(image, reference, transformation, interpolation, 0.0, type_pixel)
    sitk.WriteImage(resultat, str(sortie))


# On convertit tous les points d'une fibre en indices avec un produit de matrices
def labels_aux_points(points, regions, inverse_affine):
    indices = np.floor(points @ inverse_affine[:3, :3].T + inverse_affine[:3, 3] + 0.5).astype(np.int64)
    dedans = ((indices >= 0) & (indices < np.asarray(regions.shape))).all(axis=1)
    labels = np.zeros(len(points), dtype=np.int64)
    labels[dedans] = regions[tuple(indices[dedans].T)]
    return labels


# On ajoute des points entre les sommets pour limiter les régions sautées par un long segment
def densifier(fibre, pas_mm):
    differences = np.diff(fibre, axis=0)
    nombres = np.maximum(1, np.ceil(np.linalg.norm(differences, axis=1) / pas_mm).astype(int))
    segments = np.repeat(np.arange(len(nombres)), nombres)
    debuts = np.repeat(np.cumsum(nombres) - nombres, nombres)
    fractions = (np.arange(nombres.sum()) - debuts) / nombres[segments]
    points = fibre[segments] + fractions[:, None] * differences[segments]
    return np.vstack([points, fibre[-1]])


# On compte chaque fibre une seule fois pour chaque paire de régions qu'elle rencontre
def compter_connexions(chemin_trk, regions, affine, etiquettes, pas_mm, sortie):
    fichier = nib.streamlines.load(str(chemin_trk), lazy_load=True)
    if not np.allclose(fichier.header["voxel_to_rasmm"], affine, atol=1e-3):
        raise ValueError("Le TRK et le b0 ne semblent pas provenir du même espace")
    passage = np.zeros((len(etiquettes), len(etiquettes)), dtype=np.int64)
    extremites = np.zeros_like(passage)
    index = {int(label): i for i, label in enumerate(etiquettes)}
    inverse = np.linalg.inv(affine)
    retenues = []
    nombre = 0
    invalides = 0
    for fibre in fichier.streamlines:
        nombre += 1
        if len(fibre) < 2 or not np.isfinite(fibre).all():
            invalides += 1
            continue
        points = densifier(np.asarray(fibre), pas_mm)
        touches = labels_aux_points(points, regions, inverse)
        visites = [index[int(k)] for k in np.unique(touches) if int(k) in index]
        for i, j in combinations(visites, 2):
            passage[i, j] += 1
            passage[j, i] += 1
        debut, fin = int(touches[0]), int(touches[-1])
        if debut in index and fin in index and debut != fin:
            i, j = index[debut], index[fin]
            extremites[i, j] += 1
            extremites[j, i] += 1
        if len(visites) >= 2:
            retenues.append(np.asarray(fibre, dtype=np.float32))
    tractogramme = nib.streamlines.Tractogram(retenues, affine_to_rasmm=np.eye(4))
    nib.streamlines.save(nib.streamlines.TrkFile(tractogramme, header=fichier.header.copy()),
                        str(sortie / "fibres_connectantes.trk"))
    return passage, extremites, {"fibres_lues": nombre, "fibres_invalides": invalides,
                                "fibres_touchant_plusieurs_regions": len(retenues)}


# On écrit toutes les paires pour distinguer une absence de fibre d'un résultat manquant
def sauvegarder_connexions(sortie, etiquettes, noms, passage, extremites):
    with (sortie / "connexions.tsv").open("w", encoding="utf-8", newline="") as fichier:
        writer = csv.writer(fichier, delimiter="\t")
        writer.writerow(["region_a", "nom_a", "region_b", "nom_b", "fibres_passage", "fibres_extremites", "connectees_passage"])
        for i, j in combinations(range(len(etiquettes)), 2):
            writer.writerow([etiquettes[i], noms[i], etiquettes[j], noms[j], passage[i, j],
                             extremites[i, j], int(passage[i, j] > 0)])
    np.savez(sortie / "connectivite.npz", etiquettes=etiquettes, noms=np.asarray(noms),
             passage=passage, extremites=extremites)
    lignes = [r"\begin{tabular}{rrrr}", r"\toprule",
              r"Région A & Région B & Passage & Extrémités \\", r"\midrule"]
    for i, j in combinations(range(len(etiquettes)), 2):
        lignes.append(f"{etiquettes[i]} & {etiquettes[j]} & {passage[i, j]} & {extremites[i, j]} " + r"\\")
    lignes.extend([r"\bottomrule", r"\end{tabular}"])
    (sortie / "table_connexions.tex").write_text("\n".join(lignes), encoding="utf-8")


# On fusionne les images sans déplacer les fibres ni recalculer les questions précédentes
def analyser_fusion(t1, irmf, irmd, sortie, iterations=200, pas_mm=0.5, exclure=None):
    t1, irmf, irmd, sortie = map(Path, (t1, irmf, irmd, sortie))
    if iterations < 1 or not np.isfinite(pas_mm) or pas_mm <= 0:
        raise ValueError("Le nombre d'itérations et le pas doivent être positifs")
    exclure = set(exclure or [])
    b0, _ = charger_volume(irmd / "b0.nii.gz")
    moyenne, _ = charger_volume(irmf / "moyenne_brute.nii.gz")
    labels_img, labels = charger_volume(irmf / "regions.nii.gz")
    masque_img, masque = charger_volume(irmd / "masque.nii.gz")
    charger_volume(t1)
    if labels_img.shape != moyenne.shape or not np.allclose(labels_img.affine, moyenne.affine):
        raise ValueError("Les régions et la moyenne IRMf doivent partager la même grille")
    if masque_img.shape != b0.shape or not np.allclose(masque_img.affine, b0.affine) or not (masque > 0).any():
        raise ValueError("Le masque de diffusion doit être non vide et sur la grille b0")
    if np.any(labels < 0) or not np.all(labels == np.rint(labels)) or labels.max() > 65535:
        raise ValueError("Les régions doivent être des labels entiers entre 0 et 65535")
    etiquettes = np.unique(labels[labels > 0]).astype(int)
    if not exclure.issubset(set(etiquettes)):
        raise ValueError("Un label à exclure n'existe pas dans les régions de la Q1")
    etiquettes = np.array([k for k in etiquettes if k not in exclure], dtype=int)
    if len(etiquettes) < 2:
        raise ValueError("Il faut au moins deux régions pour rechercher une connexion")
    with (irmf / "regions.tsv").open(encoding="utf-8-sig") as fichier:
        noms_tsv = {int(r["etiquette"]): r["nom"] for r in csv.DictReader(fichier, delimiter="\t")}
    noms = [noms_tsv.get(int(k), f"Region_{k:02d}") for k in etiquettes]
    sortie.mkdir(parents=True, exist_ok=True)
    fixe = sitk.ReadImage(str(irmd / "b0.nii.gz"), sitk.sitkFloat32)
    masque_fixe = sitk.ReadImage(str(irmd / "masque.nii.gz")) > 0
    diagnostics = {}
    for nom, chemin in [("irmf", irmf / "moyenne_brute.nii.gz"), ("t1", t1)]:
        print(f"Recalage rigide de {nom} vers le b0")
        mobile = sitk.ReadImage(str(chemin), sitk.sitkFloat32)
        transformation, diagnostics[nom] = recaler(fixe, mobile, masque_fixe, iterations)
        sitk.WriteTransform(transformation, str(sortie / f"b0_vers_{nom}_LPS.tfm"))
        sitk.WriteTransform(transformation.GetInverse(), str(sortie / f"{nom}_vers_b0_LPS.tfm"))
        reechantillonner(chemin, fixe, transformation, sortie / f"{nom}_sur_b0.nii.gz")
        reechantillonner(chemin, fixe, sitk.Transform(3, sitk.sitkIdentity),
                        sortie / f"{nom}_avant_sur_b0.nii.gz")
        if nom == "irmf":
            reechantillonner(irmf / "regions.nii.gz", fixe, transformation,
                            sortie / "regions_sur_b0.nii.gz", labels=True)
    sitk.WriteImage(fixe, str(sortie / "b0.nii.gz"))
    _, regions = charger_volume(sortie / "regions_sur_b0.nii.gz")
    regions = regions.astype(np.uint16)
    regions[np.isin(regions, list(exclure))] = 0
    pertes = [int(k) for k in etiquettes if not np.any(regions == k)]
    for k in etiquettes:
        nib.save(nib.Nifti1Image((regions == k).astype(np.uint8), b0.affine),
                 sortie / f"region_{k:02d}_sur_b0.nii.gz")
    pas_effectif = min(pas_mm, float(min(b0.header.get_zooms())) / 4)
    passage, extremites, stats = compter_connexions(
        irmd / "tractogramme.trk", regions, b0.affine, etiquettes, pas_effectif, sortie,
    )
    sauvegarder_connexions(sortie, etiquettes, noms, passage, extremites)
    bilan = {"t1": str(t1.resolve()), "irmf": str(irmf.resolve()), "irmd": str(irmd.resolve()),
             "espace": "IRMd natif, grille b0", "modele": "rigide, 6 parametres",
             "iterations_par_niveau": iterations, "pas_echantillonnage_mm": pas_effectif,
             "labels_exclus": sorted(exclure), "labels_disparus_au_reechantillonnage": pertes,
             "recalages": diagnostics, **stats,
             "validation": "Recalage et localisation des régions à contrôler visuellement avant interprétation"}
    (sortie / "bilan_fusion.json").write_text(json.dumps(bilan, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Résultats dans {sortie} : contrôler le recalage puis lire connexions.tsv")
    if pertes:
        print(f"Attention : régions absentes après rééchantillonnage : {pertes}")
