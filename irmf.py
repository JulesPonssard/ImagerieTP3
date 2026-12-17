import csv
import json

import nibabel as nib
import numpy as np
from scipy import ndimage


# On garde la plus grande zone lumineuse pour enlever le fond autour du cerveau
# Le seuil vaut 20 % du percentile 98 et le masque reste à vérifier sur les figures
def creer_masque(moyenne):
    intensites = moyenne[moyenne > 0]
    if intensites.size == 0:
        raise ValueError("L'image ne contient aucun signal positif")
    masque = moyenne > 0.2 * np.percentile(intensites, 98)
    masque = ndimage.binary_opening(masque)
    masque = ndimage.binary_closing(masque)
    composantes, nombre = ndimage.label(masque)
    if nombre == 0:
        raise ValueError("Le masque est vide, vérifier les intensités de l'image")
    tailles = np.bincount(composantes.ravel())
    tailles[0] = 0
    return ndimage.binary_fill_holes(composantes == tailles.argmax())


# On lisse seulement dans l'espace et on compense le bord du masque
# La FWHM est convertie en sigma puis en voxels pour chaque axe
def lisser_spatialement(donnees, masque, taille_voxels, fwhm):
    donnees = np.where(masque[..., None], donnees, 0)
    if fwhm == 0:
        return donnees
    sigma = fwhm / np.sqrt(8 * np.log(2)) / np.asarray(taille_voxels)
    poids = ndimage.gaussian_filter(masque.astype(np.float32), sigma)
    lissees = ndimage.gaussian_filter(donnees, sigma=(*sigma, 0))
    lissees /= np.maximum(poids[..., None], np.finfo(np.float32).eps)
    lissees[~masque] = 0
    return lissees


# Chaque ligne contient un instant et chaque colonne correspond à un voxel
# On retire la moyenne et la dérive linéaire aux données comme au signal idéal
# Le produit matriciel calcule ensuite toutes les corrélations de Pearson d'un coup
def calculer_correlations(donnees, ideal, masque):
    signaux = donnees[masque].T.astype(np.float64)
    temps = np.linspace(-1, 1, ideal.size)
    tendance = np.column_stack((np.ones(ideal.size), temps))
    base, _ = np.linalg.qr(tendance)
    signaux -= base @ (base.T @ signaux)
    ideal_corrige = ideal - base @ (base.T @ ideal)
    norme_ideal = np.linalg.norm(ideal_corrige)
    if norme_ideal <= 1e-12 * max(np.linalg.norm(ideal), 1):
        raise ValueError("Le signal idéal est constant ou linéaire après correction")
    normes = np.linalg.norm(signaux, axis=0)
    correlations = np.zeros(normes.shape)
    np.divide(
        ideal_corrige @ signaux,
        norme_ideal * normes,
        out=correlations,
        where=normes > 1e-12,
    )
    carte = np.zeros(masque.shape, dtype=np.float32)
    carte[masque] = np.clip(correlations, -1, 1)
    return carte, signaux, ideal_corrige


# On regroupe les voxels voisins au-dessus du seuil avec une connexité de 26
# On enlève les petites zones puis on garde celles avec la meilleure corrélation moyenne
# Le seuil sert à explorer les données et ne représente pas un test statistique
def segmenter_regions(correlations, masque, seuil, taille_min, nb_regions):
    composantes, nombre = ndimage.label(
        masque & (correlations >= seuil), structure=np.ones((3, 3, 3))
    )
    tailles = np.bincount(composantes.ravel(), minlength=nombre + 1)
    sommes = np.bincount(
        composantes.ravel(), weights=correlations.ravel(), minlength=nombre + 1
    )
    moyennes = sommes / np.maximum(tailles, 1)
    candidats = np.flatnonzero(tailles[1:] >= taille_min) + 1
    ordre = candidats[np.argsort(-moyennes[candidats], kind="stable")][:nb_regions]
    etiquettes = np.zeros(nombre + 1, dtype=np.int32)
    etiquettes[ordre] = np.arange(1, ordre.size + 1)
    return etiquettes[composantes], ordre.size


# On garde la géométrie d'origine pour ouvrir les résultats ensemble dans MI-Brain
def sauvegarder_nifti(donnees, reference, chemin):
    entete = reference.header.copy()
    entete.set_data_dtype(donnees.dtype)
    entete.set_slope_inter(1, 0)
    entete.set_intent("none")
    image = nib.Nifti1Image(donnees, reference.affine, entete)
    nib.save(image, chemin)


# On décrit chaque région et on prépare ses courbes pour le script de figures
# Les noms anatomiques sont à renseigner après repérage dans MI-Brain
def decrire_regions(regions, correlations, signaux, ideal, masque, image, noms):
    nombre = int(regions.max())
    if noms is not None and len(noms) != nombre:
        raise ValueError(f"Il faut fournir {nombre} noms, un par région conservée")
    noms = noms if noms is not None else [f"Region_{i:02d}" for i in range(1, nombre + 1)]
    volume_voxel = abs(np.linalg.det(image.affine[:3, :3]))
    lignes = []
    courbes = np.empty((ideal.size, nombre))
    labels_masque = regions[masque]
    for etiquette, nom in enumerate(noms, start=1):
        zone = regions == etiquette
        indices = np.argwhere(zone)
        centre = nib.affines.apply_affine(image.affine, indices.mean(axis=0))
        pic = indices[np.argmax(correlations[zone])]
        courbes[:, etiquette - 1] = signaux[:, labels_masque == etiquette].mean(axis=1)
        lignes.append({
            "etiquette": etiquette,
            "nom": nom,
            "voxels": int(zone.sum()),
            "volume_mm3": float(zone.sum() * volume_voxel),
            "correlation_moyenne": float(correlations[zone].mean()),
            "correlation_max": float(correlations[zone].max()),
            "centre_x_mm": float(centre[0]),
            "centre_y_mm": float(centre[1]),
            "centre_z_mm": float(centre[2]),
            "pic_i": int(pic[0]),
            "pic_j": int(pic[1]),
            "pic_k": int(pic[2]),
        })
    return lignes, courbes, noms


# On enchaîne la question 1 avec un lissage de 5 mm et un seuil de 0,5 par défaut
# Les mouvements sont déjà corrigés et ideal contient déjà la convolution avec la HRF
def analyser_irmf(fmri, ideal, sortie, fwhm=5.0, seuil=0.5, taille_min=20, nb_regions=5, noms=None, masque=None):
    if not np.isfinite(fwhm) or fwhm < 0 or not 0 < seuil <= 1:
        raise ValueError("La FWHM doit être positive ou nulle et le seuil dans ]0, 1]")
    if taille_min < 1 or nb_regions < 1:
        raise ValueError("La taille minimale et le nombre de régions doivent être positifs")
    image = nib.load(fmri)
    donnees = image.get_fdata(dtype=np.float32)
    signal_ideal = np.loadtxt(ideal, dtype=np.float64).reshape(-1)
    if donnees.ndim != 4 or donnees.shape[-1] < 3:
        raise ValueError("L'IRMf doit être une image 4D avec au moins trois instants")
    if signal_ideal.size != donnees.shape[-1]:
        raise ValueError("Le signal idéal doit avoir autant de valeurs que l'IRMf a de volumes")
    if not np.isfinite(donnees).all() or not np.isfinite(signal_ideal).all():
        raise ValueError("Les données contiennent des valeurs non finies")
    moyenne = donnees.mean(axis=-1)
    chemin_masque = masque
    if chemin_masque is None:
        masque = creer_masque(moyenne)
    else:
        image_masque = nib.load(chemin_masque)
        if image_masque.shape != image.shape[:3] or not np.allclose(image_masque.affine, image.affine):
            raise ValueError("Le masque doit avoir la même grille et la même affine que l'IRMf")
        valeurs_masque = image_masque.get_fdata()
        if not np.isfinite(valeurs_masque).all():
            raise ValueError("Le masque contient des valeurs non finies")
        masque = valeurs_masque > 0
        if not masque.any():
            raise ValueError("Le masque fourni est vide")
    lissees = lisser_spatialement(donnees, masque, image.header.get_zooms()[:3], fwhm)
    correlations, signaux, ideal_corrige = calculer_correlations(lissees, signal_ideal, masque)
    regions, nombre = segmenter_regions(correlations, masque, seuil, taille_min, nb_regions)
    lignes, courbes, noms_regions = decrire_regions(
        regions, correlations, signaux, ideal_corrige, masque, image, noms
    )
    sortie.mkdir(parents=True, exist_ok=True)
    volumes = {
        "moyenne_brute": moyenne,
        "masque": masque.astype(np.uint8),
        "moyenne_lissee": lissees.mean(axis=-1),
        "correlations": correlations,
        "regions": regions,
    }
    for nom, volume in volumes.items():
        sauvegarder_nifti(volume, image, sortie / f"{nom}.nii.gz")
    champs = [
        "etiquette", "nom", "voxels", "volume_mm3", "correlation_moyenne",
        "correlation_max", "centre_x_mm", "centre_y_mm", "centre_z_mm",
        "pic_i", "pic_j", "pic_k",
    ]
    with (sortie / "regions.tsv").open("w", newline="", encoding="utf-8") as fichier:
        tableau = csv.DictWriter(fichier, fieldnames=champs, delimiter="\t")
        tableau.writeheader()
        tableau.writerows(lignes)
    np.savez_compressed(
        sortie / "courbes.npz", ideal=ideal_corrige, signaux=courbes,
        noms=np.asarray(noms_regions, dtype=str),
        ideal_brut=signal_ideal,
        signal_brut_moyen=donnees[masque].mean(axis=0),
        signal_lisse_moyen=lissees[masque].mean(axis=0),
        signal_corrige_moyen=signaux.mean(axis=1),
    )
    parametres = {
        "fmri": str(fmri), "ideal": str(ideal), "nombre_instants": signal_ideal.size,
        "fwhm_mm": fwhm, "seuil_correlation": seuil, "taille_min_voxels": taille_min,
        "masque_fourni": str(chemin_masque) if chemin_masque is not None else None,
        "nombre_max_regions": nb_regions, "nombre_regions": nombre,
        "masque": "Masque externe" if chemin_masque is not None else "20 % du percentile 98 des intensités moyennes positives, morphologie et plus grande composante",
        "derive": "Retrait de la constante et de la tendance linéaire des données et du signal idéal",
        "segmentation": "Corrélations positives, connexité 26, classement par corrélation moyenne",
        "interpretation": "Segmentation exploratoire, sans test statistique ni correction des comparaisons multiples",
        "noms": "Noms anatomiques à vérifier dans MI-Brain, coordonnées dans l'espace natif et non dans un atlas",
        "figure_3d": "Dans MI-Brain, ouvrir moyenne_brute.nii.gz et regions.nii.gz comme labels, afficher les surfaces et enregistrer une capture",
    }
    (sortie / "parametres.json").write_text(
        json.dumps(parametres, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"{nombre} région(s) conservée(s) dans {sortie}")
    if nombre == 0:
        print("Aucune région retenue : vérifier le masque, le seuil et la taille minimale")
    print("Pour la figure 3D, ouvrir moyenne_brute.nii.gz et regions.nii.gz dans MI-Brain")
