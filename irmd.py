import os
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from dipy.io.stateful_tractogram import Space, StatefulTractogram
from dipy.io.streamline import save_tractogram


# on charge le volume dmri et le fichier texte des gradients et b-values
def charger_dmri(chemin_dmri, chemin_grad):
    img = nib.load(chemin_dmri)
    data = img.get_fdata(dtype=np.float32)
    if data.ndim != 4 or min(data.shape[:3]) < 2 or not np.isfinite(data).all():
        raise ValueError("Il faut une image IRMd 4D avec des valeurs finies")
    affine = img.affine
    zooms = img.header.get_zooms()[:3]
    ref_3d = nib.Nifti1Image(data[..., 0].astype(np.float32), affine)

    grads = np.loadtxt(chemin_grad, dtype=np.float64, ndmin=2)
    if grads.shape != (data.shape[-1], 4) or not np.isfinite(grads).all():
        raise ValueError("Il faut une ligne de quatre valeurs par volume de diffusion")
    bvecs = grads[:, :3]
    bvals = grads[:, 3]
    normes = np.linalg.norm(bvecs, axis=1, keepdims=True)
    if np.any(bvals < 0) or not np.any(bvals <= 10):
        raise ValueError("Les b-values doivent être positives ou nulles avec au moins un volume b0")
    if np.any((bvals > 10) & (normes[:, 0] == 0)):
        raise ValueError("Un gradient de diffusion a une direction nulle")
    bvecs = np.divide(bvecs, normes, out=np.zeros_like(bvecs), where=normes > 0)
    return data, affine, zooms, ref_3d, bvecs, bvals


# On seuil le b0 puis on garde la plus grande composante après une ouverture
# Ce masque enlève une partie du fond mais doit être vérifié avant de lancer le suivi
def creer_masque_cerveau(data, bvals, ratio_seuil=0.1):
    indices_b0 = bvals <= 10.0
    if np.any(indices_b0):
        b0 = np.mean(data[..., indices_b0], axis=-1)
    else:
        b0 = data[..., 0]
    positifs = b0[b0 > 0]
    if positifs.size == 0:
        raise ValueError("Le b0 ne contient aucun signal positif")
    seuil = ratio_seuil * np.percentile(positifs, 95)
    masque = ndimage.binary_opening(b0 > seuil, iterations=2)
    composantes, nombre = ndimage.label(masque)
    if nombre == 0:
        raise ValueError("Le masque de diffusion est vide")
    tailles = np.bincount(composantes.ravel())
    tailles[0] = 0
    masque = composantes == tailles.argmax()
    return ndimage.binary_fill_holes(ndimage.binary_closing(masque))


# on monte la matrice de design B pour resoudre le tenseur aux moindres carres
def construire_matrice_design(bvecs, bvals):
    gx = bvecs[:, 0]
    gy = bvecs[:, 1]
    gz = bvecs[:, 2]
    B = np.column_stack([
        bvals * gx * gx,
        bvals * gy * gy,
        bvals * gz * gz,
        2.0 * bvals * gx * gy,
        2.0 * bvals * gx * gz,
        2.0 * bvals * gy * gz,
        -np.ones_like(bvals),
    ])
    return B


# ici on estime tous les tenseurs d'un coup par produit matriciel sans boucle sur les voxels
def estimer_tenseurs_ols(data, bvecs, bvals, mask):
    B = construire_matrice_design(bvecs, bvals)
    if np.linalg.matrix_rank(B) < 7:
        raise ValueError("Les gradients ne permettent pas d'estimer les sept paramètres du modèle")
    B_pinv = np.linalg.pinv(B)

    S_mask = data[mask]
    Y = -np.log(np.maximum(S_mask, 1e-12)).T
    X_sol = B_pinv @ Y

    tenseurs = np.zeros((*data.shape[:3], 6), dtype=np.float64)
    tenseurs[mask] = X_sol[:6].T
    return tenseurs


# petite fonction pour trier les 6 coefficients du tenseur selon le viewer voulu
def formater_tenseurs(tenseurs, fmt="mrtrix"):
    ordres = {
        "mrtrix": [0, 1, 2, 3, 4, 5],
        "fsl": [0, 3, 4, 1, 5, 2],
        "dipy": [0, 3, 1, 4, 5, 2],
        "nifti": [0, 3, 1, 4, 5, 2],
    }
    if fmt not in ordres:
        raise ValueError(f"Format inconnu : {fmt}")
    out = tenseurs[..., ordres[fmt]]
    if fmt == "nifti":
        out = out[:, :, :, np.newaxis, :]
    return out


# On décompose les tenseurs et on ramène les valeurs propres négatives à zéro pour les cartes
# On garde aussi leur position pour montrer les limites de l'ajustement non contraint
def calculer_parametres_dti(tenseurs, mask, retour_diagnostic=False):
    t_mask = tenseurs[mask]
    D = np.zeros((len(t_mask), 3, 3), dtype=np.float64)
    D[:, 0, 0] = t_mask[:, 0]
    D[:, 1, 1] = t_mask[:, 1]
    D[:, 2, 2] = t_mask[:, 2]
    D[:, 0, 1] = D[:, 1, 0] = t_mask[:, 3]
    D[:, 0, 2] = D[:, 2, 0] = t_mask[:, 4]
    D[:, 1, 2] = D[:, 2, 1] = t_mask[:, 5]

    eigvals, eigvecs = np.linalg.eigh(D)
    valeurs_negatives = np.zeros(mask.shape, dtype=np.uint8)
    valeurs_negatives[mask] = np.any(eigvals < 0, axis=1)
    eigvals = np.maximum(eigvals, 0.0)

    adc_mask = np.mean(eigvals, axis=1)
    diff_sq = np.sum((eigvals - adc_mask[:, None]) ** 2, axis=1)
    norm_sq = np.sum(eigvals ** 2, axis=1)

    fa_mask = np.zeros(len(t_mask), dtype=np.float64)
    valide = norm_sq > 0
    fa_mask[valide] = np.sqrt(1.5 * diff_sq[valide] / norm_sq[valide])
    fa_mask = np.clip(fa_mask, 0.0, 1.0)

    peaks_mask = eigvecs[:, :, 2]
    rgb_mask = np.clip(np.abs(peaks_mask) * fa_mask[:, None], 0.0, 1.0)

    shape = tenseurs.shape[:3]
    peaks = np.zeros((*shape, 3), dtype=np.float32)
    fa = np.zeros(shape, dtype=np.float32)
    adc = np.zeros(shape, dtype=np.float32)
    rgb = np.zeros((*shape, 3), dtype=np.float32)

    peaks[mask] = peaks_mask.astype(np.float32)
    fa[mask] = fa_mask.astype(np.float32)
    adc[mask] = adc_mask.astype(np.float32)
    rgb[mask] = rgb_mask.astype(np.float32)
    if retour_diagnostic:
        return peaks, fa, adc, rgb, valeurs_negatives
    return peaks, fa, adc, rgb


# fonction utilitaire pour sauvegarder un volume en nifti avec la bonne affine
def sauvegarder_nifti(donnees, affine, chemin_sortie, tenseur_nifti=False):
    dossier = os.path.dirname(chemin_sortie)
    if dossier:
        os.makedirs(dossier, exist_ok=True)
    img = nib.Nifti1Image(np.asarray(donnees, dtype=np.float32), affine)
    img.header.set_xyzt_units("mm")
    if tenseur_nifti:
        img.header.set_intent("symmetric matrix", (3,))
    nib.save(img, chemin_sortie)


# interpolation trilineaire vectorisee avec alignement de signe pour les vecteurs
def interpoler_trilineaire(volume, points, ref_dirs=None):
    shape = np.array(volume.shape[:3], dtype=np.int32)
    x0 = np.clip(np.floor(points).astype(np.int32), 0, shape - 2)
    f = points - x0

    est_vecteur = volume.ndim == 4
    if est_vecteur:
        res = np.zeros((len(points), volume.shape[3]), dtype=np.float64)
        align = volume[x0[:, 0], x0[:, 1], x0[:, 2]] if ref_dirs is None else ref_dirs
    else:
        res = np.zeros(len(points), dtype=np.float64)
        align = None

    offsets = (
        (0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
        (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1),
    )
    for ox, oy, oz in offsets:
        wx = (1.0 - f[:, 0]) if ox == 0 else f[:, 0]
        wy = (1.0 - f[:, 1]) if oy == 0 else f[:, 1]
        wz = (1.0 - f[:, 2]) if oz == 0 else f[:, 2]
        w = wx * wy * wz
        val = volume[x0[:, 0] + ox, x0[:, 1] + oy, x0[:, 2] + oz]
        if est_vecteur:
            dots = np.sum(val * align, axis=1, keepdims=True)
            val = np.where(dots < 0.0, -val, val)
            res += w[:, None] * val
        else:
            res += w * val

    if est_vecteur:
        normes = np.linalg.norm(res, axis=1, keepdims=True)
        res = np.divide(res, normes, out=np.zeros_like(res), where=normes > 1e-8)
    return res


# on tire des seeds aleatoires dans les voxels de matiere blanche
def generer_seeds(fa, n_seeds=100000, seuil_fa=0.2, seed_rng=42):
    indices_mb = np.argwhere(fa >= seuil_fa)
    if len(indices_mb) == 0:
        raise ValueError("Aucun voxel au dessus du seuil de FA")
    rng = np.random.default_rng(seed_rng)
    choix = rng.integers(0, len(indices_mb), size=n_seeds)
    jitter = rng.uniform(-0.5, 0.5, size=(n_seeds, 3))
    limites = np.array(fa.shape, dtype=np.float64) - 1.0001
    seeds = np.clip(indices_mb[choix].astype(np.float64) + jitter, 0.0, limites)
    return seeds


# on fait avancer toutes les fibres actives en parallele avec RK2 dans un sens
def propager_direction(seeds, dir_init, peaks, fa, zooms, seuil_fa, cos_angle_max, pas_mm, max_etapes):
    limites = np.array(fa.shape, dtype=np.float64) - 1.0
    pas_vox = pas_mm / np.asarray(zooms, dtype=np.float64)

    traj = np.empty((len(seeds), max_etapes + 1, 3), dtype=np.float32)
    traj[:, 0, :] = seeds
    longueurs = np.ones(len(seeds), dtype=np.int32)

    pos = seeds.copy()
    prev_dir = dir_init.copy()
    actifs = np.arange(len(seeds))

    for etape in range(1, max_etapes + 1):
        if len(actifs) == 0:
            break

        d1 = interpoler_trilineaire(peaks, pos, prev_dir)
        fa1 = interpoler_trilineaire(fa, pos)
        ok1 = (
            (fa1 >= seuil_fa)
            & (np.linalg.norm(d1, axis=1) > 0.5)
            & (np.sum(d1 * prev_dir, axis=1) >= cos_angle_max)
        )
        if not np.any(ok1):
            break
        actifs = actifs[ok1]
        pos = pos[ok1]
        d1 = d1[ok1]
        prev_dir = prev_dir[ok1]

        pos_mid = pos + 0.5 * pas_vox * d1
        ok_mid = np.all((pos_mid >= 0.0) & (pos_mid < limites), axis=1)
        if not np.any(ok_mid):
            break
        actifs = actifs[ok_mid]
        pos = pos[ok_mid]
        pos_mid = pos_mid[ok_mid]
        d1 = d1[ok_mid]
        prev_dir = prev_dir[ok_mid]

        d2 = interpoler_trilineaire(peaks, pos_mid, d1)
        fa_mid = interpoler_trilineaire(fa, pos_mid)
        ok2 = (
            (fa_mid >= seuil_fa)
            & (np.linalg.norm(d2, axis=1) > 0.5)
            & (np.sum(d2 * prev_dir, axis=1) >= cos_angle_max)
        )
        if not np.any(ok2):
            break
        actifs = actifs[ok2]
        pos = pos[ok2]
        d2 = d2[ok2]

        pos_next = pos + pas_vox * d2
        ok_next = np.all((pos_next >= 0.0) & (pos_next < limites), axis=1)
        if not np.any(ok_next):
            break

        candidats = np.flatnonzero(ok_next)
        ok_next[candidats] &= interpoler_trilineaire(fa, pos_next[candidats]) >= seuil_fa
        if not np.any(ok_next):
            break

        actifs = actifs[ok_next]
        pos = pos_next[ok_next]
        prev_dir = d2[ok_next]

        traj[actifs, etape, :] = pos
        longueurs[actifs] = etape + 1

    return traj, longueurs


# tractographie deterministe bidirectionnelle codee a la main sur les peaks DTI
def tractographie_deterministe(
    peaks,
    fa,
    zooms,
    n_seeds=100000,
    seuil_fa=0.2,
    angle_max=45.0,
    pas_mm=0.5,
    max_etapes=300,
    longueur_min_mm=20.0,
    seed_rng=42,
):
    seeds = generer_seeds(fa, n_seeds=n_seeds, seuil_fa=seuil_fa, seed_rng=seed_rng)
    d0 = interpoler_trilineaire(peaks, seeds)
    fa0 = interpoler_trilineaire(fa, seeds)

    valides = (fa0 >= seuil_fa) & (np.linalg.norm(d0, axis=1) > 0.5)
    seeds = seeds[valides]
    d0 = d0[valides]

    cos_angle_max = np.cos(np.deg2rad(angle_max))
    traj_fwd, len_fwd = propager_direction(
        seeds, d0, peaks, fa, zooms, seuil_fa, cos_angle_max, pas_mm, max_etapes
    )
    traj_bwd, len_bwd = propager_direction(
        seeds, -d0, peaks, fa, zooms, seuil_fa, cos_angle_max, pas_mm, max_etapes
    )

    pts_min = max(2, int(np.ceil(longueur_min_mm / pas_mm)) + 1)
    streamlines = []
    for i in range(len(seeds)):
        nb_b = len_bwd[i]
        nb_f = len_fwd[i]
        if (nb_b + nb_f - 1) >= pts_min:
            fibre = np.vstack([traj_bwd[i, 1:nb_b][::-1], traj_fwd[i, :nb_f]])
            streamlines.append(fibre)

    return streamlines


# on range les streamlines dans un StatefulTractogram et on sauvegarde pour MI-Brain
def sauvegarder_tractogramme(streamlines, ref_img, chemin_sortie):
    dossier = os.path.dirname(chemin_sortie)
    if dossier:
        os.makedirs(dossier, exist_ok=True)
    sft = StatefulTractogram(streamlines, ref_img, space=Space.VOX)
    save_tractogram(sft, chemin_sortie, bbox_valid_check=True)


# On regroupe les étapes de diffusion pour garder un main court
# Les gradients sont supposés exprimés dans les axes de l'image, à vérifier avec les glyphes
def analyser_irmd(dmri, grad, out_dir="resultats", format_tenseur="mrtrix",
                  n_seeds=100000, seuil_fa=0.2, angle_max=45.0, pas_mm=0.5,
                  max_etapes=300, longueur_min=20.0, masque=None):
    if n_seeds < 1 or max_etapes < 1:
        raise ValueError("Le nombre de seeds et le nombre d'étapes doivent être positifs")
    if not 0 < seuil_fa < 1 or not 0 < angle_max <= 90:
        raise ValueError("Le seuil de FA doit être dans ]0, 1[ et l'angle dans ]0, 90]")
    if not np.isfinite([pas_mm, longueur_min]).all() or pas_mm <= 0 or longueur_min < 0:
        raise ValueError("Le pas doit être positif et la longueur minimale positive ou nulle")
    sortie = Path(out_dir)
    data, affine, zooms, reference, bvecs, bvals = charger_dmri(dmri, grad)
    if masque is None:
        mask = creer_masque_cerveau(data, bvals)
    else:
        image_masque = nib.load(masque)
        if image_masque.shape != data.shape[:3] or not np.allclose(image_masque.affine, affine):
            raise ValueError("Le masque doit avoir la même grille et la même affine que l'IRMd")
        valeurs = image_masque.get_fdata()
        if not np.isfinite(valeurs).all():
            raise ValueError("Le masque contient des valeurs non finies")
        mask = valeurs > 0
        if not mask.any():
            raise ValueError("Le masque fourni est vide")
    tenseurs = estimer_tenseurs_ols(data, bvecs, bvals, mask)
    peaks, fa, adc, rgb, negatifs = calculer_parametres_dti(tenseurs, mask, retour_diagnostic=True)
    sortie.mkdir(parents=True, exist_ok=True)
    sauvegarder_nifti(
        formater_tenseurs(tenseurs, format_tenseur), affine, sortie / "tenseurs.nii.gz",
        tenseur_nifti=format_tenseur == "nifti",
    )
    volumes = {
        "b0": data[..., bvals <= 10].mean(axis=-1), "masque": mask,
        "masque_seeding": mask & (fa >= seuil_fa), "peaks": peaks,
        "fa": fa, "adc": adc, "rgb": rgb, "valeurs_propres_negatives": negatifs,
    }
    for nom, volume in volumes.items():
        sauvegarder_nifti(volume, affine, sortie / f"{nom}.nii.gz")
    streamlines = tractographie_deterministe(
        peaks, fa, zooms, n_seeds=n_seeds, seuil_fa=seuil_fa, angle_max=angle_max,
        pas_mm=pas_mm, max_etapes=max_etapes, longueur_min_mm=longueur_min,
    )
    sauvegarder_tractogramme(streamlines, reference, sortie / "tractogramme.trk")
    longueurs = np.array([
        np.linalg.norm(np.diff(fibre, axis=0) * zooms, axis=1).sum()
        for fibre in streamlines
    ])
    np.save(sortie / "longueurs.npy", longueurs)
    bilan = {
        "dmri": str(dmri), "gradients": str(grad), "format_tenseur": format_tenseur,
        "dimensions": list(data.shape), "taille_voxels_mm": [float(z) for z in zooms],
        "nombre_b0": int((bvals <= 10).sum()), "nombre_directions": int((bvals > 10).sum()),
        "masque_fourni": str(masque) if masque is not None else None,
        "voxels_masque": int(mask.sum()), "voxels_seeding": int((fa >= seuil_fa).sum()),
        "fraction_tenseurs_avec_valeur_negative": float(negatifs[mask].mean()),
        "fa_moyenne_masque": float(fa[mask].mean()),
        "adc_moyen_masque_mm2_s": float(adc[mask].mean()),
        "n_seeds_demandes": n_seeds, "graine_aleatoire": 42, "seuil_fa": seuil_fa,
        "angle_max_deg": angle_max, "pas_mm": pas_mm, "max_etapes_par_sens": max_etapes,
        "longueur_min_mm": longueur_min, "nombre_fibres": len(streamlines),
        "longueur_moyenne_mm": float(longueurs.mean()) if longueurs.size else None,
        "longueur_mediane_mm": float(np.median(longueurs)) if longueurs.size else None,
        "longueur_max_mm": float(longueurs.max()) if longueurs.size else None,
        "convention": "Gradients et peaks dans les axes image, trajectoires en voxels puis export TRK avec l'affine",
    }
    (sortie / "bilan_irmd.json").write_text(json.dumps(bilan, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(streamlines)} fibres conservées dans {sortie}")
    print(f"FA moyenne : {fa[mask].mean():.4f}, ADC moyen : {adc[mask].mean():.6f} mm²/s")
