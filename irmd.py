import os
import nibabel as nib
import numpy as np
from dipy.io.stateful_tractogram import Space, StatefulTractogram
from dipy.io.streamline import save_tractogram


# on charge le volume dmri et le fichier texte des gradients et b-values
def charger_dmri(chemin_dmri, chemin_grad):
    img = nib.load(chemin_dmri)
    data = img.get_fdata(dtype=np.float64)
    affine = img.affine
    zooms = img.header.get_zooms()[:3]
    ref_3d = nib.Nifti1Image(data[..., 0].astype(np.float32), affine)

    grads = np.loadtxt(chemin_grad, dtype=np.float64)
    bvecs = grads[:, :3]
    bvals = grads[:, 3]
    normes = np.linalg.norm(bvecs, axis=1, keepdims=True)
    bvecs = np.divide(bvecs, normes, out=np.zeros_like(bvecs), where=normes > 0)
    return data, affine, zooms, ref_3d, bvecs, bvals


# on fabrique un masque du cerveau avec les volumes b0 pour pas fitter du vide
def creer_masque_cerveau(data, bvals, ratio_seuil=0.1):
    indices_b0 = bvals <= 10.0
    if np.any(indices_b0):
        b0 = np.mean(data[..., indices_b0], axis=-1)
    else:
        b0 = data[..., 0]
    positifs = b0[b0 > 0]
    if positifs.size == 0:
        return np.zeros(data.shape[:3], dtype=bool)
    seuil = ratio_seuil * np.percentile(positifs, 95)
    return b0 > seuil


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
    B_pinv = np.linalg.inv(B.T @ B) @ B.T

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


# on decompose les tenseurs pour sortir les peaks, la FA, l'ADC et la carte RGB
def calculer_parametres_dti(tenseurs, mask):
    t_mask = tenseurs[mask]
    D = np.zeros((len(t_mask), 3, 3), dtype=np.float64)
    D[:, 0, 0] = t_mask[:, 0]
    D[:, 1, 1] = t_mask[:, 1]
    D[:, 2, 2] = t_mask[:, 2]
    D[:, 0, 1] = D[:, 1, 0] = t_mask[:, 3]
    D[:, 0, 2] = D[:, 2, 0] = t_mask[:, 4]
    D[:, 1, 2] = D[:, 2, 1] = t_mask[:, 5]

    eigvals, eigvecs = np.linalg.eigh(D)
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
    return peaks, fa, adc, rgb


# fonction utilitaire pour sauvegarder un volume en nifti avec la bonne affine
def sauvegarder_nifti(donnees, affine, chemin_sortie):
    dossier = os.path.dirname(chemin_sortie)
    if dossier:
        os.makedirs(dossier, exist_ok=True)
    img = nib.Nifti1Image(np.asarray(donnees, dtype=np.float32), affine)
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
