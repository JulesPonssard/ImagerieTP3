# Questions 1 et 2 : vérification et commandes

Sujet vérifié : `TP3_Emmanuelle (1).pdf`, version présente dans le dossier au moment de la relecture

Les traitements Python modifiés et le rapport LaTeX n'ont pas été exécutés
Les mesures du rapport proviennent uniquement des résultats déjà présents avant les corrections

## État par rapport au sujet

| Attente | Prise en charge | À terminer après exécution |
|---|---|---|
| Q1a : prétraitement expliqué et illustré | Masque, lissage spatial en mm, retrait de la constante et de la dérive sur les données et le modèle | Contrôler le masque dans les trois plans, produire la nouvelle figure temporelle |
| Q1b : régions corrélées et étiquettes | Pearson par produit matriciel, seuil, composantes connexes, taille minimale, classement, TSV | Corriger le foyer antérieur inférieur suspect hors cerveau puis attribuer des noms anatomiques vérifiés |
| Q1c : figure 2D | Vue de synthèse et nouvelle planche montrant chaque région | Exécuter `imrf_graphique.py` |
| Q1c : figure 3D dans MI-Brain | NIfTI des régions et image moyenne disponibles | Faire la capture dans MI-Brain |
| Q2a : moindres carrés et NIfTI | Ajustement matriciel sans modèle DIPY, pseudo-inverse, quatre ordres de coefficients | Contrôler les glyphes des tenseurs dans mrview et enregistrer une capture |
| Q2b : peaks dans MI-Brain | Image 4D à trois composantes | Faire la capture des directions dans MI-Brain |
| Q2b : FA, ADC, unités | Cartes et figure, FA sans unité et ADC en mm²/s | Régénérer les figures avec les proportions physiques corrigées |
| Q2b : bonus RGB | Carte et figure | Vérifier les directions anatomiques et la convention des gradients |
| Q2c : suivi déterministe maison | Interpolation trilineaire, alignement des signes, RK2, environ 100 000 seeds, export TRK | Contrôler le masque de seeding et faire la capture du réseau dans MI-Brain |

Les questions ne sont donc pas encore entièrement prêtes à rendre : les captures imposées et les noms anatomiques restent à compléter
Les figures de coefficients du tenseur et la carte RGB ne remplacent pas la visualisation des glyphes et des peaks

## Corrections apportées

- `main.py` appelle maintenant une fonction principale par modalité
- L'IRMf accepte `--masque`, un masque externe de même taille et de même affine
- Les contrôles IRMf ajoutent la correction temporelle, les corrélations et une ligne de trois coupes pour chaque région
- Les coupes des deux modalités respectent les dimensions physiques des voxels
- L'IRMd utilise `pinv(B)` plutôt que l'inverse explicite de `B.T @ B`
- Le masque IRMd automatique est nettoyé par ouverture, plus grande composante, fermeture et remplissage des trous ; il reste approximatif
- L'IRMd accepte aussi un masque externe et exporte le b0, le masque, le masque de seeding et les valeurs propres négatives
- Le point final de chaque pas est contrôlé par le seuil de FA avant d'être ajouté à une fibre
- Le format tensoriel NIfTI 5D reçoit l'intention `symmetric matrix`
- Les paramètres, statistiques et longueurs des fibres sont enregistrés pour documenter une nouvelle exécution

## Commandes depuis le dossier tp3

Activer l'environnement utilisé pour le TP :

```powershell
conda activate IA
```

Si les dépendances manquent :

```powershell
conda install -n IA -c conda-forge numpy scipy nibabel matplotlib dipy
```

### Question 1

```powershell
python main.py irmf Data/fmri.nii.gz Data/ideal.txt resultats_irmf_verifies --fwhm 5 --seuil 0.5 --taille-min 20 --nb-regions 5
python imrf_graphique.py resultats_irmf_verifies
```

Images obtenues :

- `pretraitement.png` : moyenne brute, masque, moyenne lissée
- `pretraitement_temporel.png` : signal moyen, tendance retirée, modèle avant et après correction
- `correlations.png` : carte et histogramme des corrélations
- `regions_2d.png` : trois coupes de synthèse
- `regions_detail.png` : chaque région montrée dans les trois plans, s'il existe au moins une région
- `courbes_regions.png` : signaux régionaux comparés au modèle

Pour MI-Brain, le script exporte aussi chaque région en masque binaire dans `rois_mibrain/`
Si `regions.nii.gz` apparaît dans « Anatomies », utiliser ces masques individuels pour les ROIs
Pour produire uniquement ces fichiers, sans refaire les calculs ni les figures :

```powershell
python imrf_graphique.py resultats_irmf_verifies --rois-seulement
```

Garder `moyenne_brute.nii.gz` comme fond anatomique, masquer le grand masque cérébral rouge et ouvrir les fichiers `region_01.nii.gz`, etc., indiqués dans le terminal
`rois_mibrain/liste_rois.txt` donne la liste de l'export actuel : si le nombre de régions a changé, ne pas charger d'anciens fichiers absents de cette liste
Ces fichiers contiennent la même segmentation, avec une région par fichier ; ils ne corrigent pas le foyer extracérébral suspect

**Contrôle nécessaire du masque** : sur les sorties initiales, la région 1 paraît extracérébrale, à l'avant et en bas de la tête
Elle ne doit pas recevoir un nom de région cérébrale sans vérification
Ouvrir `moyenne_brute.nii.gz`, `masque.nii.gz` et `regions.nii.gz` dans un éditeur de segmentation, corriger le masque en retirant les tissus hors cerveau et enregistrer un masque binaire, par exemple `masques/masque_irmf.nii.gz`
Conserver la grille et l'affine IRMf ; un masque T1 non recalé n'est pas utilisable directement

Après avoir créé ce fichier, relancer :

```powershell
python main.py irmf Data/fmri.nii.gz Data/ideal.txt resultats_irmf_verifies --masque masques/masque_irmf.nii.gz --fwhm 5 --seuil 0.5 --taille-min 20 --nb-regions 5
python imrf_graphique.py resultats_irmf_verifies
```

Lire ensuite `regions.tsv` et vérifier chaque localisation
L'option `--noms` accepte un nom entre guillemets par région, dans l'ordre du TSV
Le nombre et l'ordre des régions peuvent changer après correction du masque : ne pas réutiliser automatiquement les anciens noms

### Question 2

```powershell
python main.py Data/dmri.nii.gz Data/gradient_directions_b-values.txt --out_dir resultats_irmd_verifies --format_tenseur mrtrix --n_seeds 100000 --seuil_fa 0.2 --angle_max 45 --pas_mm 0.5 --max_etapes 300 --longueur_min 20
python imrd_graphique.py resultats_irmd_verifies/fa.nii.gz resultats_irmd_verifies/adc.nii.gz resultats_irmd_verifies/rgb.nii.gz --out_dir resultats_irmd_verifies --tenseurs resultats_irmd_verifies/tenseurs.nii.gz --format_tenseur mrtrix --longueurs resultats_irmd_verifies/longueurs.npy
```

Images obtenues :

- `carte_fa_adc.png` : FA et ADC dans les trois plans
- `carte_rgb.png` : carte directionnelle RGB
- `controle_irmd.png` : b0, masque approché, voxels candidats au seeding, tenseurs avec valeur propre négative
- `coefficients_tenseurs.png` : six coefficients, contrôle complémentaire des glyphes
- `longueurs_fibres.png` : histogramme des longueurs

`bilan_irmd.json` contient les paramètres et les statistiques de cette nouvelle exécution
Si le masque conserve de la peau, des yeux ou du bruit périphérique, le corriger sur la grille du b0 puis ajouter `--masque masques/masque_irmd.nii.gz` à la commande d'analyse
Un seuil de FA à lui seul n'est pas une segmentation anatomique de la matière blanche

## Quatre captures à enregistrer pour le rapport

Les fichiers suivants doivent être créés par de vraies captures des logiciels, dans `rapport/captures/`
Le rapport affiche un emplacement explicite tant qu'une capture manque

| Fichier attendu | Logiciel et contenu |
|---|---|
| `irmf_3d.png` | MI-Brain : régions finales colorées dans une vue 3D avec repère anatomique IRMf |
| `tenseurs_mrview.png` | mrview : glyphes des tenseurs sur le b0, dans une zone de matière blanche |
| `peaks_mibrain.png` | MI-Brain : directions principales sur le b0 ou la FA, zoom permettant de lire les orientations |
| `tractographie_mibrain.png` | MI-Brain : réseau 3D du TRK avec coupe de référence b0 ou FA |

Pour ouvrir les tenseurs dans mrview, si MRtrix est installé et accessible depuis le terminal :

```powershell
mrview resultats_irmd_verifies/b0.nii.gz -odf.load_tensor resultats_irmd_verifies/tenseurs.nii.gz
```

Cette commande correspond au format `mrtrix` choisi plus haut
Afficher les glyphes et régler leur taille avant de faire la capture
Dans MI-Brain, utiliser l'ouverture de fichiers pour charger les volumes et le TRK ; garder un repère anatomique visible et une légende des couleurs pour les régions
Le fichier `peaks.nii.gz` a trois composantes par voxel, donc une direction locale
Il ne faut pas utiliser le tracking de MI-Brain pour remplacer les trajectoires calculées par le code du TP
Les données des deux modalités n'étant pas recalées ici, ne pas superposer directement l'IRMf et la T1 pour annoncer une localisation précise

## Rapport

Source principale : `rapport_questions_1_2.tex`

Le rapport contient les méthodes, les équations, les paramètres, les mesures existantes, les interprétations et les limites
Les anciennes images et mesures sont conservées dans `rapport/figures_initiales/`, `rapport/regions.tsv`, `rapport/parametres.json` et `rapport/mesures_initiales_irmd.json`
Les images de `resultats_irmf_verifies/` et `resultats_irmd_verifies/` sont réservées à la validation de la version corrigée
Les chiffres initiaux ne doivent pas être présentés comme des chiffres issus de la nouvelle version

Avant le rendu : compléter les auteurs, vérifier les noms anatomiques, ajouter les quatre captures et remplir le court bilan de validation finale avec les nouvelles mesures
La question 3 et les réponses individuelles ne sont pas traitées dans ce rapport

Compilation à faire toi-même depuis `tp3` :

```powershell
pdflatex -interaction=nonstopmode -halt-on-error rapport_questions_1_2.tex
pdflatex -interaction=nonstopmode -halt-on-error rapport_questions_1_2.tex
```

## Références techniques vérifiées

- [MRtrix : ouverture des tenseurs dans mrview](https://userdocs.mrtrix.org/en/latest/reference/commands/mrview.html)
- [MI-Brain : format des peaks et conventions spatiales](https://github.com/imeka/mi-brain/wiki/FAQ)
- [NIfTI : intention des matrices symétriques](https://nifti.nimh.nih.gov/nifti-1/documentation/nifti1fields/nifti1fields_pages/group__NIFTI1__INTENT__CODES.html/document_view.html)
