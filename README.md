# Récurrence logistique et chaos

Projet pluridisciplinaire MAIN 3 – Polytech Sorbonne (2026-2027), thème « Chaos et modélisation ».
Ce dépôt regroupe tout le code de la partie **récurrence logistique**.

## Le modèle

On étudie une population qui évolue d'une année sur l'autre :

```
x(n+1) = r × x(n) × (1 − x(n))
```

- `x(n)` est la population l'année n (une proportion entre 0 et 1) ;
- `r` est le taux de reproduction (entre 0 et 4).

Selon la valeur de `r`, la population se stabilise, se répète (période 2, 4, 8…) ou devient chaotique.

## Contenu

| Dossier | Contenu | Auteur |
|---|---|---|
| `01_simulation_de_base` | Première version : évolution de la population, effet papillon, diagramme de bifurcation | Taha EL AZRI |
| `02_regimes_et_bifurcation` | Détection automatique du régime (stable, périodique, chaos), seuils de doublement de période, bifurcation en couleur | Taha EL AZRI |
| `03_precision_numerique` | Comparaison des calculs en float32, float64 et longdouble | [à compléter] |
| `04_prediction_ia` | Un réseau de neurones peut-il prévoir la suite ? Comparaison avec l'exposant de Lyapunov | Rayan BOUTOUAR |
| `05_chiffrement_image` | Chiffrer une image avec la suite logistique (application de l'effet papillon) | Taha EL AZRI |

## Lancer le code

Installer les bibliothèques :

```
pip install -r requirements.txt
```

Puis ouvrir les notebooks (`.ipynb`) avec Jupyter ou VS Code, ou lancer les scripts :

```
python 03_precision_numerique/precision.py
python 04_prediction_ia/prediction_ia.py
```

Pour le chiffrement d'image, l'image `logo_polytech.png` doit rester dans le même dossier que le notebook.

## Remarque

Sur les Mac à puce Apple (M1, M2…), le type `longdouble` est identique à `float64` : les deux courbes du script de précision numérique sont alors confondues.
