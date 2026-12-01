# EEG et état des yeux — prédiction et inférence causale

Analyse d'un enregistrement EEG continu pour (1) prédire si les yeux sont ouverts ou fermés et (2) étudier, avec des méthodes d'inférence causale, l'effet de l'état des yeux sur l'activité des canaux postérieurs.

Projet du cours INF1036 — Sujets spéciaux en TI, Université du Québec à Trois-Rivières (UQTR), été 2026. Projet individuel.

*English: EEG Eye State time series — chronological windowing, Logistic Regression / Random Forest / Transformer encoder (best ROC-AUC 0.85), DAG and CausalForestDML causal analysis.*

## Démarche

1. **Données** : 14 980 observations sur 14 canaux EEG, analyse descriptive et structure temporelle.
2. **Prétraitement temporel** : segmentation en 117 fenêtres de 128 observations, cible par fenêtre, séparation chronologique (pas de fuite d'information), standardisation ajustée sur l'entraînement seulement.
3. **Modèles prédictifs** : régression logistique, Random Forest (sélection sur validation) et encodeur Transformer (PyTorch). Meilleur résultat avec le Transformer : ROC-AUC de 0,85 et exactitude équilibrée de 0,73.
4. **Question causale** : traitement, résultat et covariables ; DAG et hypothèses d'identification.
5. **Estimation causale** : diagnostic de positivité, régression ajustée, CausalForestDML (EconML) et hétérogénéité des effets, analyse de sensibilité sur le support commun.
6. **Conclusion** : interprétation conjointe des résultats prédictifs et causaux, dont l'absence d'effet statistiquement significatif, et limites méthodologiques.

## Contenu

- `eeg_eye_state.ipynb` : le code complet, avec ses sorties et ses figures.
- `rapport/rapport_eeg_eye_state.pdf` : le rapport (29 pages).

## Données

*EEG Eye State*, UCI Machine Learning Repository : https://archive.ics.uci.edu/dataset/264/eeg+eye+state (aussi sur OpenML : https://www.openml.org/d/1471).

Les données ne sont pas incluses. Téléchargez https://archive.ics.uci.edu/static/public/264/eeg+eye+state.zip, renommez-le `eeg_eye_state.zip` et placez-le dans un dossier `data/` à côté du notebook : il est extrait automatiquement.

## Lancer le notebook

```bash
pip install -r requirements.txt
jupyter notebook eeg_eye_state.ipynb
```

## Technologies

Python · Pandas · NumPy · SciPy · Scikit-learn · PyTorch (Transformer) · EconML (CausalForestDML) · Statsmodels · NetworkX · Matplotlib
