# Reconnaissance d'émotions en conversation sur MELD — Reproduction et adaptation d'UniMER

Projet réalisé par **Yasmina BOUHRIZ EL BOUHLALI**, **Karim SOLIMAN** et **Rayan GUETTAB** dans le cadre de notre cursus Data & IA à l'ECE Paris.

Ce dépôt présente notre adaptation sur l'intégralité du jeu de données **MELD** de l'article *UniMER: Multilingual Multimodal Emotion Recognition with Prototype-Guided Attention Pooling* (EMNLP 2026), en conservant dans ce dépôt le notebook correspondant à notre meilleur modèle : **Gemma-4-E4B-it + LoRA**.

---

## Contexte et problématique

La tâche **ERC (*Emotion Recognition in Conversation*)** consiste à prédire l'émotion d'un énoncé au sein d'un dialogue multi-locuteurs (7 émotions sur MELD, issu de la série *Friends* : 9 989 exemples d'entraînement, 1 109 de validation et 2 610 de test).

L'article **UniMER** (EMNLP 2026) traite cette tâche de façon multimodale (texte, audio, vidéo, expressions faciales) et multilingue en s'appuyant sur le langage naturel :
1. **Prétraitement hors ligne** : génération de descriptions factuelles à partir des signaux audio, vidéo et faciaux (sans nommer l'émotion) et structuration d'une séquence unifiée (historique `[CTX]`, énoncé cible `[UTT]`, résumé multimodal `[MMS]`, jusqu'à 1 024 tokens).
2. **Classification** : adaptation d'un LLM via **LoRA** couplée à un *Class-Prototype Attention Pooling* et une perte équilibrée pour éviter l'effondrement sur les classes majoritaires ou minoritaires.

Notre problématique consiste à évaluer dans quelle mesure un classifieur basé sur un LLM adapté par **LoRA** sur l'intégralité de MELD permet d'obtenir des performances solides et équilibrées malgré le fort déséquilibre des classes (*neutral* étant majoritaire, *fear* et *disgust* très rares) et sans les résumés multimodaux complets de l'article.

---

## Résultats & Comparaison des modèles

| Modèle / Configuration | Périmètre & Données | Accuracy | Macro F1 |
| :--- | :--- | :---: | :---: |
| **Article UniMER (Référence)** | Multimodal, MELD test (k = 40) | **71,1 %** | **58,7 %** |
| **Gemma-4-E4B-it + LoRA (Notre meilleur modèle)** | Classifieur FULL, MELD (9 989 ex., 3 époques) | **67,2 %** | **52,7 %** |

- **Article UniMER (Référence)** : sert de borne supérieure multimodale sur MELD test (71,1 % d'accuracy et 58,7 % de Macro F1), tirant parti des indices visuels et acoustiques en plus du texte.
- **Gemma-4-E4B-it + LoRA (Notre meilleur modèle)** : entraîner le classifieur sur l'intégralité des données (`FULL`) surpasse nettement l'approche sur 500 échantillons et se rapproche fortement de la référence multimodale (67,2 % d'accuracy et 52,7 % de Macro F1 sur MELD test).

D'autres essais ont également été menés en cours de projet (notamment `Gemma-4-E2B` et `Qwen 2.5`), mais seul le notebook de notre meilleure configuration (**Gemma-4-E4B-it + LoRA**) est retenu ici.

---

## Contenu du dépôt

- `README.md` : présentation du projet, de la démarche et des résultats.
- Notebook **Gemma-4-E4B-it + LoRA** (`.ipynb`) : pipeline complet de préparation des données MELD, fine-tuning LoRA, évaluation sur le jeu de test (métriques globales, scores par émotion et matrice de confusion) et sauvegarde des artefacts.

---

## Utilisation

1. Ouvrir le notebook **Gemma-4-E4B-it + LoRA** dans **Google Colab** (GPU NVIDIA L4 recommandé).
2. Installer les dépendances requises (`transformers`, `peft`, `accelerate`, `scikit-learn`, `pandas`, `matplotlib`).
3. S'authentifier sur Hugging Face si nécessaire pour accéder au modèle `Gemma-4-E4B-it`, puis exécuter les cellules dans l'ordre.

---

## Référence

- *UniMER: Multilingual Multimodal Emotion Recognition with Prototype-Guided Attention Pooling* (EMNLP 2026).