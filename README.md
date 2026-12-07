# Reconnaissance d'émotions en conversation sur MELD — Reproduction et adaptation d'UniMER

Projet réalisé par **Yasmina BOUHRIZ EL BOUHLALI**, **Karim SOLIMAN** et **Rayan GUETTAB** dans le cadre de notre cursus Data & IA à l'ECE Paris.

Ce dépôt présente notre adaptation sur l'intégralité du jeu de données **MELD** de l'article *UniMER: Multilingual Multimodal Emotion Recognition with Prototype-Guided Attention Pooling* (EMNLP 2026), en conservant le notebook de notre meilleur modèle : **Gemma-4-E4B-it + LoRA**.

---

## Contexte et problématique

La tâche **ERC (*Emotion Recognition in Conversation*)** consiste à prédire l'émotion d'un énoncé au sein d'un dialogue multi-locuteurs (7 émotions sur MELD, issu de la série *Friends* : 9 989 exemples d'entraînement, 1 109 de validation et 2 610 de test).

L'article **UniMER** (EMNLP 2026) traite cette tâche de façon multimodale (texte, audio, vidéo, expressions faciales) et multilingue en s'appuyant sur le langage naturel :
1. **Prétraitement hors ligne** : génération de descriptions factuelles à partir des signaux audio, vidéo et faciaux (sans nommer l'émotion) et structuration d'une séquence unifiée (historique `[CTX]`, énoncé cible `[UTT]`, résumé multimodal `[MMS]`, jusqu'à 1 024 tokens).
2. **Classification** : adaptation d'un LLM via **LoRA** couplée à un *Class-Prototype Attention Pooling* et une perte équilibrée pour éviter l'effondrement sur les classes majoritaires ou minoritaires.

Notre problématique consiste à évaluer dans quelle mesure l'adaptation par **LoRA** de `google/gemma-4-E4B-it` sur l'intégralité de MELD (en mode texte seul avec contexte conversationnel) permet d'obtenir des performances solides et équilibrées malgré le fort déséquilibre des classes (*neutral* étant majoritaire, *fear* et *disgust* très rares).

---

## Résultats & Comparaison des modèles

| Modèle / Configuration | Périmètre & Données | Accuracy | Macro F1 |
| :--- | :--- | :---: | :---: |
| **Article UniMER (Référence)** | Multimodal, MELD test (k = 40) | **71,1 %** | **58,7 %** |
| **Gemma-4-E4B-it + LoRA (Notre meilleur modèle)** | MELD complet (9 989 ex., 3 époques) | **67,2 %** | **52,7 %** |
| **Sous-échantillon (smoke test)** | Entraînement réduit (500 échantillons) | 33,4 % | 18,5 % |

- **Article UniMER (Référence)** : sert de borne supérieure multimodale sur MELD test (71,1 % d'accuracy et 58,7 % de Macro F1), tirant parti des indices visuels et acoustiques en plus du texte.
- **Gemma-4-E4B-it + LoRA (Notre meilleur modèle)** : entraîner sur l'intégralité des données (`FULL`) surpasse nettement le sous-échantillon de 500 exemples et se rapproche fortement de la référence multimodale (67,2 % d'accuracy et 52,7 % de Macro F1 sur MELD test).

D'autres essais ont également été menés en cours de projet (notamment `Gemma-4-E2B` et `Qwen 2.5`), mais seul le notebook de notre meilleure configuration (**Gemma-4-E4B-it + LoRA**) est retenu ici.

---

## Contenu du dépôt

- `README.md` : présentation du projet, de la démarche et des résultats.
- Notebook **Gemma-4-E4B-it + LoRA** (`.ipynb`) : génération des scripts Python (`metrics_utils.py`, `prepare_data.py`, `train_lora.py`, `evaluate.py`), préparation des données MELD au format JSONL, fine-tuning LoRA en `bfloat16` (perte pondérée $\beta = 0{,}9999$, *label smoothing* $\varepsilon = 0{,}15$, régularisation KL $\lambda = 0{,}02$) et évaluation sur le jeu de test avec matrice de confusion.

---

## Utilisation

1. Cloner le dépôt et installer les dépendances Python (`torch`, `transformers`, `peft`, `accelerate`, `datasets`, `huggingface_hub`, `matplotlib`, `pandas`, `tqdm`).
2. Renseigner un token Hugging Face (`HF_TOKEN`) ayant accès au modèle `google/gemma-4-E4B-it`.
3. Exécuter les cellules du notebook dans l'ordre (compatible macOS Apple Silicon MPS ou GPU CUDA en `bfloat16`).

---

## Référence

- *UniMER: Multilingual Multimodal Emotion Recognition with Prototype-Guided Attention Pooling* (EMNLP 2026).