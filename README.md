# Fine-tuning multimodal : extraction de données de factures

**Saad Diri – 5IADM G2 – EMSI**

## 1. Objectif
Transformer l'image d'une facture en JSON structuré, en spécialisant le modèle vision-langage `Qwen/Qwen2.5-VL-3B-Instruct` avec SFT et LoRA.

## 2. Contenu du dépôt
- `factures_fine_tuning.ipynb` : notebook exécuté de bout en bout
- `factures/` : dataset fictif (images et annotations)
- `nouvelles_factures/` : 3 factures fictives inédites, créées pour le test final
- `resultats/` : prédictions, scores et graphiques
- `resultats/adaptateur.zip` : adaptateur LoRA entraîné
- `demo_interface.ipynb` : interface web de démonstration

## 3. Données
- 240 factures d'entraînement, 30 de validation, 30 de test.
- `train.jsonl` contenait 242 lignes : la facture 00184 y était 3 fois. Les doublons ont été supprimés.
- Aucune facture commune entre l'entraînement et la validation ou le test. Aucun total incohérent.

## 4. Méthode
LoRA gèle le modèle et entraîne de petites matrices A et B : 1 843 200 paramètres sur 3,76 milliards, soit 0,049 %.

| Hyperparamètre | Valeur | Rôle |
|---|---|---|
| `r` | 8 | taille (rang) des matrices A et B |
| `lora_alpha` | 16 | force de la correction LoRA (16/8 = 2) |
| `lora_dropout` | 0,05 | limite le surapprentissage |
| `target_modules` | q_proj, v_proj | couches d'attention adaptées |
| `learning_rate` | 1e-4 | taille des corrections |
| époques | 2 | nombre de passages sur les données |
| `gradient_accumulation_steps` | 4 | mise à jour toutes les 4 factures, pour économiser la mémoire |

Entraînement sur un GPU T4 (Kaggle) : 120 étapes, environ 33 minutes, 10 Go de mémoire au maximum.

## 5. Courbes d'apprentissage
![Historique](resultats/historique.png)

| Époque | Training loss | Validation loss |
|---|---|---|
| 1 | 0,0034 | 0,0041 |
| 2 | 0,0016 | 0,0024 |

La validation loss baisse encore à l'époque 2 : aucun signe de surapprentissage. Le meilleur checkpoint est le dernier (étape 120). Avec seulement 2 points de validation, cette conclusion reste prudente.

## 6. Résultats sur les 30 factures de test
![Comparaison](resultats/comparaison.png)

| Critère | Avant | Après | Gain (points) |
|---|---|---|---|
| Champs exacts | 98,47 % | 99,75 % | +1,29 |
| Lignes exactes | 73,33 % | 93,33 % | +20 |
| Facture exacte (dates et nombres normalisés) | 63,33 % | 93,33 % | +30 |
| Facture exacte (réponse brute) | 3,33 % | 93,33 % | +90 |
| JSON pur, sans balises Markdown | 0 % | 100 % | +100 |

**Interprétation :** le modèle de base lisait déjà bien les factures, mais ne respectait pas le format demandé (dates en JJ/MM/AAAA, balises Markdown). Le fine-tuning lui a surtout appris ce format.

## 7. Nouvelles factures
| Facture | Difficulté | Champs faux avant | Après |
|---|---|---|---|
| 1 | sociétés et articles inconnus | 2 | 0 |
| 2 | autre mise en page, EUR, TVA 10 % | 2 | 0 |
| 3 | photo inclinée et légèrement floue | 2 | 0 |

## 8. Erreurs restantes
| Facture | Attendu | Obtenu | Cause probable |
|---|---|---|---|
| FAC-2025-00281 | 1138,5 | 138,5 | espace des milliers mal lu |
| FAC-2025-00142 | 469,8 | 489,8 | confusion entre 6 et 8 |
| FAC-2025-00142 | Cèdres | Cédres | accent peu visible |

L'erreur de la facture 00281 n'existait pas avant l'entraînement : le fine-tuning peut aussi introduire une erreur.

## 9. Pistes d'amélioration
- Vérifier que quantité × prix = montant : ce contrôle, testé dans le notebook, détecte les 2 prix faux sans fausse alerte.
- Augmenter la résolution des images pour mieux lire les petits caractères.
- Ajouter des factures plus variées, car le dataset n'utilise que MAD et 20 % de TVA.
- Tester sur plus de factures : avec 30 exemples, une seule erreur vaut 3,33 points.

## 10. Difficultés rencontrées
- Envoi des images sur GitHub interrompu (erreur 408) : envoi par lots de 10.
- Aucun GPU disponible sur Google Colab : passage sur Kaggle.
- Session interrompue : reprise à partir des prédictions sauvegardées, puis exécution complète du notebook.

## 11. Fine-tuning, LoRA, QLoRA, quantification, distillation
| Technique | Principe | Objectif |
|---|---|---|
| Fine-tuning | ajuster les poids sur une tâche | spécialiser un modèle |
| LoRA | geler le modèle, entraîner des matrices de faible rang | réduire le coût d'entraînement |
| QLoRA | LoRA sur un modèle quantifié en 4 bits (NF4) | réduire la mémoire d'entraînement |
| Quantification | réduire la précision numérique des poids | réduire l'empreinte mémoire |
| Distillation | un modèle professeur transmet ses capacités à un élève | obtenir un modèle plus compact |

Trois types de distillation :
- **par les réponses** : l'élève apprend sur les réponses générées par le professeur ;
- **par les probabilités** : l'élève imite la distribution des prochains tokens (divergence KL) ;
- **par les représentations** : l'élève imite aussi des couches internes du professeur.

Ce projet utilise SFT et LoRA. QLoRA et la distillation n'ont pas été expérimentés.

## 12. Perspectives
Le modèle pourrait devenir un outil appelé par un agent IA : lecture de la facture, contrôle des calculs, puis validation humaine en cas d'alerte. La même méthode pourrait servir à analyser des photos d'équipements en panne.

## 13. Interface de démonstration
![Interface : comparaison avant et après](resultats/interface_1.png)

![Interface : articles et réponses du modèle](resultats/interface_2.png)

L'interface, réalisée avec Gradio, lit une facture avec le modèle avant et après fine-tuning. Elle affiche un résumé, les articles et trois contrôles, puis permet de télécharger le JSON.

Pour la lancer sur Kaggle :
1. importer `demo_interface.ipynb` et ajouter `resultats/adaptateur.zip` dans **Input** ;
2. activer le GPU T4 x2 et Internet ;
3. cliquer sur **Run All**, puis ouvrir le lien `.gradio.live`.
