# Analyse de sentiments de tweets

Classification de tweets en anglais selon leur sentiment (**négatif**, **neutre**, **positif**) avec Python et scikit-learn.
Projet réalisé dans le cadre du Master 2 IDEAL (Université de Lorraine), cours *Algorithmes d'analyse de données*.

## Résultat principal

Le meilleur modèle, une **régression logistique sur TF-IDF avec bigrammes**, classe correctement **58,7 %** des tweets de test, contre **48,3 %** pour un modèle de référence qui répond toujours « neutre ».

| Modèle | Accuracy | F1 macro | Recall négatif |
| --- | --- | --- | --- |
| Référence (toujours neutre) | 0,483 | 0,217 | 0,000 |
| Naive Bayes | 0,554 | 0,511 | 0,260 |
| Régression logistique | 0,568 | 0,566 | 0,685 |
| SVM linéaire | 0,571 | 0,563 | 0,578 |
| MLP (réseau de neurones) | 0,577 | 0,560 | 0,449 |
| **Régression logistique + bigrammes** | **0,587** | **0,584** | **0,687** |

## Données

- **Train** : 50 306 tweets (49 443 après suppression des doublons)
- **Test** : 12 284 tweets
- Colonnes : identifiant, polarité (-1, 0, +1), texte brut

Les fichiers de données ne sont pas inclus dans ce dépôt. Pour exécuter le notebook, placez `train_tweets.txt` et `test_tweets.txt` dans le même dossier que celui-ci.

## Démarche

1. **Analyse descriptive** : répartition des classes, longueur des tweets, mots et hashtags fréquents.
2. **Préparation des données** :
   - lecture correcte du fichier (guillemets non fermés qui fusionnaient des lignes) ;
   - suppression de 779 doublons, dont 84 tweets annotés avec deux polarités contradictoires ;
   - nettoyage du texte (liens, mentions, caractères codés, mots vides) en **conservant les négations** (*not*, *no*, *never*), qui inversent le sentiment.
3. **Modélisation** : représentation TF-IDF, puis comparaison de quatre modèles, avec rééquilibrage des classes (`class_weight="balanced"`) et ajout des bigrammes (*not good*).
4. **Métadonnées** : étude des émoticônes et des emojis, et règle simple pour aider le modèle.

## Ce que j'ai appris de ce projet

- **Les classes sont déséquilibrées**, et la répartition change entre train et test (16 % puis 32 % de tweets négatifs). Sans rééquilibrage, Naive Bayes ne retrouve qu'un tweet négatif sur quatre.
- **Le nettoyage peut cacher des pièges.** Par exemple, l'émoticône `:/` se trouve dans chaque lien `http://` : sans retirer les liens, on compte 14 122 tweets « tristes » au lieu de 341.
- **Le train ne contient aucun emoji, le test en contient 539.** Les deux fichiers n'ont pas été préparés de la même façon, et le modèle ne peut donc pas apprendre le sens des emojis. Certains sont d'ailleurs ambigus : 😭 apparaît autant dans des tweets négatifs que positifs.
- **La difficulté principale est de distinguer un tweet négatif d'un tweet neutre**, car le sentiment y est souvent faible ou ironique.

## Pistes d'amélioration

- Pondération Delta TF-IDF et plongements word2vec
- Réseaux CNN + LSTM, qui tiennent compte de l'ordre des mots
- Un jeu d'entraînement qui conserve les emojis

## Contenu du dépôt

| Fichier | Description |
| --- | --- |
| `Projet_sentiment_ameliore.ipynb` | Notebook complet : code, graphiques et analyses |
| `Rapport_analyse_sentiments.pdf` | Rapport du projet |

## Exécution

```bash
pip install pandas scikit-learn matplotlib jupyter
jupyter notebook Projet_sentiment_ameliore.ipynb
```

Puis *Run All*. L'exécution complète prend environ une minute.

