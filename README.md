ML Risk Credit Project

Description  
Ce projet a pour objectif de construire un modèle de machine learning permettant d’identifier les clients présentant un risque de défaut de paiement.  

Le travail couvre les principales étapes d’un projet de data science : exploration des données, préparation des données, modélisation et évaluation des performances.

Structure du projet  
Le dossier `data` contient les données utilisées pour le projet.  

Le dossier `Notebooks` contient trois notebooks :
- 01_EDA.ipynb : analyse exploratoire des données  
- 02_features_engineering.ipynb : nettoyage et préparation des données  
- 03_Modelisation.ipynb : entraînement des modèles, comparaison et évaluation  

Le fichier `requirements.txt` liste les librairies Python nécessaires pour exécuter le projet.

Modèles utilisés  
Une régression logistique est utilisée comme modèle de référence.  
Un modèle LightGBM est ensuite entraîné comme modèle principal.

Les modèles sont évalués à l’aide de l’AUC, de la matrice de confusion et du recall. Différents seuils de décision sont testés afin de trouver un compromis entre la détection des clients à risque et la limitation du refus de clients non risqués.

Conclusion  
Le modèle LightGBM présente de meilleures performances globales que la régression logistique. Ce projet montre l’importance de ne pas se limiter à une seule métrique et de prendre en compte l’analyse des erreurs pour construire un modèle exploitable.
