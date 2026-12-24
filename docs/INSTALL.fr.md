# Installation et lancement (guide débutant)

[English](INSTALL.md)

## Le plus simple : sans installation
Ouvrez le lien de la démo en ligne dans le README.

## Lancer la démo sur votre ordinateur
1. Installez **Python 3.10+** depuis https://www.python.org/downloads/ (sous Windows, cochez « Add Python to PATH »).
2. Téléchargez ce dépôt : bouton vert **Code** → **Download ZIP**, puis dézippez.
3. Lancez :
   - **Windows :** double-cliquez sur `scripts/run.bat`.
   - **macOS / Linux :** ouvrez un terminal dans le dossier et lancez `scripts/run.sh`.
4. Le navigateur ouvre http://localhost:8000. `Ctrl+C` dans la fenêtre pour arrêter.

La démo ne nécessite aucun paquet : Python sert seulement les fichiers.

## Entraîner (optionnel, long)
Toutes les commandes se lancent depuis le dossier du projet. La première installe le nécessaire dans `.venv` (rien d'autre ne change sur votre ordinateur). Les jeux Atari sont fournis avec le paquet `ale-py`.

| Quoi | Windows | macOS / Linux |
|---|---|---|
| Étape 1 : battre le CPU Atari (3–5 h sur le CPU d'un portable) | `scripts\run.bat train` | `scripts/run.sh train` |
| Étape 2 : adversaires variés et self-play | `scripts\run.bat selfplay` | `scripts/run.sh selfplay` |
| Examen contre chaque type d'adversaire | `scripts\run.bat exam` | `scripts/run.sh exam` |
| Tests automatiques | `scripts\run.bat test` | `scripts/run.sh test` |
| Petite IA du jeu de secours (minutes) | `scripts\run.bat train-backup` | `scripts/run.sh train-backup` |

Les deux étapes sauvegardent régulièrement : arrêtez avec Ctrl+C, relancez la même commande, elles continuent.

**Sur un Mac, en arrière-plan :** `scripts/selfplay-mac.sh start`, puis `status`, `stop` ou `finish`. Le script garde le Mac éveillé et redémarre après un plantage. (Écrit pour Apple Silicon, pas encore testé sur un vrai Mac.)

## Problèmes ?
- « python n'est pas reconnu » : réinstallez Python en cochant « Add Python to PATH ».
- Port 8000 occupé : changez `8000` dans `scripts/run.bat` / `scripts/run.sh`.
