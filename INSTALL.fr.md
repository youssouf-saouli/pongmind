# Installation et lancement (guide débutant)

[English](INSTALL.md)

## Le plus simple : sans installation
Ouvrez le lien de la démo en ligne dans le README.

## Lancer la démo sur votre ordinateur
1. Installez **Python 3.10+** depuis https://www.python.org/downloads/ (sous Windows, cochez « Add Python to PATH »).
2. Téléchargez ce dépôt : bouton vert **Code** → **Download ZIP**, puis dézippez.
3. Lancez :
   - **Windows :** double-cliquez sur `run.bat`.
   - **macOS / Linux :** ouvrez un terminal dans le dossier et lancez `./run.sh`.
4. Le navigateur ouvre http://localhost:8000. `Ctrl+C` dans la fenêtre pour arrêter.

La démo ne nécessite aucun paquet : Python sert seulement les fichiers.

## Entraîner sur le vrai Pong Atari (optionnel, long)
- Windows : dans un terminal ouvert dans le dossier, `run.bat train`
- macOS / Linux : `./run.sh train`

Cela crée un environnement virtuel, installe PyTorch, Gymnasium et ale-py (les ROMs Atari sont fournies avec ale-py, rien d'autre à télécharger), entraîne un DQN pendant 1 000 000 de pas sur `ALE/Pong-v5`, enregistre `models/pong_atari_dqn.pth` puis la vidéo `docs/pong_ale.mp4`. Comptez environ 1 h avec un GPU NVIDIA, 3–5 h sur le CPU d'un portable. Ctrl+C arrête à tout moment : le meilleur modèle est déjà sauvegardé.

## Réentraîner l'IA du navigateur (optionnel, quelques minutes)
`run.bat train-browser` / `./run.sh train-browser` : entraîne le petit MLP 300 000 pas et remplace `web/model.json`. Rechargez la page pour jouer contre lui.

## Problèmes ?
- « python n'est pas reconnu » : réinstallez Python en cochant « Add Python to PATH ».
- Port 8000 occupé : changez `8000` dans `run.bat` / `run.sh`.
