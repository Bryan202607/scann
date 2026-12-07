# NexusStep

Contrôle d'accès local par analyse 3D de la démarche (jambes), 4 caméras statiques.

## Installation (Windows)

```
pip install -r requirements-dev.txt
copy config.example.yaml config.yaml      # adapter caméras, mire, modèle
python audit.py                           # audit complet en une commande (code 0 = conforme)
```

`onnxruntime-directml` est installé sous Windows : une seule dépendance couvre Nvidia et AMD (DirectX 12).
Le fournisseur choisi (CUDA, DirectML ou CPU) est journalisé ; en cas d'échec GPU (pilote, VRAM) le CPU prend le relais.

## Modèle de pose 2D

```
pip install ultralytics
yolo export model=yolov8n-pose.pt format=onnx imgsz=640
```
Placer `yolov8n-pose.onnx` dans `models/` (ou ajuster `pose_model` dans `config.yaml`).
Hypothèse par défaut : une seule personne dans la zone (détection la plus confiante par caméra).

## Brique 1 : capture + calibration

```
python -m nexusstep.calibration intrinsics cam0     # une fois par caméra, à la résolution d'usage
python -m nexusstep.calibration extrinsics          # mire à plat au sol, vue des 4 caméras
```
Mire : échiquier sur support rigide et plan, coins internes cols x rows de parité différente (ex. 8 x 5), cases >= 10 cm.
Repère monde : origine au coin de la mire, Z vers le haut, mètres.

## Brique 2 : pose 2D, triangulation 3D, brindille

- `pose2d.py` : YOLOv8-pose ONNX, choix automatique du fournisseur, repli CPU.
- `fusion3d.py` : triangulation DLT pondérée, rejet d'une caméra aberrante (leave-one-out).
- `skeleton.py` : 17 articulations, 16 os. `simulation.py` : données simulées (mode test).
- `python -m nexusstep.preview previews` : métriques + PNG sur données synthétiques.

## Brique 3 : mesures des jambes, balance, signature

- `gait.py` : 14 mesures (cuisses, tibias, jambes, hanches, écart des pieds min/max, pas min/max, cadence, flexion des genoux).
- `balance.py` : `corrigé = brut x gain + offset` (ex. 30 cm mesuré, 32 cm réel : +2 cm). Gain ajusté seulement si les références couvrent une large plage (>= 20 %), sinon offset seul.
- `signature.py` : clé SHA-256 du vecteur quantifié, enrôlement (>= 3 marches), comparaison aux profils avec tolérance `max(k x écart-type, plancher)`.
- `pipeline.py` : détections 2D -> 3D -> mesures -> balance. `python -m nexusstep.preview previews` génère les PNG et `metrics.json`.
- Tolérances par défaut (`signature.py`) : planchers 20 mm, 0,25 pas/s, 5° ; à valider sur marches réelles.

## Brique 4 : base sécurisée, comptes et rôles (version 0.4.0)

Versions : `0.<brique>.<correctif>`, définie dans `nexusstep/__init__.py`, incrémentée à chaque mise à jour.

- `security/crypto.py` : Argon2id (mots de passe et déverrouillage des clés), AES-256-GCM (chiffrement), Ed25519 (signatures).
- `security/rbac.py` : 3 rôles (Fondateur, Co-fondateur, Développeur) et leurs droits.
- `security/vault.py` : base SQLite. Profils et réglages chiffrés et signés ; manifeste signé (détecte ajout, suppression, retour en arrière) ; journal d'audit chaîné par hachage ; ancre de confiance (`nexusstep.anchor`) à conserver HORS de la base (en mode Groupé : sur la machine 4).
- Compte initial `admin` / `admin` : le changement est imposé à la première connexion et les clés sont alors régénérées.
- Les Développeurs n'ont aucune clé : ils ne peuvent cryptographiquement pas lire ni modifier la production.
- Limites connues : un retour complet à une ancienne sauvegarde de la base n'est détectable que si l'ancre est mise à jour côté machine 4 ; les entrées du journal créées hors session privilégiée (échecs de connexion) sont chaînées mais non signées.

## Brique 5 : mode Groupé (réseau) et Individuel (version 0.5.0)

- `net/pki.py` : autorité du cluster (`ca.key` à garder sur la machine du Fondateur, jamais copiée ailleurs) et un certificat par machine (rôle dans le CN, IP en SAN). TLS 1.3, certificat client obligatoire.
- `net/wire.py` : appels JSON préfixés par leur longueur (8 Mio max), délais de connexion et d'appel, aucune désérialisation d'objets.
- `net/services.py`, `net/node.py` : machines 1 (base), 2 (fusion 3D), 3 (brindille). Seul le rôle `orchestrator` est servi.
- `orchestrator.py` : machine 4. Refus par défaut : toute erreur donne ROUGE et est inscrite au journal. Aucun passage validé sans session officielle active ni trace au journal.
- Déclaration de l'architecture (IP, ports) et sessions officielles : Fondateur et Co-fondateur (`SecureDB.set_cluster`, `start_session`, `stop_session`).

Mise en place :
```
python -c "from pathlib import Path; from nexusstep.net import pki; pki.create_ca(Path('pki/ca')); [pki.issue_node(Path('pki/ca'), Path(f'pki/{r}'), r, '192.168.1.1x') for r in pki.ROLES]"
python -m nexusstep.net.node db --certs pki/db --port 7001 --db nexusstep.db
python -m nexusstep.net.node skeleton --certs pki/skeleton --port 7003 --calibration calibration_data --cameras cam0,cam1,cam2,cam3
python -m nexusstep.net.node fusion --certs pki/fusion --port 7002 --simulate   # capture live : brique suivante
```
(remplacer l'IP de chaque certificat par celle de la machine correspondante, copier uniquement `pki/<rôle>` sur chaque machine)

## Brique 6 : capture live et interface (version 0.6.0)

Lancement : `python -m nexusstep --config config.yaml` (mode `individual` ou `group` dans la config).

- `live.py` : machine 2. Les caméras restent ouvertes ; une marche commence quand les jambes sont vues par au moins 2 caméras pendant 3 images, et se termine après 6 images sans personne. Zone vide ou passage trop court : aucun résultat (ce n'est pas un refus). Image à une résolution différente de la calibration : refus.
- `orchestrator.py` : `build_individual` (caméras, modèle de pose et calibration locaux) et `orchestrator_from_store` (mode Groupé).
- `testmode.py` : mode test / simulation isolée, ouvert à tous les rôles dont Développeur : personnes simulées, base en mémoire, aucune clé, aucune validation réelle.
- `ui/` : connexion, changement obligatoire du mot de passe initial, écran de contrôle (brindille, mesures, voyants, clé de signature). La session officielle est réservée au Fondateur et au Co-fondateur.
- Première utilisation (mode individual) : la base est créée, compte `admin` / `admin`, mot de passe à changer immédiatement.
- Hypothèse : une seule personne dans la zone de marche.

## Brique 7 : administration (version 0.7.0)

Bouton « Administration… » de l'écran de contrôle (Fondateur et Co-fondateur ; la capture est impossible tant qu'une session de contrôle tourne).

- **Profils** : enrôlement (3 à 12 marches mesurées, balance appliquée), activation / désactivation, suppression.
- **Calibration** : vraies valeurs en mm + marches mesurées = correction automatique (ex. 430 mesuré, 450 réel : +20 mm). Plusieurs personnes de tailles différentes (écart >= 20 %) permettent d'ajuster aussi le gain. Seuil de tolérance k.
- **Comptes** : créer, modifier, révoquer (Fondateur seul ; le Co-fondateur les voit en lecture).
- **Architecture** : IP et ports des 4 machines du mode Groupé.
- **Journal et clés** : journal d'audit, vérification d'intégrité complète, renouvellement des clés (Fondateur seul, mot de passe redemandé).
- `admin.py` : mêmes opérations en mode Individuel (base locale) et Groupé (via la machine 1, liste blanche d'opérations).
- Les droits sont toujours contrôlés par la base, pas par l'interface : griser un bouton n'est qu'un confort.

## Générer l'application Windows (version 0.7.1)

Trois chemins, tous nommés avec la version (`NexusStep-Setup-0.7.1.exe`, `NexusStep-0.7.1-windows-x64.zip`) :

1. **GitHub (recommandé)** : pousser le projet, puis `git tag v0.7.1 && git push --tags`. Le workflow `.github/workflows/build-windows.yml`
   construit sur Windows, teste l'exécutable construit (`--selftest`) et publie l'installeur et le zip dans l'onglet *Releases*.
   Lancement manuel possible depuis l'onglet *Actions* (« Run workflow »).
2. **Sur un PC Windows** : `pip install -r requirements-dev.txt pyinstaller` puis `python installer/build.py`
   (résultat dans `dist/`). L'installeur demande en plus Inno Setup 6 ; sans lui, le zip est produit quand même.
3. **Diagnostic** d'une installation : `NexusStep.exe --selftest rapport.txt` (code de sortie 0 si tout fonctionne).

Mises à jour : `python tools/release.py patch -m "ce qui change"` (0.7.1 -> 0.7.2) ou `brick` (-> 0.8.0). Cela met à jour
`nexusstep/__init__.py` et `CHANGELOG.md` ; `audit.py` vérifie que les deux concordent. Une nouvelle version s'installe par-dessus
l'ancienne sans toucher aux données.

Données de l'utilisateur : `%APPDATA%\NexusStep` (config.yaml, base chiffrée, ancre de confiance, calibration, modèle, journal
`nexusstep.log`). Au premier lancement, config.yaml est copiée depuis l'exemple : y renseigner les caméras, puis calibrer.

**Modèle de pose** : non fourni (voir `models\LISEZMOI.txt`). Les modèles YOLOv8 d'Ultralytics sont sous licence **AGPL-3.0** :
vérifier qu'elle convient avant tout déploiement, ou utiliser un autre modèle de pose 17 points au format ONNX.
