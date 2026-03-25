# Système de surveillance intelligent

> Détection de mouvement en temps réel + YOLOv8 + Alerte email + Enregistrement vidéo automatique

---

## Fonctionnalités

- Détection de mouvement par soustraction de fond (MOG2)
- Identification des objets via YOLOv8 (80 classes)
- Alerte email avec photo dès qu'une personne/voiture est détectée
- Enregistrement automatique des clips en MP4
- HUD temps réel : FPS, statut, durée session, compteur alertes
- Visualisation du masque de mouvement (touche M)
- Pause / reprise (touche P)

## Installation

```bash
pip install -r requirements_surveillance.txt
python surveillance.py
```

YOLOv8n (~6 MB) est téléchargé automatiquement au premier lancement.

## Configuration email (Gmail)

1. Active la validation en 2 étapes sur ton compte Google
2. Va dans Compte Google → Sécurité → Mots de passe des applications
3. Génère un "App Password" pour "Mail"
4. Dans `surveillance.py` :

```python
EMAIL_ENABLED   = True
SENDER_EMAIL    = "ton_email@gmail.com"
SENDER_PASSWORD = "xxxx xxxx xxxx xxxx"   # App Password (16 caractères)
RECEIVER_EMAIL  = "destinataire@gmail.com"
```

## Contrôles clavier

| Touche | Action |
|---|---|
| M | Afficher/masquer le masque de mouvement |
| P | Pause / Reprise |
| Q | Quitter |

## Architecture

```
Webcam → OpenCV → MOG2 (mouvement ?)
                      └─ oui → YOLOv8 → personne/voiture ?
                                              └─ oui → Email + Photo
                                         → Enregistrement MP4
```

## Technologies

| Outil | Rôle |
|---|---|
| OpenCV | Capture vidéo, rendu, soustraction de fond MOG2 |
| YOLOv8 (Ultralytics) | Détection d'objets deep learning |
| NumPy | Traitement des matrices de pixels |
| smtplib | Envoi d'emails avec pièce jointe |
| threading | Alertes non-bloquantes |

## Auteur

**Syrine Toumi ** — LinkedIn : https://www.linkedin.com/in/syrine-toumi-36a11425b/  · GitHub : https://github.com/SYRINEto/Syst-me-de-surveillance-intelligent.git