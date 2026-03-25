"""
Système de surveillance intelligent
Détection de mouvement + YOLOv8 + Alerte email + Enregistrement vidéo
"""

import cv2
import numpy as np
import time
import os
import threading
import smtplib
import ssl
from email.mime.multipart import MIMEMultipart
from email.mime.text     import MIMEText
from email.mime.image    import MIMEImage
from datetime            import datetime

# ─────────────────────────────────────────────
# CONFIGURATION — modifie ces valeurs
# ─────────────────────────────────────────────

# Email (utilise un compte Gmail dédié)
EMAIL_ENABLED      = True          # Passe à True quand tu as configuré Gmail
SENDER_EMAIL       = "1cyrine.toumi@gmail.com"
SENDER_PASSWORD    = "uygsansoatktfppw"   # App Password Gmail (pas ton vrai mdp)
RECEIVER_EMAIL     = "1cyrine.toumi@gmail.com"

# Détection
MOTION_THRESHOLD   = 500           # surface min (pixels²) pour déclencher
CONFIDENCE_MIN     = 0.45          # confiance min YOLO pour afficher
ALERT_CLASSES      = {"person", "car", "motorcycle", "bicycle", "cat", "dog"}
ALERT_COOLDOWN     = 30            # secondes entre deux alertes email

# Enregistrement
RECORD_DIR         = "recordings"
RECORD_SECONDS_AFTER = 5          # secondes d'enregistrement après dernier mouvement

# Affichage
SHOW_ALL_DETECTIONS = True         # afficher toutes les classes ou seulement ALERT_CLASSES

# ─────────────────────────────────────────────
# INSTALLATION YOLO AU PREMIER LANCEMENT
# ─────────────────────────────────────────────

try:
    from ultralytics import YOLO
    print("[OK] ultralytics importe.")
except ImportError:
    print("[INSTALL] Installation de ultralytics...")
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics"])
    from ultralytics import YOLO
    print("[OK] ultralytics installe.")

# ─────────────────────────────────────────────
# COULEURS PAR CLASSE (BGR)
# ─────────────────────────────────────────────

CLASS_COLORS = {
    "person":     (0,   80,  220),
    "car":        (0,  180,  255),
    "motorcycle": (0,  200,  150),
    "bicycle":    (80, 200,    0),
    "cat":        (220,  0,  200),
    "dog":        (200, 120,   0),
}
DEFAULT_COLOR = (180, 180, 180)

# ─────────────────────────────────────────────
# CLASSE EMAIL
# ─────────────────────────────────────────────

class AlertMailer:
    """Envoie des alertes email avec photo en thread séparé."""

    def __init__(self):
        self.last_sent  = 0
        self.sending    = False

    def send(self, frame, labels):
        """Appel non-bloquant — lance un thread."""
        now = time.time()
        if not EMAIL_ENABLED:
            print(f"[ALERTE] {labels} détecté(s) — email désactivé.")
            return
        if self.sending or (now - self.last_sent) < ALERT_COOLDOWN:
            return
        self.last_sent = now
        t = threading.Thread(target=self._send_thread, args=(frame.copy(), labels), daemon=True)
        t.start()

    def _send_thread(self, frame, labels):
        self.sending = True
        try:
            # Encoder l'image en JPEG en mémoire
            _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            img_bytes = buffer.tobytes()

            ts      = datetime.now().strftime("%d/%m/%Y à %H:%M:%S")
            subject = f"[ALERTE] {', '.join(labels)} détecté(s)"
            body    = f"Détection le {ts}\nObjets : {', '.join(labels)}"

            msg = MIMEMultipart()
            msg["From"]    = SENDER_EMAIL
            msg["To"]      = RECEIVER_EMAIL
            msg["Subject"] = subject
            msg.attach(MIMEText(body, "plain"))
            msg.attach(MIMEImage(img_bytes, name="alerte.jpg"))

            context = ssl.create_default_context()
            with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as srv:
                srv.login(SENDER_EMAIL, SENDER_PASSWORD)
                srv.sendmail(SENDER_EMAIL, RECEIVER_EMAIL, msg.as_string())

            print(f"[EMAIL] Alerte envoyée à {RECEIVER_EMAIL}")
        except Exception as e:
            print(f"[EMAIL ERREUR] {e}")
        finally:
            self.sending = False


# ─────────────────────────────────────────────
# CLASSE ENREGISTREMENT
# ─────────────────────────────────────────────

class VideoRecorder:
    """Enregistre des clips vidéo quand il y a du mouvement."""

    def __init__(self, fps=20, w=1280, h=720):
        self.fps      = fps
        self.w        = w
        self.h        = h
        self.writer   = None
        self.last_motion = 0
        os.makedirs(RECORD_DIR, exist_ok=True)

    def notify_motion(self):
        """Appelé à chaque frame avec mouvement."""
        self.last_motion = time.time()
        if self.writer is None:
            fname  = os.path.join(
                RECORD_DIR,
                datetime.now().strftime("rec_%Y%m%d_%H%M%S.mp4")
            )
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(fname, fourcc, self.fps, (self.w, self.h))
            print(f"[REC] Début enregistrement : {fname}")

    def write(self, frame):
        """Écrit une frame si on est en période d'enregistrement."""
        if self.writer is None:
            return
        resized = cv2.resize(frame, (self.w, self.h))
        self.writer.write(resized)
        # Arrête l'enregistrement si plus de mouvement depuis X secondes
        if time.time() - self.last_motion > RECORD_SECONDS_AFTER:
            self.writer.release()
            self.writer = None
            print("[REC] Fin enregistrement.")

    def is_recording(self):
        return self.writer is not None

    def release(self):
        if self.writer:
            self.writer.release()
            self.writer = None


# ─────────────────────────────────────────────
# CLASSE DÉTECTION DE MOUVEMENT
# ─────────────────────────────────────────────

class MotionDetector:
    """Soustraction de fond pour détecter le mouvement."""

    def __init__(self):
        # MOG2 : Mixture of Gaussians — robuste aux changements de lumière
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500,
            varThreshold=50,
            detectShadows=True
        )
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def detect(self, frame):
        """
        Retourne (motion_detected, mask, contours)
        motion_detected : bool
        mask            : image binaire du mouvement
        area            : surface totale du mouvement en pixels²
        """
        # Appliquer la soustraction de fond
        fg_mask = self.bg_subtractor.apply(frame)

        # Supprimer les ombres (gris → noir)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        # Morphologie pour enlever le bruit (petits pixels parasites)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN,  self.kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.kernel)
        fg_mask = cv2.dilate(fg_mask, self.kernel, iterations=2)

        # Trouver les contours des zones de mouvement
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Surface totale de mouvement
        total_area = sum(cv2.contourArea(c) for c in contours)
        motion = total_area > MOTION_THRESHOLD

        return motion, fg_mask, total_area


# ─────────────────────────────────────────────
# CLASSE PRINCIPALE
# ─────────────────────────────────────────────

class SmartSurveillance:

    def __init__(self, width=1280, height=720):
        self.w = width
        self.h = height

        # Charger YOLOv8 nano (léger, rapide sur CPU)
        print("[LOAD] Chargement de YOLOv8n...")
        self.model = YOLO("yolov8n.pt")   # téléchargé auto au premier lancement (~6 MB)
        print("[OK] YOLOv8n prêt.")

        self.motion_detector = MotionDetector()
        self.mailer          = AlertMailer()
        self.recorder        = None        # initialisé après ouverture caméra

        # État
        self.show_mask       = False
        self.paused          = False
        self.fps_time        = time.time()
        self.fps             = 0
        self.frame_cnt       = 0

        # Stats session
        self.total_alerts    = 0
        self.session_start   = time.time()

    # ── YOLO ──────────────────────────────────

    def run_yolo(self, frame):
        """Retourne liste de (label, confidence, x1,y1,x2,y2)."""
        results = self.model(frame, verbose=False, conf=CONFIDENCE_MIN)[0]
        detections = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            label  = self.model.names[cls_id]
            conf   = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            if SHOW_ALL_DETECTIONS or label in ALERT_CLASSES:
                detections.append((label, conf, x1, y1, x2, y2))
        return detections

    # ── Rendu ─────────────────────────────────

    def draw_detections(self, frame, detections):
        """Dessine les bounding boxes et labels YOLO."""
        alert_labels = []
        for label, conf, x1, y1, x2, y2 in detections:
            color    = CLASS_COLORS.get(label, DEFAULT_COLOR)
            is_alert = label in ALERT_CLASSES

            # Boîte
            thickness = 2 if is_alert else 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

            # Badge label
            badge_text = f"{label} {conf:.0%}"
            (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 8, y1), color, -1)
            cv2.putText(frame, badge_text, (x1 + 4, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

            if is_alert:
                alert_labels.append(label)

        return alert_labels

    def draw_hud(self, frame, motion, area, recording, detections):
        """Affiche le HUD d'informations."""
        # FPS
        self.frame_cnt += 1
        now = time.time()
        if now - self.fps_time >= 1.0:
            self.fps       = self.frame_cnt
            self.frame_cnt = 0
            self.fps_time  = now

        # Barre de statut en haut
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (self.w, 40), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Indicateur mouvement
        m_color = (0, 220, 80) if motion else (100, 100, 100)
        m_label = f"MOUVEMENT  {int(area)}px²" if motion else "CALME"
        cv2.circle(frame, (18, 20), 7, m_color, -1, cv2.LINE_AA)
        cv2.putText(frame, m_label, (32, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, m_color, 1, cv2.LINE_AA)

        # Indicateur enregistrement
        if recording:
            cv2.circle(frame, (220, 20), 7, (0, 0, 220), -1, cv2.LINE_AA)
            cv2.putText(frame, "REC", (234, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 220), 1, cv2.LINE_AA)

        # FPS + stats
        elapsed = int(now - self.session_start)
        m, s    = divmod(elapsed, 60)
        cv2.putText(frame, f"FPS: {self.fps}  |  Session: {m:02d}:{s:02d}  |  Alertes: {self.total_alerts}",
                    (self.w - 360, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)

        # Instructions bas d'écran
        cv2.putText(frame, "[M] masque  [P] pause  [Q] quitter",
                    (10, self.h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1, cv2.LINE_AA)

        # Détections en bas à droite
        if detections:
            labels_unique = list(dict.fromkeys(d[0] for d in detections))
            cv2.putText(frame, "Détecté : " + ", ".join(labels_unique),
                        (10, self.h - 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 100), 1, cv2.LINE_AA)

    # ── Boucle principale ─────────────────────

    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.h)

        if not cap.isOpened():
            print("[ERREUR] Webcam introuvable.")
            return

        # Adapter aux dimensions réelles de la caméra
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_cam  = cap.get(cv2.CAP_PROP_FPS) or 20
        self.w, self.h = actual_w, actual_h

        self.recorder = VideoRecorder(fps=int(fps_cam), w=actual_w, h=actual_h)

        print("=" * 55)
        print("   Surveillance intelligente — démarrée")
        print("=" * 55)
        print(f"  Résolution : {actual_w}x{actual_h} @ {fps_cam:.0f}fps")
        print(f"  Seuil mouvement : {MOTION_THRESHOLD}px²")
        print(f"  Classes surveillées : {', '.join(ALERT_CLASSES)}")
        print(f"  Email : {'activé' if EMAIL_ENABLED else 'désactivé'}")
        print("  M=masque | P=pause | Q=quitter")
        print("=" * 55)

        # Chauffe la caméra quelques frames avant de surveiller
        for _ in range(10):
            cap.read()

        while True:
            if not self.paused:
                ret, frame = cap.read()
                if not ret:
                    print("[ERREUR] Perte du flux webcam.")
                    break
                frame = cv2.flip(frame, 1)

            # ── Détection de mouvement ────────
            motion, fg_mask, area = self.motion_detector.detect(frame)

            detections   = []
            alert_labels = []

            # ── YOLO uniquement si mouvement ──
            if motion:
                self.recorder.notify_motion()
                detections   = self.run_yolo(frame)
                alert_labels = self.draw_detections(frame, detections)

                # Alerte si classe dangereuse
                if alert_labels:
                    self.total_alerts += 1
                    self.mailer.send(frame, alert_labels)

            # ── Enregistrement ────────────────
            self.recorder.write(frame)

            # ── Affichage ─────────────────────
            display = frame.copy()

            if self.show_mask:
                # Superpose le masque de mouvement en vert
                mask_colored = cv2.cvtColor(fg_mask, cv2.COLOR_GRAY2BGR)
                mask_colored[:, :, 0] = 0
                mask_colored[:, :, 2] = 0
                display = cv2.addWeighted(display, 0.7, mask_colored, 0.5, 0)

            self.draw_hud(display, motion, area, self.recorder.is_recording(), detections)

            cv2.imshow("Surveillance intelligente", display)

            # ── Clavier ───────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key == ord('m'):
                self.show_mask = not self.show_mask
            elif key == ord('p'):
                self.paused = not self.paused
                state = "PAUSE" if self.paused else "REPRISE"
                print(f"[{state}]")

        # Nettoyage
        self.recorder.release()
        cap.release()
        cv2.destroyAllWindows()

        elapsed = int(time.time() - self.session_start)
        m, s    = divmod(elapsed, 60)
        print(f"\nSession terminée — durée : {m:02d}:{s:02d} — alertes : {self.total_alerts}")


# ─────────────────────────────────────────────
if __name__ == "__main__":
    app = SmartSurveillance(width=1280, height=720)
    app.run()