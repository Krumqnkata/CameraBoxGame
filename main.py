"""
╔══════════════════════════════════════════════════════════════╗
║              🥊  AR BOXING  –  main.py                       ║
║                                                              ║
║  Stack : OpenCV  │  MediaPipe Pose  │  Pygame  │  NumPy      ║
║                                                              ║
║  Controls:                                                   ║
║    SPACE  – Start / Rematch                                  ║
║    ESC    – Quit                                             ║
║                                                              ║
║  Setup:                                                      ║
║    pip install opencv-python mediapipe pygame numpy          ║
╚══════════════════════════════════════════════════════════════╝
"""

import sys
import time

import cv2
import mediapipe as mp
import numpy as np
import pygame

# ── Constants ──────────────────────────────────────────────────────────────────

WIN_W, WIN_H   = 1440, 800
FPS_TARGET     = 60
GAME_DURATION  = 60          # секунди на рунд

MAX_HP         = 100
HIT_DAMAGE     = 10
HIT_COOLDOWN   = 0.5         # секунди cooldown след удар
# Прагова стойност: дали китката на атакуващия е достатъчно навътре
# в чуждата половина (нормализирана спрямо ширината на полу-кадъра)
PUNCH_DEPTH    = 0.60        # > 60 % навътре в чуждата половина → удар
Y_TOLERANCE    = 200         # максимална вертикална разлика (px) за хит

# Palette
WHITE  = (255, 255, 255)
BLACK  = (0,   0,   0)
DARK   = (20,  20,  20)
GRAY   = (80,  80,  80)
RED    = (220, 50,  50)
GREEN  = (50,  200, 80)
ORANGE = (255, 140, 0)
YELLOW = (255, 215, 0)
CYAN   = (0,   210, 210)

# MediaPipe landmark IDs (shortcuts)
_LM = mp.solutions.pose.PoseLandmark
L_WRIST  = _LM.LEFT_WRIST
R_WRIST  = _LM.RIGHT_WRIST
NOSE     = _LM.NOSE
L_SHLDR  = _LM.LEFT_SHOULDER
R_SHLDR  = _LM.RIGHT_SHOULDER
L_EAR    = _LM.LEFT_EAR
R_EAR    = _LM.RIGHT_EAR


# ── Sound generation ───────────────────────────────────────────────────────────

def _make_punch_sound() -> pygame.mixer.Sound:
    """Процедурно генерира звук на удар (бял шум + exponential decay)."""
    sr, dur = 22050, 0.13
    t = np.linspace(0, dur, int(sr * dur), False)
    wave = (np.random.randn(len(t)) * np.exp(-t * 35) * 0.75 * 32767).astype(np.int16)
    stereo = np.column_stack([wave, wave])
    return pygame.sndarray.make_sound(stereo)


def _make_gong_sound() -> pygame.mixer.Sound:
    """Процедурно генерира 'гонг' (сина вълна + бавно затихване)."""
    sr, dur = 22050, 1.8
    t = np.linspace(0, dur, int(sr * dur), False)
    wave = (
        (np.sin(2 * np.pi * 220 * t) * 0.5 +
         np.sin(2 * np.pi * 440 * t) * 0.25) *
        np.exp(-t * 1.8) * 0.7 * 32767
    ).astype(np.int16)
    stereo = np.column_stack([wave, wave])
    return pygame.sndarray.make_sound(stereo)


# ── Helper functions ───────────────────────────────────────────────────────────

def hp_color(ratio: float) -> tuple:
    """Цветен градиент: зелено → оранжево → червено спрямо HP процента."""
    if ratio > 0.6:
        return GREEN
    return ORANGE if ratio > 0.3 else RED


def draw_rounded_rect(surf, color, rect: pygame.Rect, radius: int = 8) -> None:
    if rect.width > 0 and rect.height > 0:
        pygame.draw.rect(surf, color, rect, border_radius=radius)


def get_lm(landmarks, idx, w: int, h: int, x_off: int = 0):
    """Връща (px, py) за даден landmark с опционален x-offset."""
    lm = landmarks.landmark[idx]
    return int(lm.x * w) + x_off, int(lm.y * h)


def visibility(landmarks, idx) -> float:
    return landmarks.landmark[idx].visibility


# ── Hit-spark effect ───────────────────────────────────────────────────────────

class HitEffect:
    """Визуален искрен ефект при регистриран удар."""

    def __init__(self, x: int, y: int, color: tuple):
        self.x, self.y = x, y
        self.color = color
        self.life = self.max_life = 0.45
        rng = np.random.default_rng()
        angles = rng.uniform(0, 2 * np.pi, 12)
        speeds = rng.uniform(30, 90, 12)
        self.particles = list(zip(
            np.cos(angles) * speeds,
            np.sin(angles) * speeds,
        ))

    def update(self, dt: float) -> None:
        self.life -= dt

    @property
    def alive(self) -> bool:
        return self.life > 0

    def draw(self, surf: pygame.Surface) -> None:
        t = self.life / self.max_life          # 1.0 → 0.0
        for vx, vy in self.particles:
            elapsed = self.max_life - self.life
            px = int(self.x + vx * elapsed)
            py = int(self.y + vy * elapsed)
            r  = max(1, int(5 * t))
            pygame.draw.circle(surf, self.color, (px, py), r)
        # Централен flash
        flash_r = int(25 * t)
        if flash_r > 0:
            s = pygame.Surface((flash_r * 2, flash_r * 2), pygame.SRCALPHA)
            pygame.draw.circle(s, (*self.color, int(180 * t)), (flash_r, flash_r), flash_r)
            surf.blit(s, (self.x - flash_r, self.y - flash_r))


# ── Player dataclass ───────────────────────────────────────────────────────────

class Player:
    def __init__(self, name: str, bar_color: tuple):
        self.name = name
        self.bar_color = bar_color
        self.hp = MAX_HP
        self.hits_landed = 0
        self.last_hit_time = 0.0   # cooldown timestamp
        self.flash_timer = 0.0     # бял flash при получен удар

    @property
    def alive(self) -> bool:
        return self.hp > 0

    def take_damage(self) -> None:
        self.hp = max(0, self.hp - HIT_DAMAGE)
        self.flash_timer = 0.22

    def can_hit(self) -> bool:
        return time.monotonic() - self.last_hit_time > HIT_COOLDOWN

    def register_hit(self) -> None:
        self.hits_landed += 1
        self.last_hit_time = time.monotonic()

    def update(self, dt: float) -> None:
        self.flash_timer = max(0.0, self.flash_timer - dt)


# ── Main game class ────────────────────────────────────────────────────────────

class BoxingGame:
    MENU      = "MENU"
    COUNTDOWN = "COUNTDOWN"
    PLAYING   = "PLAYING"
    GAME_OVER = "GAME_OVER"

    def __init__(self):
        pygame.init()
        pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)

        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        pygame.display.set_caption("🥊 AR Boxing")
        self.clock = pygame.time.Clock()

        # ── Fonts ──
        self.f_huge  = pygame.font.SysFont("Arial", 96, bold=True)
        self.f_big   = pygame.font.SysFont("Arial", 68, bold=True)
        self.f_med   = pygame.font.SysFont("Arial", 40, bold=True)
        self.f_small = pygame.font.SysFont("Arial", 26, bold=True)
        self.f_tiny  = pygame.font.SysFont("Arial", 20)

        # ── Sounds ──
        try:
            self.snd_hit  = _make_punch_sound()
            self.snd_gong = _make_gong_sound()
        except Exception as exc:
            print(f"[WARN] Sound init failed: {exc}")
            self.snd_hit = self.snd_gong = None

        # ── Camera ──
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  WIN_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WIN_H)
        if not self.cap.isOpened():
            print("[ERROR] Cannot open webcam.")
            pygame.quit()
            sys.exit(1)

        # ── MediaPipe – отделен Pose за всяка половина ──
        opts = dict(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.pose_p1 = mp.solutions.pose.Pose(**opts)
        self.pose_p2 = mp.solutions.pose.Pose(**opts)
        self.mp_draw  = mp.solutions.drawing_utils
        self.mp_pose  = mp.solutions.pose

        # ── Game state ──
        self.state      = self.MENU
        self.countdown  = 3
        self.cd_clock   = 0.0
        self.round_time = float(GAME_DURATION)
        self.effects: list[HitEffect] = []
        self.winner_msg = ""
        self.bg_surf: pygame.Surface | None = None

        self.p1 = Player("P1", (80, 160, 255))
        self.p2 = Player("P2", (255, 80,  80))

        # Latest pose results (None until first frame)
        self.lm1 = None
        self.lm2 = None

    # ═══════════════════════════════════════════════════════════════════════════
    # PUBLIC ENTRY POINT
    # ═══════════════════════════════════════════════════════════════════════════

    def run(self) -> None:
        while True:
            dt = self.clock.tick(FPS_TARGET) / 1000.0
            self._handle_events()
            self._update(dt)
            self._draw()

    # ── Events ─────────────────────────────────────────────────────────────────

    def _handle_events(self) -> None:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                self._quit()
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    self._quit()
                if ev.key == pygame.K_SPACE:
                    if self.state in (self.MENU, self.GAME_OVER):
                        self._reset()
                        self._begin_countdown()
                if ev.key == pygame.K_r and self.state == self.GAME_OVER:
                    self._reset()
                    self._begin_countdown()

    def _quit(self) -> None:
        self.cap.release()
        self.pose_p1.close()
        self.pose_p2.close()
        pygame.quit()
        sys.exit()

    # ── State helpers ──────────────────────────────────────────────────────────

    def _reset(self) -> None:
        self.p1 = Player("P1", (80, 160, 255))
        self.p2 = Player("P2", (255, 80,  80))
        self.round_time = float(GAME_DURATION)
        self.effects.clear()
        self.winner_msg = ""

    def _begin_countdown(self) -> None:
        self.state    = self.COUNTDOWN
        self.countdown = 3
        self.cd_clock  = 1.0

    def _begin_playing(self) -> None:
        self.state = self.PLAYING
        if self.snd_gong:
            self.snd_gong.play()

    def _end_game(self) -> None:
        self.state = self.GAME_OVER
        if self.snd_gong:
            self.snd_gong.play()
        if self.p1.hp > self.p2.hp:
            self.winner_msg = "Player 1 WINS! 🥊"
        elif self.p2.hp > self.p1.hp:
            self.winner_msg = "Player 2 WINS! 🥊"
        else:
            self.winner_msg = "DRAW! 🤝"

    # ═══════════════════════════════════════════════════════════════════════════
    # UPDATE
    # ═══════════════════════════════════════════════════════════════════════════

    def _update(self, dt: float) -> None:
        # Камерата се чете ВИНАГИ (живо видео в менюто + детекция по време на игра)
        self._process_camera()

        if self.state == self.COUNTDOWN:
            self.cd_clock -= dt
            if self.cd_clock <= 0:
                self.countdown -= 1
                self.cd_clock = 1.0
                if self.countdown <= 0:
                    self._begin_playing()

        elif self.state == self.PLAYING:
            self.round_time -= dt
            self.p1.update(dt)
            self.p2.update(dt)
            self.effects = [e for e in self.effects if e.alive]
            for e in self.effects:
                e.update(dt)
            if self.round_time <= 0 or not self.p1.alive or not self.p2.alive:
                self._end_game()

        elif self.state == self.GAME_OVER:
            self.effects = [e for e in self.effects if e.alive]
            for e in self.effects:
                e.update(dt)

    # ── Camera + Pose ──────────────────────────────────────────────────────────

    def _process_camera(self) -> None:
        ret, frame = self.cap.read()
        if not ret:
            return

        frame = cv2.flip(frame, 1)                     # огледален ефект
        frame = cv2.resize(frame, (WIN_W, WIN_H))
        h, w  = WIN_H, WIN_W
        half  = w // 2

        left_half  = frame[:, :half].copy()
        right_half = frame[:, half:].copy()

        # MediaPipe работи с RGB
        res1 = self.pose_p1.process(cv2.cvtColor(left_half,  cv2.COLOR_BGR2RGB))
        res2 = self.pose_p2.process(cv2.cvtColor(right_half, cv2.COLOR_BGR2RGB))

        self.lm1 = res1.pose_landmarks
        self.lm2 = res2.pose_landmarks

        # ── Скелет overlay ──
        draw_spec_p1_lm   = self.mp_draw.DrawingSpec(color=(80, 160, 255), thickness=2, circle_radius=4)
        draw_spec_p1_conn = self.mp_draw.DrawingSpec(color=(80, 160, 255), thickness=2)
        draw_spec_p2_lm   = self.mp_draw.DrawingSpec(color=(255, 80,  80), thickness=2, circle_radius=4)
        draw_spec_p2_conn = self.mp_draw.DrawingSpec(color=(255, 80,  80), thickness=2)

        if self.lm1:
            self.mp_draw.draw_landmarks(
                left_half, self.lm1,
                self.mp_pose.POSE_CONNECTIONS,
                draw_spec_p1_lm, draw_spec_p1_conn,
            )
        if self.lm2:
            self.mp_draw.draw_landmarks(
                right_half, self.lm2,
                self.mp_pose.POSE_CONNECTIONS,
                draw_spec_p2_lm, draw_spec_p2_conn,
            )

        # Сглобяване на кадъра
        frame[:, :half]  = left_half
        frame[:, half:]  = right_half

        # ── Хит детекция (само по време на игра) ──
        if self.state == self.PLAYING:
            self._detect_hits(h, half)

        # ── Конвертиране до Pygame Surface ──
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.bg_surf = pygame.image.frombuffer(rgb.tobytes(), (WIN_W, WIN_H), "RGB")

    # ── Hit detection ──────────────────────────────────────────────────────────

    def _detect_hits(self, h: int, half: int) -> None:
        """
        Логика:
          P1 е в лявата половина  (x: 0 … half).
          P2 е в дясната половина (x: half … WIN_W).

          Удар на P1 → P2:  Китката на P1, изразена в нормализирани координати
                             на лявата половина, трябва да е > PUNCH_DEPTH (напр. 0.60).
                             Вертикалното разстояние до целевите точки на P2
                             трябва да е < Y_TOLERANCE.

          Удар на P2 → P1:  Симетрично – китката на P2 < (1 - PUNCH_DEPTH).
        """
        # ── P1 удря P2 ──
        if self.lm1 and self.lm2 and self.p2.can_hit():
            wrist_ids   = [L_WRIST, R_WRIST]
            target_ids  = [NOSE, L_EAR, R_EAR, L_SHLDR, R_SHLDR]

            for wid in wrist_ids:
                if visibility(self.lm1, wid) < 0.3:
                    continue
                wx_norm = self.lm1.landmark[wid].x   # 0..1 в рамките на лявата половина
                wy = int(self.lm1.landmark[wid].y * h)

                if wx_norm < PUNCH_DEPTH:
                    continue   # китката не е достатъчно навред

                for tid in target_ids:
                    if visibility(self.lm2, tid) < 0.3:
                        continue
                    ty = int(self.lm2.landmark[tid].y * h)
                    tx_full = int(self.lm2.landmark[tid].x * half) + half  # full-frame x

                    if abs(wy - ty) < Y_TOLERANCE:
                        # Регистриран удар!
                        self.p2.take_damage()
                        self.p1.register_hit()
                        if self.snd_hit:
                            self.snd_hit.play()
                        self.effects.append(HitEffect(tx_full, ty, (255, 220, 50)))
                        return  # по един удар на кадър

        # ── P2 удря P1 ──
        if self.lm2 and self.lm1 and self.p1.can_hit():
            wrist_ids   = [L_WRIST, R_WRIST]
            target_ids  = [NOSE, L_EAR, R_EAR, L_SHLDR, R_SHLDR]

            for wid in wrist_ids:
                if visibility(self.lm2, wid) < 0.3:
                    continue
                wx_norm = self.lm2.landmark[wid].x   # 0..1 в рамките на дясната половина
                wy = int(self.lm2.landmark[wid].y * h)

                if wx_norm > (1.0 - PUNCH_DEPTH):
                    continue   # китката не е достатъчно навред

                for tid in target_ids:
                    if visibility(self.lm1, tid) < 0.3:
                        continue
                    ty = int(self.lm1.landmark[tid].y * h)
                    tx_full = int(self.lm1.landmark[tid].x * half)  # full-frame x

                    if abs(wy - ty) < Y_TOLERANCE:
                        self.p1.take_damage()
                        self.p2.register_hit()
                        if self.snd_hit:
                            self.snd_hit.play()
                        self.effects.append(HitEffect(tx_full, ty, (100, 200, 255)))
                        return

    # ═══════════════════════════════════════════════════════════════════════════
    # DRAW
    # ═══════════════════════════════════════════════════════════════════════════

    def _draw(self) -> None:
        # Жив фон от камерата
        if self.bg_surf:
            self.screen.blit(self.bg_surf, (0, 0))
        else:
            self.screen.fill(DARK)

        # Централна разделителна линия
        pygame.draw.line(self.screen, (200, 200, 200), (WIN_W // 2, 0), (WIN_W // 2, WIN_H), 2)

        # HUD е видим навсякъде освен в MENU
        if self.state != self.MENU:
            self._draw_hud()
            self._draw_effects()

        if self.state == self.MENU:
            self._draw_menu()
        elif self.state == self.COUNTDOWN:
            self._draw_countdown()
        elif self.state == self.GAME_OVER:
            self._draw_game_over()

        # FPS counter (дясно долу)
        fps_txt = self.f_tiny.render(f"FPS: {int(self.clock.get_fps())}", True, GRAY)
        self.screen.blit(fps_txt, (WIN_W - fps_txt.get_width() - 10, WIN_H - 28))

        pygame.display.flip()

    # ── HUD ────────────────────────────────────────────────────────────────────

    def _draw_hud(self) -> None:
        BAR_W, BAR_H = 340, 34
        M = 18   # margin

        # ── P1 HP bar (горе-ляво) ──
        ratio1    = self.p1.hp / MAX_HP
        col1      = WHITE if self.p1.flash_timer > 0 else hp_color(ratio1)
        bg1       = pygame.Rect(M, M, BAR_W, BAR_H)
        fill1     = pygame.Rect(M, M, int(BAR_W * ratio1), BAR_H)
        draw_rounded_rect(self.screen, DARK,  bg1)
        draw_rounded_rect(self.screen, col1, fill1)
        pygame.draw.rect(self.screen, WHITE, bg1, 2, border_radius=8)
        lbl1 = self.f_small.render(f"P1  {self.p1.hp}/{MAX_HP}", True, WHITE)
        self.screen.blit(lbl1, (M + 8, M + 5))
        hits1 = self.f_tiny.render(f"Hits: {self.p1.hits_landed}", True, self.p1.bar_color)
        self.screen.blit(hits1, (M, M + BAR_H + 6))

        # ── P2 HP bar (горе-дясно, запълва се от дясно на ляво) ──
        ratio2    = self.p2.hp / MAX_HP
        col2      = WHITE if self.p2.flash_timer > 0 else hp_color(ratio2)
        x2        = WIN_W - M - BAR_W
        bg2       = pygame.Rect(x2, M, BAR_W, BAR_H)
        fill2_w   = int(BAR_W * ratio2)
        fill2     = pygame.Rect(x2 + BAR_W - fill2_w, M, fill2_w, BAR_H)
        draw_rounded_rect(self.screen, DARK,  bg2)
        draw_rounded_rect(self.screen, col2, fill2)
        pygame.draw.rect(self.screen, WHITE, bg2, 2, border_radius=8)
        lbl2 = self.f_small.render(f"{self.p2.hp}/{MAX_HP}  P2", True, WHITE)
        self.screen.blit(lbl2, (x2 + BAR_W - lbl2.get_width() - 8, M + 5))
        hits2 = self.f_tiny.render(f"Hits: {self.p2.hits_landed}", True, self.p2.bar_color)
        self.screen.blit(hits2, (WIN_W - M - hits2.get_width(), M + BAR_H + 6))

        # ── Таймер (горе-средата) ──
        secs_left = max(0, int(self.round_time))
        t_str  = f"{secs_left // 60}:{secs_left % 60:02d}"
        t_col  = RED if secs_left <= 10 else WHITE
        t_surf = self.f_med.render(t_str, True, t_col)
        tw, th = t_surf.get_size()
        cx     = WIN_W // 2 - tw // 2
        # фон-капсула
        cap = pygame.Surface((tw + 22, th + 10), pygame.SRCALPHA)
        cap.fill((0, 0, 0, 160))
        self.screen.blit(cap, (cx - 11, M - 5))
        self.screen.blit(t_surf, (cx, M))

    # ── Ефекти ─────────────────────────────────────────────────────────────────

    def _draw_effects(self) -> None:
        for e in self.effects:
            e.draw(self.screen)

    # ── Menu ───────────────────────────────────────────────────────────────────

    def _draw_menu(self) -> None:
        ov = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
        ov.fill((0, 0, 0, 155))
        self.screen.blit(ov, (0, 0))

        cy = WIN_H // 2
        lines = [
            (self.f_big,   "🥊  AR  BOXING",             YELLOW, cy - 130),
            (self.f_small, "Застанете на противоположни страни пред камерата", WHITE, cy - 50),
            (self.f_small, "Изпъвайте ръка към центъра, за да удряте!", WHITE, cy),
            (self.f_med,   "SPACE  →  Старт",             CYAN,  cy + 80),
            (self.f_tiny,  "ESC = Изход",                 GRAY,  WIN_H - 38),
        ]
        for font, text, color, y in lines:
            surf = font.render(text, True, color)
            self.screen.blit(surf, surf.get_rect(center=(WIN_W // 2, y)))

        # Имена на играчите
        p1_lbl = self.f_med.render("← Играч 1", True, self.p1.bar_color)
        p2_lbl = self.f_med.render("Играч 2 →", True, self.p2.bar_color)
        self.screen.blit(p1_lbl, (30, cy + 160))
        self.screen.blit(p2_lbl, (WIN_W - p2_lbl.get_width() - 30, cy + 160))

    # ── Countdown ──────────────────────────────────────────────────────────────

    def _draw_countdown(self) -> None:
        ov = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
        ov.fill((0, 0, 0, 100))
        self.screen.blit(ov, (0, 0))

        num = self.f_huge.render(str(self.countdown), True, YELLOW)
        self.screen.blit(num, num.get_rect(center=(WIN_W // 2, WIN_H // 2)))
        rdy = self.f_med.render("Гответе се…", True, WHITE)
        self.screen.blit(rdy, rdy.get_rect(center=(WIN_W // 2, WIN_H // 2 + 90)))

    # ── Game Over ──────────────────────────────────────────────────────────────

    def _draw_game_over(self) -> None:
        ov = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
        ov.fill((0, 0, 0, 175))
        self.screen.blit(ov, (0, 0))

        cy = WIN_H // 2
        win_surf = self.f_big.render(self.winner_msg, True, YELLOW)
        self.screen.blit(win_surf, win_surf.get_rect(center=(WIN_W // 2, cy - 100)))

        stat1 = self.f_small.render(
            f"Играч 1:  {self.p1.hp} HP  │  {self.p1.hits_landed} удара", True, self.p1.bar_color)
        stat2 = self.f_small.render(
            f"Играч 2:  {self.p2.hp} HP  │  {self.p2.hits_landed} удара", True, self.p2.bar_color)
        rematch = self.f_med.render("SPACE / R  →  Реванш", True, CYAN)

        self.screen.blit(stat1,   stat1.get_rect(center=(WIN_W // 2, cy)))
        self.screen.blit(stat2,   stat2.get_rect(center=(WIN_W // 2, cy + 44)))
        self.screen.blit(rematch, rematch.get_rect(center=(WIN_W // 2, cy + 130)))


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    game = BoxingGame()
    try:
        game.run()
    except KeyboardInterrupt:
        game._quit()