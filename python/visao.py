"""Leitor de Expressões: versão Python (desktop).

Mesma ideia do site, rodando com OpenCV + MediaPipe no seu computador:
- rosto: 478 pontos, expressão (alegre/triste/surpreso/bravo/neutro), direção do olhar, piscadas
- mãos: 21 pontos por mão e gestos
- objetos: objetos comuns ao vivo + identificação de QUALQUER objeto pelo Gemini
- voz em português, gravação de vídeo e foto

Uso:
    python visao.py                 # webcam padrão
    python visao.py --camera 1      # outra webcam
    python visao.py --image foto.png  # testa com uma imagem no lugar da câmera
    python visao.py --no-ai         # sem Gemini

Teclas: Q/Esc sair · C recalibrar · H mãos · V voz · R gravar · F foto
        I identificar objetos · Espaço analisar cena · A identificação automática

Arquitetura (um arquivo, em seções):
    utilidades    load_env, ensure_models, clamp, Stable (anti-tremido)
    voz           Voice: fila + thread com pyttsx3
    Gemini        prompts curtos, JSON Schema e a classe Gemini (REST, com troca de modelo)
    texto         Text: desenha textos com acento via Pillow (o OpenCV não tem acentos)
    aplicativo    App: detectores, análise do rosto/mãos, IA, desenho, painel e laço principal

Diferença para o site: aqui o quadro é espelhado ANTES de ir aos detectores
(cv2.flip), então "nariz para a esquerda da imagem" já é a esquerda da pessoa.
"""

from __future__ import annotations

import os

os.environ.setdefault("GLOG_minloglevel", "2")  # menos mensagens técnicas do MediaPipe no terminal
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import base64
import json
import math
import queue
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "gravacoes"
MODEL_URLS = {
    "face": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "hand": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "object": "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite",
}

# Ajustes finos (mesmos do site). Limiares de direção são relativos à pose calibrada.
CFG = {
    "yaw": 0.07,  # giro da cabeça (fração da largura do rosto) para esquerda/direita
    "pitch": 0.045,  # elevação (fração da altura do rosto) para cima/baixo
    "eye_x": 0.08,  # deslocamento da íris dentro do olho
    "eye_up": 0.25,  # blendshape eyeLookUp acima do neutro
    "eye_down": 0.3,  # blendshape eyeLookDown acima do neutro
    "blink": 0.5,  # eyeBlink acima disso = olho fechado
    "emotion_min": 0.3,  # pontuação mínima para sair do "neutro"
    "stable_s": 0.45,  # tempo que um novo valor precisa se manter para ser anunciado
    "calib_frames": 45,  # quadros usados para medir o rosto neutro
    "object_every": 3,  # detector de objetos roda 1 a cada N quadros
    "object_min_score": 0.45,  # confiança mínima do detector de objetos
    "still_motion": 4.0,  # movimento médio (0–255) abaixo disso = imagem parada
    "still_s": 0.6,  # tempo parado antes de identificar sozinho
    "scene_change": 9.0,  # diferença mínima para a última imagem analisada
    "auto_cooldown_s": 10.0,  # intervalo mínimo entre identificações automáticas
    "auto_per_minute": 4,  # máximo de identificações automáticas por minuto (economia de tokens)
    "ai_box_s": 9.0,  # tempo que as caixas da IA ficam na tela
    "panel_w": 380,  # largura do painel lateral, em pixels
}

# Paleta (BGR para OpenCV).
NIGHT = (28, 21, 15)
PANEL = (38, 29, 21)
RULE = (60, 48, 37)
TEXT = (240, 234, 228)
MUTED = (164, 148, 132)
OPTIC = (255, 207, 140)
SIGNAL = (77, 77, 255)

# chave -> (rótulo, frase falada, cor BGR)
EMOTIONS = {
    "alegre": ("Alegre", "Você parece alegre!", (81, 196, 245)),
    "triste": ("Triste", "Você parece triste.", (255, 168, 106)),
    "surpreso": ("Surpreso", "Uau, você parece surpreso!", (255, 155, 199)),
    "bravo": ("Bravo", "Opa, você parece bravo.", (114, 123, 255)),
    "neutro": ("Neutro", "Expressão neutra.", MUTED),
}
DIRS = {
    "centro": ("Frente", "Você está olhando para a frente."),
    "esquerda": ("Esquerda", "Você está olhando para a esquerda."),
    "direita": ("Direita", "Você está olhando para a direita."),
    "cima": ("Cima", "Você está olhando para cima."),
    "baixo": ("Baixo", "Você está olhando para baixo."),
}
GESTURE_SPEECH = {
    "Mão aberta": "Mão aberta.",
    "Punho": "Punho fechado.",
    "Paz": "Paz e amor!",
    "Joinha": "Joinha!",
    "Apontando": "Apontando.",
    "Rock": "Rock and roll!",
    "Hang loose": "Hang loose!",
}
# Categorias do detector (COCO) em português; as que faltam aparecem em inglês.
OBJETOS_PT = {
    "bicycle": "bicicleta", "car": "carro", "motorcycle": "moto", "bus": "ônibus", "truck": "caminhão",
    "bird": "pássaro", "cat": "gato", "dog": "cachorro", "backpack": "mochila", "umbrella": "guarda-chuva",
    "handbag": "bolsa", "tie": "gravata", "suitcase": "mala", "sports ball": "bola", "bottle": "garrafa",
    "wine glass": "taça", "cup": "copo", "fork": "garfo", "knife": "faca", "spoon": "colher", "bowl": "tigela",
    "banana": "banana", "apple": "maçã", "orange": "laranja", "chair": "cadeira", "couch": "sofá",
    "potted plant": "planta", "bed": "cama", "dining table": "mesa", "tv": "tela", "laptop": "notebook",
    "mouse": "mouse", "remote": "controle remoto", "keyboard": "teclado", "cell phone": "celular",
    "book": "livro", "clock": "relógio", "vase": "vaso", "scissors": "tesoura", "teddy bear": "ursinho",
    "hair drier": "secador", "toothbrush": "escova de dentes", "cake": "bolo", "pizza": "pizza",
}

# ---------------------------------------------------------------- utilidades


def load_env() -> None:
    """Lê GEMINI_API_KEY de python/.env ou do .env do projeto, sem sobrescrever o ambiente."""
    for path in (ROOT / ".env", ROOT.parent / ".env"):
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip())


def ensure_models() -> dict[str, Path]:
    """Baixa os modelos do MediaPipe para python/models/ na primeira execução e devolve os caminhos."""
    MODELS_DIR.mkdir(exist_ok=True)
    paths = {}
    for name, url in MODEL_URLS.items():
        path = MODELS_DIR / url.rsplit("/", 1)[-1]
        if not path.exists():
            print(f"Baixando modelo {name}…")
            urllib.request.urlretrieve(url, path)
        paths[name] = path
    return paths


def clamp(v: float, lo: float, hi: float) -> float:
    """Limita v ao intervalo [lo, hi]."""
    return max(lo, min(hi, v))


class Stable:
    """Só troca de valor depois que o novo valor se mantém por um tempo (evita 'pisca-pisca')."""

    def __init__(self, value: str):
        self.value = value
        self.candidate: str | None = None
        self.since = 0.0

    def update(self, value: str, now: float) -> bool:
        """Recebe a leitura do quadro; devolve True só no instante em que o valor oficial muda."""
        if value == self.value:
            self.candidate = None
            return False
        if value != self.candidate:
            self.candidate, self.since = value, now
            return False
        if now - self.since >= CFG["stable_s"]:
            self.value, self.candidate = value, None
            return True
        return False


# ---------------------------------------------------------------- voz


class Voice:
    """Fala em português numa thread própria (o pyttsx3 bloqueia enquanto fala)."""

    def __init__(self):
        self.enabled = True
        self.last = 0.0
        self.q: queue.Queue[str] = queue.Queue(maxsize=2)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            import pyttsx3

            engine = pyttsx3.init()
            for v in engine.getProperty("voices"):
                if "pt" in str(getattr(v, "languages", "")).lower() or "portug" in v.name.lower() or "brazil" in v.name.lower():
                    engine.setProperty("voice", v.id)
                    break
            engine.setProperty("rate", 190)
        except Exception as error:  # sem voz no sistema: segue sem falar
            print("Voz indisponível:", error)
            return
        while True:
            text = self.q.get()
            engine.say(text)
            engine.runAndWait()

    def say(self, text: str, priority: bool = False):
        """Enfileira uma fala. Falas comuns respeitam 1,2 s de intervalo; `priority` (IA) limpa a fila."""
        now = time.monotonic()
        if not self.enabled or not text or (not priority and now - self.last < 1.2):
            return
        self.last = now
        if priority:
            while not self.q.empty():
                self.q.get_nowait()
        try:
            self.q.put_nowait(text)
        except queue.Full:
            pass


# ---------------------------------------------------------------- Gemini

# Instruções curtas de propósito: são cobradas (em tokens) a cada chamada.
OBJECTS_SPEC = """"objetos": todos os objetos visíveis, inclusive do fundo, sem a pessoa nem partes do corpo;
do mais destacado ao menos, no máximo 8. "nome": curto e específico (ex.: "caixa de papelão").
"detalhe": até 5 palavras. "caixa": retângulo aproximado, 0 a 1000, origem no topo à esquerda."""

RULES = """Não identifique a pessoa nem infira atributos sensíveis. "fala": português do Brasil, falando
com a pessoa ("você"), texto corrido sem markdown (será lido em voz alta)."""

PROMPTS = {
    "objeto": (
        f"""Webcam espelhada; a pessoa pode estar mostrando um objeto.
{OBJECTS_SPEC}
"fala": 1 frase curta dizendo o que é o objeto mostrado e para que serve; se nada for mostrado, cite os
principais objetos.
{RULES}""",
        "Que objetos estou mostrando?",
    ),
    "cena": (
        f"""Webcam espelhada (esquerda da imagem = esquerda da pessoa), com leituras de um detector facial.
{OBJECTS_SPEC}
"fala": até 2 frases curtas sobre expressão, direção do olhar e algo do ambiente.
{RULES}""",
        "O que você vê?",
    ),
}

# Formato exigido da resposta: o Gemini devolve JSON que segue este esquema.
SCHEMA = {
    "type": "object",
    "properties": {
        "fala": {"type": "string"},
        "objetos": {
            "type": "array",
            "maxItems": 8,
            "items": {
                "type": "object",
                "properties": {
                    "nome": {"type": "string"},
                    "detalhe": {"type": "string"},
                    "caixa": {
                        "type": "object",
                        "properties": {k: {"type": "integer"} for k in ("x0", "y0", "x1", "y1")},
                        "required": ["x0", "y0", "x1", "y1"],
                        "additionalProperties": False,
                    },
                },
                "required": ["nome", "detalhe", "caixa"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["fala", "objetos"],
    "additionalProperties": False,
}


class Gemini:
    """Cliente mínimo da API REST do Gemini (urllib, sem dependências extras).

    Configuração por variáveis de ambiente (todas opcionais, exceto a chave):
        GEMINI_API_KEY, GEMINI_MODEL (lista separada por vírgula), GEMINI_THINKING,
        GEMINI_MAX_OUTPUT_TOKENS, GEMINI_MEDIA_RESOLUTION
    """

    def __init__(self):
        self.key = os.environ.get("GEMINI_API_KEY", "")
        self.models = [m.strip() for m in os.environ.get(
            "GEMINI_MODEL", "gemini-3.5-flash-lite,gemini-3.6-flash,gemini-3.8-flash").split(",") if m.strip()]
        # Economia de tokens: raciocínio mínimo, resposta curta, imagem média e foto pequena.
        self.thinking = os.environ.get("GEMINI_THINKING", "MINIMAL")
        self.max_output = int(os.environ.get("GEMINI_MAX_OUTPUT_TOKENS", "600"))
        self.media_resolution = os.environ.get("GEMINI_MEDIA_RESOLUTION", "MEDIA_RESOLUTION_MEDIUM")

    def analyze(self, frame_bgr: np.ndarray, mode: str, context: str) -> dict:
        """Envia o quadro (reduzido a 640 px, JPEG 80) e devolve {"fala", "objetos"} já saneado.

        mode: "objeto" (o que estou mostrando) ou "cena" (descrição geral).
        context: leituras locais em texto, ex.: "emoção: alegre; olhando para: esquerda".
        Tenta os modelos em ordem quando um está ocupado, lento ou indisponível.
        """
        if not self.key:
            raise RuntimeError("Defina GEMINI_API_KEY no arquivo .env")
        h, w = frame_bgr.shape[:2]
        k = min(1.0, 640 / w)
        small = cv2.resize(frame_bgr, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else frame_bgr
        ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise RuntimeError("Falha ao codificar a imagem")
        system, question = PROMPTS[mode]
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{
                "role": "user",
                "parts": [
                    {"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(jpg.tobytes()).decode()}},
                    {"text": f"Leituras do detector local (podem ter erro): {context}.\n\n{question}"},
                ],
            }],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": SCHEMA,
                "maxOutputTokens": self.max_output,
                "thinkingConfig": {"thinkingLevel": self.thinking},
                "mediaResolution": self.media_resolution,
            },
        }
        last_error: Exception | None = None
        for model in self.models:  # se um modelo estiver ocupado, tenta o próximo
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            req = urllib.request.Request(
                url, data=json.dumps(body).encode(), method="POST",
                headers={"Content-Type": "application/json", "x-goog-api-key": self.key},
            )
            try:
                with urllib.request.urlopen(req, timeout=12) as res:
                    data = json.load(res)
            except urllib.error.HTTPError as error:
                last_error = RuntimeError(f"{model}: HTTP {error.code}")
                if error.code in (404, 429, 500, 503):
                    continue
                raise last_error from error
            except (urllib.error.URLError, TimeoutError) as error:
                last_error = RuntimeError(f"{model}: {error}")
                continue
            cand = (data.get("candidates") or [{}])[0]
            if data.get("promptFeedback", {}).get("blockReason") or "SAFETY" in str(cand.get("finishReason", "")):
                return {"fala": "A IA preferiu não comentar esta imagem.", "objetos": []}
            text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []) if not p.get("thought"))
            return self._clean(json.loads(text))
        raise last_error or RuntimeError("Nenhum modelo respondeu")

    @staticmethod
    def _clean(result: dict) -> dict:
        """Textos curtos, no máximo 8 objetos e caixas (x0, y0, x1, y1) válidas em 0–1000."""
        objetos = []
        for o in (result.get("objetos") or [])[:8]:
            c = o.get("caixa") or {}
            x0, x1 = sorted((int(clamp(c.get("x0", 0), 0, 1000)), int(clamp(c.get("x1", 0), 0, 1000))))
            y0, y1 = sorted((int(clamp(c.get("y0", 0), 0, 1000)), int(clamp(c.get("y1", 0), 0, 1000))))
            if o.get("nome"):
                objetos.append({"nome": str(o["nome"])[:60], "detalhe": str(o.get("detalhe", ""))[:80],
                                "caixa": (x0, y0, x1, y1)})
        return {"fala": str(result.get("fala", ""))[:600], "objetos": objetos}


# ---------------------------------------------------------------- texto (Pillow, com acentos)


class Text:
    """Junta os textos do quadro e desenha todos de uma vez com o Pillow (o OpenCV não tem acentos)."""

    _fonts: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}

    def __init__(self):
        self.items: list[tuple] = []

    @classmethod
    def font(cls, size: int, bold: bool = False):
        """Fonte em cache: Segoe UI no Windows, com recuo para Arial/DejaVu/padrão."""
        key = (size, bold)
        if key not in cls._fonts:
            names = ["seguisb.ttf", "segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else \
                    ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
            for name in names:
                try:
                    cls._fonts[key] = ImageFont.truetype(name, size)
                    break
                except OSError:
                    continue
            else:
                cls._fonts[key] = ImageFont.load_default(size)
        return cls._fonts[key]

    def add(self, xy, text, size=15, color=TEXT, bold=False, plate=False, anchor="la"):
        """Agenda um texto. color em BGR; plate = fundo escuro; anchor no padrão do Pillow (ex.: "mm")."""
        self.items.append((xy, str(text), size, color, bold, plate, anchor))

    def width(self, text, size=15, bold=False) -> int:
        return int(self.font(size, bold).getlength(str(text)))

    def render(self, canvas: np.ndarray) -> np.ndarray:
        """Desenha todos os textos agendados sobre o quadro BGR e devolve o resultado."""
        img =Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).convert("RGBA")
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for (x, y), text, size, color, bold, plate, anchor in self.items:
            f = self.font(size, bold)
            rgb = (color[2], color[1], color[0], 255)
            if plate:
                l, t, r, b = draw.textbbox((x, y), text, font=f, anchor=anchor)
                draw.rounded_rectangle((l - 8, t - 6, r + 8, b + 6), radius=4, fill=(8, 13, 19, 165))
            draw.text((x, y), text, font=f, fill=rgb, anchor=anchor)
        out = Image.alpha_composite(img, overlay).convert("RGB")
        return cv2.cvtColor(np.asarray(out), cv2.COLOR_RGB2BGR)


def wrap(text: str, max_w: int, size: int, measure) -> list[str]:
    """Quebra o texto em linhas de até max_w pixels; measure(texto, tamanho) mede a largura."""
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if measure(trial, size) <= max_w:
            line = trial
        else:
            if line:
                lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


# ---------------------------------------------------------------- aplicativo


class App:
    """A janela inteira: detectores do MediaPipe (CPU), estado das leituras, IA, desenho e teclado.

    Fluxo de cada quadro em run():
        câmera → espelho → detectores → analyze_face / gesture_of → watch_for_objects → compose → imshow
    A IA roda numa thread; self.lock protege o texto e os objetos que ela devolve.
    """

    def __init__(self, args):
        self.args = args
        paths = ensure_models()
        delegate = BaseOptions.Delegate.CPU
        mode = vision.RunningMode.VIDEO
        self.face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(paths["face"]), delegate=delegate),
            running_mode=mode, num_faces=3, output_face_blendshapes=True, output_facial_transformation_matrixes=True))
        self.hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(paths["hand"]), delegate=delegate),
            running_mode=mode, num_hands=2))
        self.obj = vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(paths["object"]), delegate=delegate),
            running_mode=mode, max_results=8, score_threshold=CFG["object_min_score"]))
        self.hand_conn = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]

        self.voice = Voice()
        self.gemini = None if args.no_ai else Gemini()
        self.lock = threading.Lock()

        self.show_hands = True
        self.auto_objects = self.gemini is not None
        self.calib = {"yaw": 0.5, "pitch": 0.57, "eye_x": 0.5, "bs": {}, "ang": (0.0, 0.0)}
        self.calib_samples: list = []
        self.calibrated = False
        self.calib_shown = 0.0
        self.emo = {k: 0.0 for k in ("alegre", "triste", "surpreso", "bravo")}
        self.emotion, self.direction, self.gesture = Stable("neutro"), Stable("centro"), Stable("—")
        self.blinks, self.eyes_closed, self.closed_since, self.sleep_warned = 0, False, 0.0, False
        self.att_center = self.att_total = 0.0
        self.gaze = [0.0, 0.0]
        self.objects: list = []
        self.hands: list = []
        self.reading: dict | None = None
        self.faces_n = 0
        self.ai_busy, self.last_ai, self.ai_text, self.ai_objects, self.ai_at = False, -1e9, "", [], -1e9
        self.thumb = self.analyzed_thumb = None
        self.auto_calls: list[float] = []
        self.still_since = time.monotonic()
        self.writer = None
        self.rec_started = 0.0
        self.log: list[str] = []
        self.fps, self.latency = 0.0, 0.0
        self.started = time.monotonic()
        self.last_ts = 0

    # ---------------- registro e fala

    def event(self, text: str, speech: str | None = None, priority=False):
        """Registra um acontecimento no terminal (com horário) e, se houver, fala `speech`."""
        line = f"{datetime.now():%H:%M:%S}  {text}"
        print(line)
        self.log.insert(0, line)
        del self.log[8:]
        if speech:
            self.voice.say(speech, priority)

    # ---------------- rosto

    def analyze_face(self, res, now, dt, w, h):
        """Interpreta o primeiro rosto: direção da cabeça e dos olhos, piscadas e expressão.

        Medidas usadas (índices dos 478 pontos do Face Landmarker):
            yaw   = nariz (1) entre as bochechas (234, 454)
            pitch = nariz entre a testa (10) e o queixo (152)
            eye_x = íris (468, 473) entre os cantos dos olhos (33/133, 362/263)
            roll  = ângulo da linha entre os olhos (33 → 263)
        Enquanto não está calibrado, junta amostras do rosto neutro; depois tudo é medido
        em relação a essa média. Anuncia (log + voz) só mudanças estáveis.
        """
        lm = res.face_landmarks[0]
        bs = {c.category_name: c.score for c in (res.face_blendshapes[0] if res.face_blendshapes else [])}
        nose, a, b = lm[1], lm[234], lm[454]
        min_x, max_x = min(a.x, b.x), max(a.x, b.x)
        yaw = (nose.x - min_x) / ((max_x - min_x) or 1e-6)
        pitch = (nose.y - lm[10].y) / ((lm[152].y - lm[10].y) or 1e-6)

        def ratio(i, c1, c2):
            lo, hi = min(lm[c1].x, lm[c2].x), max(lm[c1].x, lm[c2].x)
            return (lm[i].x - lo) / ((hi - lo) or 1e-6)

        eye_x = (ratio(468, 33, 133) + ratio(473, 362, 263)) / 2 if len(lm) > 477 else 0.5
        roll = math.degrees(math.atan2((lm[263].y - lm[33].y) * h, (lm[263].x - lm[33].x) * w))
        ang = None
        if res.facial_transformation_matrixes:
            m = np.asarray(res.facial_transformation_matrixes[0])
            ang = (math.degrees(math.atan2(-m[2, 0], math.hypot(m[0, 0], m[1, 0]))),
                   math.degrees(math.atan2(m[2, 1], m[2, 2])))

        if not self.calibrated:
            self.calib_samples.append((yaw, pitch, eye_x, bs, ang or (0.0, 0.0)))
            if len(self.calib_samples) >= CFG["calib_frames"]:
                s = self.calib_samples
                mean = lambda i: sum(x[i] for x in s) / len(s)
                self.calib = {
                    "yaw": mean(0), "pitch": mean(1), "eye_x": mean(2),
                    "bs": {k: sum(x[3].get(k, 0) for x in s) / len(s) for k in s[0][3]},
                    "ang": (sum(x[4][0] for x in s) / len(s), sum(x[4][1] for x in s) / len(s)),
                }
                self.calibrated = True
                self.att_center = self.att_total = 0.0
                self.event("Calibração concluída", "Pronto! Calibrado.")
        c = self.calib

        # A imagem está espelhada: nariz indo para a ESQUERDA da imagem = pessoa virou para a esquerda dela.
        d_yaw, d_pitch = yaw - c["yaw"], pitch - c["pitch"]
        head = "centro"
        if abs(d_yaw) / CFG["yaw"] >= abs(d_pitch) / CFG["pitch"]:
            head = "esquerda" if d_yaw < -CFG["yaw"] else "direita" if d_yaw > CFG["yaw"] else "centro"
        else:
            head = "baixo" if d_pitch > CFG["pitch"] else "cima" if d_pitch < -CFG["pitch"] else "centro"

        d = lambda name: max(0.0, bs.get(name, 0) - c["bs"].get(name, 0))
        avg = lambda x, y: (d(x) + d(y)) / 2
        blink = (bs.get("eyeBlinkLeft", 0) + bs.get("eyeBlinkRight", 0)) / 2
        closed = blink > CFG["blink"]
        d_eye = eye_x - c["eye_x"]
        if closed:
            eyes = "fechados"
        elif avg("eyeLookDownLeft", "eyeLookDownRight") > CFG["eye_down"]:
            eyes = "baixo"
        elif avg("eyeLookUpLeft", "eyeLookUpRight") > CFG["eye_up"]:
            eyes = "cima"
        elif d_eye < -CFG["eye_x"]:
            eyes = "esquerda"
        elif d_eye > CFG["eye_x"]:
            eyes = "direita"
        else:
            eyes = "centro"
        direction = head if head != "centro" else eyes if eyes in DIRS else "centro"

        gx = clamp(d_yaw / (CFG["yaw"] * 3) + d_eye / (CFG["eye_x"] * 4), -1, 1)
        gy = clamp(d_pitch / (CFG["pitch"] * 3), -1, 1)
        self.gaze = [self.gaze[0] * 0.75 + gx * 0.25, self.gaze[1] * 0.75 + gy * 0.25]

        if closed and not self.eyes_closed:
            self.closed_since = now
        if not closed and self.eyes_closed:
            self.blinks += 1
            self.sleep_warned = False
        self.eyes_closed = closed
        closed_for = now - self.closed_since if closed else 0.0

        # Expressão: soma ponderada de blendshapes acima do neutro, menos o sorriso
        # (que contradiz as outras), suavizada por média móvel.
        smile = avg("mouthSmileLeft", "mouthSmileRight")
        raw = {
            "alegre": smile * 1.4,
            "triste": avg("mouthFrownLeft", "mouthFrownRight") * 2.2 + d("browInnerUp") * 0.7 + d("mouthShrugLower") * 0.4 - smile,
            "surpreso": d("jawOpen") * 0.8 + avg("eyeWideLeft", "eyeWideRight") * 0.7 + avg("browOuterUpLeft", "browOuterUpRight") * 0.6 - smile * 0.5,
            "bravo": avg("browDownLeft", "browDownRight") * 1.3 + avg("mouthPressLeft", "mouthPressRight") * 0.5 + d("noseSneerLeft") * 0.4 - smile,
        }
        for k, v in raw.items():
            self.emo[k] = self.emo[k] * 0.7 + clamp(v, 0, 1) * 0.3
        top, score = max(self.emo.items(), key=lambda kv: kv[1])
        emotion = top if score >= CFG["emotion_min"] else "neutro"

        self.att_total += dt
        if direction == "centro":
            self.att_center += dt

        if self.calibrated:
            if self.emotion.update(emotion, now):
                self.event(f"Expressão: {EMOTIONS[emotion][0].lower()}",
                           EMOTIONS[emotion][1] if emotion != "neutro" else None)
            if self.direction.update(direction, now):
                self.event(f"Olhar: {DIRS[direction][0].lower()}", DIRS[direction][1])
            if closed_for > 1.5 and not self.sleep_warned:
                self.sleep_warned = True
                self.event("Olhos fechados por mais de 1,5 s", "Ei, seus olhos estão fechados!")

        rel = (abs(ang[0] - c["ang"][0]), abs(ang[1] - c["ang"][1])) if ang else None
        return {
            "lm": lm, "head": head, "eyes": eyes, "d_yaw": d_yaw, "d_pitch": d_pitch, "rel": rel, "roll": roll,
            "emotion": self.emotion.value, "direction": self.direction.value, "closed_for": closed_for,
            "mouth_open": bs.get("jawOpen", 0) > 0.35,
        }

    def start_calibration(self):
        """Tecla C: descarta a calibração e volta a medir o rosto neutro (com a animação)."""
        self.calib_samples, self.calibrated = [], False
        self.calib_shown = 0.0
        self.emo = {k: 0.0 for k in self.emo}
        self.event("Recalibrando", "Calibrando. Olhe para a câmera com o rosto neutro.")

    # ---------------- mãos

    @staticmethod
    def gesture_of(lm, w, h) -> str:
        """Gesto por regras: dedo "levantado" = ponta mais longe do pulso (0) que a articulação do meio.
        O polegar compara com a base do mindinho (17). A combinação dos 5 dedos dá o nome do gesto."""
        dist = lambda i, j: math.hypot((lm[i].x - lm[j].x) * w, (lm[i].y - lm[j].y) * h)
        size = dist(0, 9) or 1
        up = [
            dist(4, 17) > dist(3, 17) * 1.05 and dist(4, 5) > size * 0.45,
            dist(0, 8) > dist(0, 6) * 1.12,
            dist(0, 12) > dist(0, 10) * 1.12,
            dist(0, 16) > dist(0, 14) * 1.12,
            dist(0, 20) > dist(0, 18) * 1.12,
        ]
        n = sum(up)
        if n == 5:
            return "Mão aberta"
        if n == 0:
            return "Punho"
        patterns = {
            (False, True, True, False, False): "Paz",
            (False, True, False, False, False): "Apontando",
            (False, True, False, False, True): "Rock",
            (True, False, False, False, True): "Hang loose",
        }
        if tuple(up) == (True, False, False, False, False) and lm[4].y < lm[3].y and lm[4].y < lm[5].y:
            return "Joinha"
        return patterns.get(tuple(up), f"{n} {'dedo' if n == 1 else 'dedos'}")

    # ---------------- IA

    def thumb_of(self, frame):
        """Miniatura 48×27 em tons de cinza: barata para medir movimento e mudança de cena."""
        return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (48, 27), interpolation=cv2.INTER_AREA).astype(np.int16)

    def watch_for_objects(self, frame, now):
        """Identificação automática: dispara a IA quando a imagem fica parada e mudou desde a última
        análise. Travas de economia: intervalo mínimo, teto por minuto e uma chamada por vez."""
        t = self.thumb_of(frame)
        if self.thumb is not None and np.abs(t - self.thumb).mean() > CFG["still_motion"]:
            self.still_since = now
        self.thumb = t
        if not self.auto_objects or self.ai_busy or now - self.still_since < CFG["still_s"]:
            return
        if now - self.last_ai < CFG["auto_cooldown_s"]:
            return
        if self.analyzed_thumb is not None and np.abs(t - self.analyzed_thumb).mean() < CFG["scene_change"]:
            return
        self.auto_calls = [at for at in self.auto_calls if now - at < 60]
        if len(self.auto_calls) >= CFG["auto_per_minute"]:
            return
        self.auto_calls.append(now)
        self.ask_ai(frame, "objeto", auto=True)

    def ask_ai(self, frame, mode, auto=False):
        """Envia uma cópia do quadro ao Gemini numa thread, sem travar o vídeo.
        O resultado aparece no painel, na tela (caixas) e é falado."""
        if self.gemini is None:
            self.event("IA desligada (rode sem --no-ai e com GEMINI_API_KEY)")
            return
        if self.ai_busy:
            return
        self.ai_busy, self.last_ai, self.analyzed_thumb = True, time.monotonic(), self.thumb
        self.ai_text = "Identificando objetos…" if mode == "objeto" else "Analisando a cena…"
        r = self.reading
        context = "; ".join(filter(None, [
            r and f"emoção: {r['emotion']}", r and f"olhando para: {r['direction']}",
            self.hands and f"gesto: {self.hands[0][1]}",
            self.objects and "objetos: " + ", ".join(OBJETOS_PT.get(o[0], o[0]) for o in self.objects[:4]),
        ])) or "indisponível"
        snapshot = frame.copy()

        def work():
            try:
                result = self.gemini.analyze(snapshot, mode, context)
                with self.lock:
                    self.ai_text = result["fala"] or "A IA não retornou descrição."
                    self.ai_objects, self.ai_at = result["objetos"], time.monotonic()
                names = ", ".join(o["nome"] for o in result["objetos"]) or "nenhum objeto em destaque"
                self.event(f"IA identificou: {names}", result["fala"], priority=True)
            except Exception as error:
                with self.lock:
                    self.ai_text = f"Falha na análise: {error}"
                    self.last_ai = time.monotonic() + 15  # espera mais antes de tentar sozinho
                self.event(f"Falha na análise: {error}")
            finally:
                self.ai_busy = False

        threading.Thread(target=work, daemon=True).start()

    # ---------------- desenho

    def draw_hand(self, frame, lm, w, h):
        """Esqueleto da mão: linhas brancas finas e pontos vermelhos."""
        pts = [(int(p.x * w), int(p.y * h)) for p in lm]
        for a, b in self.hand_conn:
            cv2.line(frame, pts[a], pts[b], (235, 235, 235), 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(frame, p, 5, (77, 77, 255), -1, cv2.LINE_AA)

    def draw_calibration(self, frame, cx, cy, R, now, txt: "Text"):
        """Animação de calibração: anel de progresso, marcações, arcos girando e linha de varredura.

        As partes que brilham são desenhadas numa camada separada (glow), desfocada e somada ao
        quadro: é assim que se imita o shadowBlur do canvas do navegador no OpenCV.
        """
        target = len(self.calib_samples) / CFG["calib_frames"]
        self.calib_shown += (target - self.calib_shown) * 0.25  # progresso suave
        p = min(1.0, self.calib_shown)
        glow = np.zeros_like(frame)
        dim = (110, 80, 50)

        cv2.circle(frame, (cx, cy), R, dim, 1, cv2.LINE_AA)  # anel de base
        for i in range(72):  # marcações que acendem com o progresso
            a = math.radians(-90 + i * 5)
            r1, r2 = R + 8, R + (18 if i % 6 == 0 else 13)
            color = OPTIC if i / 72 <= p else dim
            cv2.line(frame, (int(cx + math.cos(a) * r1), int(cy + math.sin(a) * r1)),
                     (int(cx + math.cos(a) * r2), int(cy + math.sin(a) * r2)), color, 1, cv2.LINE_AA)

        end = -90 + p * 360  # arco de progresso (com brilho) e ponto na ponta
        cv2.ellipse(glow, (cx, cy), (R, R), 0, -90, end, OPTIC, 4, cv2.LINE_AA)
        ea = math.radians(end)
        cv2.circle(glow, (int(cx + math.cos(ea) * R), int(cy + math.sin(ea) * R)), 5, (255, 246, 234), -1, cv2.LINE_AA)

        for radius, speed, length in ((R + 28, 0.9, 32), (R - 12, -1.3, 20)):  # arcos girando
            for k in range(3):
                a0 = math.degrees(now * speed) + k * 120
                cv2.ellipse(glow, (cx, cy), (radius, radius), 0, a0, a0 + length, (200, 160, 110), 1, cv2.LINE_AA)

        sy = int(cy + math.sin(now * 2.2) * (R - 10))  # linha de varredura dentro do anel
        half = int(math.sqrt(max(0, (R - 4) ** 2 - (sy - cy) ** 2)))
        cv2.line(glow, (cx - half, sy), (cx + half, sy), (255, 235, 200), 1, cv2.LINE_AA)

        blur = cv2.GaussianBlur(glow, (0, 0), 6)
        cv2.addWeighted(frame, 1.0, blur, 1.2, 0, dst=frame)
        cv2.addWeighted(frame, 1.0, glow, 0.9, 0, dst=frame)

        txt.add((cx, cy + R + 34), f"Calibrando  {int(p * 100)}%", 16, TEXT, True, True, "mm")
        txt.add((cx, cy + R + 62), "Olhe para a câmera com o rosto neutro", 13, TEXT, False, True, "mm")

    @staticmethod
    def ticks(img, x, y, w, h, color, length=18):
        """Cantoneiras nos 4 cantos de um retângulo (moldura discreta de alvo)."""
        for cx, cy, dx, dy in ((x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)):
            cv2.line(img, (cx, cy), (cx + dx * length, cy), color, 2, cv2.LINE_AA)
            cv2.line(img, (cx, cy), (cx, cy + dy * length), color, 2, cv2.LINE_AA)

    def compose(self, frame, now) -> np.ndarray:
        """Desenha as anotações no quadro (mãos, objetos, caixas da IA, rosto ou calibração,
        gravação), junta o painel à direita e aplica os textos. Devolve a imagem final."""
        h, w = frame.shape[:2]
        txt = Text()
        r = self.reading

        if self.show_hands:
            for lm, gesture in self.hands:
                self.draw_hand(frame, lm, w, h)
                txt.add((int(lm[0].x * w), int(lm[0].y * h) + 26), gesture, 14, TEXT, True, True, "mt")

        for name, score, (bx, by, bw, bh) in self.objects:
            self.ticks(frame, bx, by, bw, bh, (230, 230, 230), 16)
            txt.add((bx + 6, max(16, by - 14)), f"{OBJETOS_PT.get(name, name).capitalize()}  {int(score * 100)}%", 14, TEXT, True, True, "lm")

        with self.lock:
            ai_objects, ai_age = list(self.ai_objects), now - self.ai_at
        if ai_age < CFG["ai_box_s"]:
            for o in ai_objects:
                x0, y0, x1, y1 = o["caixa"]
                p0, p1 = (int(x0 / 1000 * w), int(y0 / 1000 * h)), (int(x1 / 1000 * w), int(y1 / 1000 * h))
                if p1[0] - p0[0] < 4 or p1[1] - p0[1] < 4:
                    continue
                self.ticks(frame, p0[0], p0[1], p1[0] - p0[0], p1[1] - p0[1], OPTIC, 22)
                txt.add((p0[0] + 6, max(16, p0[1] - 14)), o["nome"].capitalize(), 15, TEXT, True, True, "lm")

        if r:
            xs = [p.x * w for p in r["lm"]]
            ys = [p.y * h for p in r["lm"]]
            x0, y0 = int(min(xs)) - 14, int(min(ys)) - 14
            bw, bh = int(max(xs) - min(xs)) + 28, int(max(ys) - min(ys)) + 28
            if not self.calibrated:
                # Anel e texto sempre dentro da tela, mesmo com o rosto bem perto.
                R = int(max(20, min(max(bw, bh) * 0.58, h * 0.36, w / 2 - 44)))
                cx = int(clamp(x0 + bw / 2, R + 40, w - R - 40))
                cy = int(clamp(y0 + bh / 2, R + 40, h - R - 80))
                self.draw_calibration(frame, cx, cy, R, now, txt)
            else:
                self.ticks(frame, x0, y0, bw, bh, OPTIC)
                e = r["emotion"]
                label = [EMOTIONS[e][0] if e == "neutro" else f"{EMOTIONS[e][0]}  {int(self.emo[e] * 100)}%",
                         f"Olhando: {DIRS[r['direction']][0].lower()}"]
                lx = min(x0 + bw + 18, w - 170)
                for i, line in enumerate(label):
                    txt.add((lx, y0 + 14 + i * 26), line, 15 if i == 0 else 13, TEXT if i == 0 else MUTED, i == 0, True, "lm")

        if self.writer is not None:
            cv2.circle(frame, (28, 30), 7, SIGNAL, -1, cv2.LINE_AA)
            secs = int(now - self.rec_started)
            txt.add((44, 30), f"{secs // 60:02d}:{secs % 60:02d}", 15, TEXT, True, False, "lm")

        panel = self.panel(h, now, txt, w)
        canvas = np.hstack([frame, panel])
        return txt.render(canvas)

    def panel(self, h, now, txt: Text, ox: int) -> np.ndarray:
        """Painel lateral: expressão (barras), olhar (alvo + graus), corpo e atenção, objetos e IA.
        `ox` é a largura do vídeo: os textos são posicionados no quadro combinado."""
        pw = CFG["panel_w"]
        p = np.full((h, pw, 3), PANEL, np.uint8)
        cv2.line(p, (0, 0), (0, h), RULE, 1)
        x, y, right = 22, 26, pw - 22
        X = lambda v: ox + v  # o texto é desenhado no quadro inteiro (vídeo + painel)

        def rule(yy):
            cv2.line(p, (0, yy), (pw, yy), RULE, 1)

        txt.add((X(x), y), "Leitor de Expressões", 18, TEXT, True)
        txt.add((X(right), y + 4), f"{self.fps:.0f} fps · {self.latency:.0f} ms", 12, MUTED, anchor="ra")
        y += 40
        rule(y)

        r = self.reading
        # Expressão
        y += 16
        txt.add((X(x), y), "Expressão", 13, MUTED)
        label = "Sem rosto" if not r else ("Calibrando" if not self.calibrated else EMOTIONS[r["emotion"]][0])
        txt.add((X(right), y - 4), label, 19, TEXT, True, anchor="ra")
        y += 34
        for k, v in self.emo.items():
            name, _, color = EMOTIONS[k]
            txt.add((X(x), y - 7), name, 13, TEXT)
            cv2.rectangle(p, (x + 82, y - 2), (right - 44, y + 2), RULE, -1)
            cv2.rectangle(p, (x + 82, y - 2), (x + 82 + int((right - 44 - x - 82) * v), y + 2), color, -1)
            txt.add((X(right), y - 7), f"{int(v * 100)}%", 12, MUTED, anchor="ra")
            y += 22
        y += 6
        rule(y)

        # Olhar
        y += 16
        txt.add((X(x), y), "Olhar", 13, MUTED)
        txt.add((X(right), y - 4), DIRS[r["direction"]][0] if r else "—", 19, TEXT, True, anchor="ra")
        y += 34
        cx, cy, R = x + 46, y + 46, 44
        cv2.circle(p, (cx, cy), R, RULE, 1, cv2.LINE_AA)
        cv2.circle(p, (cx, cy), R // 3, RULE, 1, cv2.LINE_AA)
        cv2.line(p, (cx - R, cy), (cx + R, cy), RULE, 1)
        cv2.line(p, (cx, cy - R), (cx, cy + R), RULE, 1)
        if r:
            gx, gy = int(cx + self.gaze[0] * R), int(cy + self.gaze[1] * R)
            cv2.line(p, (cx, cy), (gx, gy), (140, 110, 80), 1, cv2.LINE_AA)
            cv2.circle(p, (gx, gy), 5, OPTIC, -1, cv2.LINE_AA)
        side = ("esq." if r and r["d_yaw"] < 0 else "dir.") if r else ""
        vert = ("baixo" if r and r["d_pitch"] > 0 else "cima") if r else ""
        rows = [
            ("Giro", f"{r['rel'][0]:.0f}° {side}" if r and r["rel"] else "—"),
            ("Elevação", f"{r['rel'][1]:.0f}° {vert}" if r and r["rel"] else "—"),
            ("Inclinação", f"{r['roll']:.0f}°" if r else "—"),
            ("Olhos", ("Frente" if r["eyes"] == "centro" else r["eyes"].capitalize()) if r else "—"),
        ]
        for i, (lab, val) in enumerate(rows):
            yy = y + 8 + i * 22
            txt.add((X(x + 116), yy), lab, 13, MUTED)
            txt.add((X(right), yy), val, 13, TEXT, True, anchor="ra")
        y += 104
        rule(y)

        # Corpo e atenção
        y += 14
        minutes = (now - self.started) / 60
        att = int(self.att_center / self.att_total * 100) if self.att_total else 0
        gestures = ", ".join(dict.fromkeys(g for _, g in self.hands)) or "—"
        pairs = [
            ("Piscadas", str(self.blinks)), ("Por minuto", str(int(self.blinks / minutes)) if minutes > 0.15 else "—"),
            ("Mãos", str(len(self.hands))), ("Gesto", gestures),
            ("Atenção", f"{att}%" if r else "—"), ("Rostos", str(self.faces_n)),
        ]
        half = pw // 2
        for i, (lab, val) in enumerate(pairs):
            col, rown = i % 2, i // 2
            bx = x + col * (half - 10)
            ex = (half - 20) if col == 0 else right
            yy = y + rown * 22
            txt.add((X(bx), yy), lab, 13, MUTED)
            txt.add((X(ex), yy), val[:16], 13, TEXT, True, anchor="ra")
        y += 70
        rule(y)

        # Objetos
        y += 14
        txt.add((X(x), y), "Objetos à vista", 13, MUTED)
        y += 24
        with self.lock:
            ai_objects = list(self.ai_objects) if now - self.ai_at < 20 else []
            ai_text = self.ai_text
        items = [(o["nome"].capitalize(), OPTIC) for o in ai_objects]
        seen = {n.lower() for n, _ in items}
        for name, _, _ in self.objects:
            pt = OBJETOS_PT.get(name, name)
            if pt not in seen:
                seen.add(pt)
                items.append((pt.capitalize(), MUTED))
        if not items:
            txt.add((X(x), y), "Mostre um objeto para a câmera.", 13, MUTED)
            y += 20
        for name, color in items[:5]:
            cv2.line(p, (x, y + 2), (x, y + 16), color, 2)
            txt.add((X(x + 10), y), name[:34], 14, TEXT)
            y += 22
        y += 6
        rule(y)

        # IA
        y += 14
        auto = "automática ligada" if self.auto_objects else "automática desligada"
        txt.add((X(x), y), "Análise da IA", 13, MUTED)
        txt.add((X(right), y), "Gemini" if self.gemini else "desligada", 12, MUTED, anchor="ra")
        y += 24
        body = ai_text or f"Identificação {auto}. Segure um objeto parado em frente à câmera."
        for line in wrap(body, pw - 44, 14, lambda t, s: txt.width(t, s))[:6]:
            if y > h - 50:
                break
            txt.add((X(x), y), line, 14, TEXT)
            y += 20

        txt.add((X(x), h - 22), "Q sair · C calibrar · I identificar · Espaço cena · R gravar", 11, MUTED)
        return p

    # ---------------- gravação e teclas

    def toggle_record(self, size):
        """Tecla R: começa/para de gravar a janela (vídeo + painel) em python/gravacoes/*.mp4."""
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            self.event("Gravação salva", "Gravação salva.")
            return
        OUTPUT_DIR.mkdir(exist_ok=True)
        path = OUTPUT_DIR / f"leitor-de-expressoes-{datetime.now():%Y-%m-%d-%H-%M-%S}.mp4"
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, size)
        self.rec_started = time.monotonic()
        self.event(f"Gravando em {path.name}", "Gravando.")

    def handle_key(self, key, frame, canvas) -> bool:
        """Executa o atalho da tecla. `frame` é o quadro limpo (vai para a IA); devolve False para sair."""
        k = chr(key).lower() if 0 <= key < 256 else ""
        if key in (27,) or k == "q":
            return False
        if k == "c":
            self.start_calibration()
        elif k == "h":
            self.show_hands = not self.show_hands
            self.hands = []
        elif k == "v":
            self.voice.enabled = not self.voice.enabled
            self.event(f"Voz {'ligada' if self.voice.enabled else 'desligada'}")
        elif k == "r":
            self.toggle_record((canvas.shape[1], canvas.shape[0]))
        elif k == "f":
            OUTPUT_DIR.mkdir(exist_ok=True)
            path = OUTPUT_DIR / f"leitor-de-expressoes-{datetime.now():%Y-%m-%d-%H-%M-%S}.png"
            cv2.imwrite(str(path), canvas)
            self.event(f"Foto salva: {path.name}")
        elif k == "i":
            self.ask_ai(frame, "objeto")
        elif k == " ":
            self.ask_ai(frame, "cena")
        elif k == "a":
            self.auto_objects = not self.auto_objects and self.gemini is not None
            self.analyzed_thumb = None
            self.event(f"Identificação automática {'ligada' if self.auto_objects else 'desligada'}")
        return True

    # ---------------- laço principal

    def frames(self):
        """Gera quadros BGR da webcam, ou de uma imagem fixa repetida (--image) para testes."""
        if self.args.image:
            still = cv2.imread(self.args.image)
            if still is None:
                raise SystemExit(f"Não consegui abrir a imagem {self.args.image}")
            k = 720 / still.shape[0]
            still = cv2.resize(still, (int(still.shape[1] * k), 720))
            canvas = np.full((720, max(1280, still.shape[1]), 3), 34, np.uint8)
            ox = (canvas.shape[1] - still.shape[1]) // 2
            canvas[:, ox:ox + still.shape[1]] = still
            while True:
                yield cv2.flip(canvas, 1).copy()  # simula uma câmera (já espelhada de volta abaixo)
                time.sleep(1 / 30)
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.args.camera, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not cap.isOpened():
            raise SystemExit("Não consegui abrir a câmera. Feche outros apps que usam a webcam ou tente --camera 1.")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise SystemExit("A câmera parou de enviar imagens.")
                yield frame
        finally:
            cap.release()

    def run(self):
        """Laço principal: lê, espelha, detecta, analisa, desenha e trata o teclado até sair."""
        title = "Leitor de Expressões"
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        self.event("Câmera ativada. Calibrando com o rosto neutro.", "Câmera ativada. Olhe para a câmera para eu calibrar.")
        last = time.monotonic()
        frame_i = 0
        for raw in self.frames():
            frame = cv2.flip(raw, 1)  # espelho: a esquerda da tela é a sua esquerda
            h, w = frame.shape[:2]
            now = time.monotonic()
            dt, last = now - last, now
            if dt > 0:
                self.fps = self.fps * 0.9 + (1 / dt) * 0.1 if self.fps else 1 / dt
            frame_i += 1

            # O modo VIDEO do MediaPipe exige timestamps em ms sempre crescentes.
            ts = max(int(now * 1000), self.last_ts + 1)
            self.last_ts = ts
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            t0 = time.perf_counter()
            faces = self.face.detect_for_video(image, ts)
            hands = self.hand.detect_for_video(image, ts) if self.show_hands else None
            if frame_i % CFG["object_every"] == 0:
                det = self.obj.detect_for_video(image, ts)
                found = []
                for dtc in det.detections:
                    cat = dtc.categories[0] if dtc.categories else None
                    if cat and cat.category_name != "person":
                        bb = dtc.bounding_box
                        found.append((cat.category_name, cat.score, (bb.origin_x, bb.origin_y, bb.width, bb.height)))
                new = {n for n, _, _ in found} - {n for n, _, _ in self.objects}
                for n in new:
                    self.event(f"Objeto: {OBJETOS_PT.get(n, n)}")
                self.objects = found
            spent = (time.perf_counter() - t0) * 1000
            self.latency = self.latency * 0.9 + spent * 0.1 if self.latency else spent

            self.faces_n = len(faces.face_landmarks)
            self.reading = self.analyze_face(faces, now, dt, w, h) if faces.face_landmarks else None
            self.hands = [(lm, self.gesture_of(lm, w, h)) for lm in hands.hand_landmarks] if hands else []
            main = self.hands[0][1] if self.hands else "—"
            if self.gesture.update(main, now) and main != "—":
                self.event(f"Gesto: {main.lower()}", GESTURE_SPEECH.get(main, f"{main}."))
            if frame_i % 4 == 0:
                self.watch_for_objects(frame, now)

            clean = frame.copy()  # quadro sem desenhos, para enviar à IA
            canvas = self.compose(frame, now)
            if self.writer is not None:
                self.writer.write(canvas)
            cv2.imshow(title, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key != 255 and not self.handle_key(key, clean, canvas):
                break
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if self.args.frames and frame_i >= self.args.frames:
                cv2.imwrite(str(ROOT / "teste.png"), canvas)
                break
        if self.writer is not None:
            self.writer.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Leitor de Expressões (Python + MediaPipe + Gemini)")
    parser.add_argument("--camera", type=int, default=0, help="índice da webcam (padrão 0)")
    parser.add_argument("--image", help="usa uma imagem no lugar da câmera (para testes)")
    parser.add_argument("--no-ai", action="store_true", help="desliga o Gemini")
    parser.add_argument("--frames", type=int, default=0, help=argparse.SUPPRESS)  # testes: para após N quadros
    args = parser.parse_args()
    load_env()
    App(args).run()


if __name__ == "__main__":
    main()
