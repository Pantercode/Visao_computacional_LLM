/**
 * Leitor de Expressões. Toda a visão computacional roda aqui, no navegador
 * (WebAssembly + GPU via MediaPipe); o vídeo nunca sai do computador da pessoa.
 *
 *   - Face Landmarker: 478 pontos do rosto + 52 "blendshapes" (ativação dos músculos) + pose 3D
 *   - Hand Landmarker: 21 pontos por mão
 *   - Object Detector: objetos comuns (80 categorias do COCO), ao vivo
 *
 * Para identificar QUALQUER objeto, uma única foto reduzida vai ao Gemini via /api/analyze:
 * automaticamente quando a imagem fica parada e mudou desde a última análise, ou pelos botões.
 *
 * Fluxo de cada quadro (loop):
 *   vídeo → detectores → analyzeFace / analyzeHands → watchForObjects → render (canvas) → updatePanel
 *
 * Convenção de espelhamento: os detectores recebem a imagem CRUA (não espelhada); o espelho é
 * aplicado só no desenho. Por isso coordenadas x viram (1 - x) na tela.
 *
 * Organização do arquivo (seções "---------- Nome ----------"):
 *   Inicialização · Loop principal · Rosto · Mãos · Objetos · Desenho · Painel ·
 *   Registro de eventos · Voz · IA · Gravação e foto · Botões e atalhos
 */
import {
  FaceLandmarker,
  HandLandmarker,
  ObjectDetector,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/vision_bundle.mjs";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm";
const MODELS = {
  face: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
  hand: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
  object:
    "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite",
};

// Ajustes finos de sensibilidade. Limiares de direção são relativos à pose calibrada.
const CFG = {
  yawThreshold: 0.07, // giro da cabeça (fração da largura do rosto) para contar como esquerda/direita
  pitchThreshold: 0.045, // elevação (fração da altura do rosto) para contar como cima/baixo
  eyeXThreshold: 0.08, // deslocamento da íris dentro do olho para esquerda/direita
  eyeUp: 0.25, // blendshape eyeLookUp acima do neutro
  eyeDown: 0.3, // blendshape eyeLookDown acima do neutro
  blinkClosed: 0.5, // eyeBlink acima disso = olho fechado
  emotionMin: 0.3, // pontuação mínima para sair do "neutro"
  stableMs: 450, // tempo que um novo valor precisa se manter antes de ser anunciado
  speakGapMs: 1200, // intervalo mínimo entre falas
  calibFrames: 45, // quadros usados para medir o rosto neutro
  objectEveryNFrames: 3, // detector de objetos roda 1 a cada N quadros (economiza GPU)
  objectMinScore: 0.45, // confiança mínima do detector de objetos
  aiCooldownMs: 4000, // intervalo mínimo entre análises manuais
  autoObjectCooldownMs: 10000, // intervalo mínimo entre identificações automáticas
  autoPerMinute: 4, // máximo de identificações automáticas por minuto (economia de tokens)
  aiImageWidth: 640, // largura da foto enviada à IA (menor = menos tokens)
  stillMotion: 4, // movimento abaixo disso = imagem parada
  stillMs: 600, // tempo segurando parado antes de identificar
  sceneChange: 9, // diferença mínima para a última imagem analisada
  aiBoxMs: 9000, // tempo que as caixas da IA ficam na tela
  panelEveryMs: 100, // atualização do painel lateral (10 vezes por segundo)
  historyLength: 140, // pontos no gráfico de expressão
};

// Rótulo, frase falada e cor (gráfico) de cada expressão.
const EMOTIONS = {
  alegre: { nome: "Alegre", fala: "Você parece alegre!", cor: "#f5c451" },
  triste: { nome: "Triste", fala: "Você parece triste.", cor: "#6aa8ff" },
  surpreso: { nome: "Surpreso", fala: "Uau, você parece surpreso!", cor: "#c79bff" },
  bravo: { nome: "Bravo", fala: "Opa, você parece bravo.", cor: "#ff7b72" },
  neutro: { nome: "Neutro", fala: "Expressão neutra.", cor: "#8494a4" },
};
const DIR = {
  centro: { nome: "Frente", fala: "Você está olhando para a frente." },
  esquerda: { nome: "Esquerda", fala: "Você está olhando para a esquerda." },
  direita: { nome: "Direita", fala: "Você está olhando para a direita." },
  cima: { nome: "Cima", fala: "Você está olhando para cima." },
  baixo: { nome: "Baixo", fala: "Você está olhando para baixo." },
};
const GESTURE_FALA = {
  "Mão aberta": "Mão aberta.",
  Punho: "Punho fechado.",
  Paz: "Paz e amor!",
  Joinha: "Joinha!",
  Apontando: "Apontando.",
  Rock: "Rock and roll!",
  "Hang loose": "Hang loose!",
};

// Categorias do detector de objetos (COCO) em português.
const OBJETOS_PT = {
  bicycle: "bicicleta", car: "carro", motorcycle: "moto", airplane: "avião", bus: "ônibus", train: "trem",
  truck: "caminhão", boat: "barco", "traffic light": "semáforo", "fire hydrant": "hidrante", "stop sign": "placa de pare",
  "parking meter": "parquímetro", bench: "banco", bird: "pássaro", cat: "gato", dog: "cachorro", horse: "cavalo",
  sheep: "ovelha", cow: "vaca", elephant: "elefante", bear: "urso", zebra: "zebra", giraffe: "girafa",
  backpack: "mochila", umbrella: "guarda-chuva", handbag: "bolsa", tie: "gravata", suitcase: "mala",
  frisbee: "frisbee", skis: "esquis", snowboard: "snowboard", "sports ball": "bola", kite: "pipa",
  "baseball bat": "taco", "baseball glove": "luva", skateboard: "skate", surfboard: "prancha",
  "tennis racket": "raquete", bottle: "garrafa", "wine glass": "taça", cup: "copo", fork: "garfo",
  knife: "faca", spoon: "colher", bowl: "tigela", banana: "banana", apple: "maçã", sandwich: "sanduíche",
  orange: "laranja", broccoli: "brócolis", carrot: "cenoura", "hot dog": "cachorro-quente", pizza: "pizza",
  donut: "donut", cake: "bolo", chair: "cadeira", couch: "sofá", "potted plant": "planta", bed: "cama",
  "dining table": "mesa", toilet: "vaso sanitário", tv: "tela", laptop: "notebook", mouse: "mouse",
  remote: "controle remoto", keyboard: "teclado", "cell phone": "celular", microwave: "micro-ondas",
  oven: "forno", toaster: "torradeira", sink: "pia", refrigerator: "geladeira", book: "livro", clock: "relógio",
  vase: "vaso", scissors: "tesoura", "teddy bear": "ursinho", "hair drier": "secador", toothbrush: "escova de dentes",
};

const $ = (id) => document.getElementById(id);
const video = $("video");
const canvas = $("canvas");
const ctx = canvas.getContext("2d");

// Estado global da aplicação (um único objeto mutável, lido pelo loop e pelo painel).
// Slots { value, candidate, since } são estabilizados por stabilize().
const state = {
  face: null,
  hand: null,
  object: null,
  delegate: "",
  running: false,
  frame: 0,
  lastVideoTime: -1,
  showHands: true,
  voice: true,
  autoObjects: true,
  autoCalls: [],
  thumb: null,
  lastAnalyzedThumb: null,
  stillSince: 0,
  aiObjects: null, // { items, at }
  objectsSignature: "",
  calib: { yaw: 0.5, pitch: 0.57, eyeX: 0.5, bs: {}, angles: { yaw: 0, pitch: 0 } },
  calibSamples: [],
  calibrating: false,
  calibrated: false,
  emo: { alegre: 0, triste: 0, surpreso: 0, bravo: 0 },
  history: { alegre: [], triste: [], surpreso: [], bravo: [] },
  emotion: { value: "neutro", candidate: null, since: 0 },
  direction: { value: "centro", candidate: null, since: 0 },
  gesture: { value: "—", candidate: null, since: 0 },
  blinks: 0,
  eyesClosed: false,
  closedSince: 0,
  sleepWarned: false,
  startedAt: 0,
  attention: { center: 0, total: 0 },
  lastFrameAt: 0,
  fps: 0,
  latency: 0,
  lastPanelAt: 0,
  lastSpoken: 0,
  aiSpeaking: false,
  aiBusy: false,
  lastAiAt: -Infinity,
  recorder: null,
  recStartedAt: 0,
  chunks: [],
  objects: [],
  seenObjects: new Map(),
  current: null,
  hands: [],
  gaze: { x: 0, y: 0 },
};

// ---------- Inicialização ----------

$("start").addEventListener("click", start);

/**
 * Botão "Ativar câmera": carrega os modelos (GPU, com recuo para CPU), pede a câmera,
 * esconde a abertura e inicia o loop. Mostra mensagens claras para câmera negada/ausente.
 * Use ?cpu na URL para forçar CPU (útil em máquinas sem WebGL estável).
 */
async function start() {
  const btn = $("start");
  const status = $("introStatus");
  btn.disabled = true;
  try {
    status.textContent = "Carregando modelos de visão…";
    const vision = await FilesetResolver.forVisionTasks(WASM_URL);
    const forceCpu = new URLSearchParams(location.search).has("cpu");
    try {
      await loadModels(vision, forceCpu ? "CPU" : "GPU");
    } catch {
      await loadModels(vision, "CPU");
    }

    status.textContent = "Aguardando permissão da câmera…";
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();

    fitToVideo();
    video.addEventListener("resize", fitToVideo); // celular girou: o vídeo muda de proporção
    new ResizeObserver(updateDisplayScale).observe(canvas);
    state.running = true;
    state.startedAt = performance.now();
    $("intro").classList.add("hidden");
    document.querySelectorAll(".toolbar .btn").forEach((b) => (b.disabled = false));
    $("stDelegate").textContent = state.delegate === "GPU" ? "GPU" : "CPU";
    buildLegend();
    log("Câmera ativada. Calibrando com o rosto neutro.");
    speak("Câmera ativada. Olhe para a câmera para eu calibrar.");
    requestAnimationFrame(loop);
  } catch (err) {
    console.error(err);
    btn.disabled = false;
    status.textContent =
      err?.name === "NotAllowedError"
        ? "Acesso à câmera negado. Libere a câmera nas permissões do navegador e tente de novo."
        : err?.name === "NotFoundError"
          ? "Nenhuma câmera encontrada neste dispositivo."
          : "Não foi possível iniciar: " + (err?.message || err);
  }
}

/**
 * Canvas com a resolução do vídeo e área da câmera com a proporção real dele
 * (horizontal no computador, normalmente vertical no celular em pé).
 */
function fitToVideo() {
  if (!video.videoWidth) return;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const viewport = canvas.parentElement;
  viewport.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
  viewport.classList.add("live");
  updateDisplayScale();
}

/**
 * Quantos pixels do vídeo cabem em 1 pixel CSS na tela. Usado por render() para que etiquetas e
 * linhas tenham tamanho legível também no celular, onde o vídeo aparece bem reduzido.
 */
let displayRatio = 1;
function updateDisplayScale() {
  const shown = canvas.clientWidth;
  if (shown > 0 && canvas.width > 0) displayRatio = canvas.width / shown;
}

/** Cria os três detectores em paralelo, no modo VIDEO, com o delegate pedido ("GPU" ou "CPU"). */
async function loadModels(vision, delegate) {
  const base = (url) => ({ modelAssetPath: url, delegate });
  [state.face, state.hand, state.object] = await Promise.all([
    FaceLandmarker.createFromOptions(vision, {
      baseOptions: base(MODELS.face),
      runningMode: "VIDEO",
      numFaces: 3,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
    }),
    HandLandmarker.createFromOptions(vision, {
      baseOptions: base(MODELS.hand),
      runningMode: "VIDEO",
      numHands: 2,
    }),
    ObjectDetector.createFromOptions(vision, {
      baseOptions: base(MODELS.object),
      runningMode: "VIDEO",
      scoreThreshold: CFG.objectMinScore,
      maxResults: 8,
    }),
  ]);
  state.delegate = delegate;
}

// ---------- Loop principal ----------

/**
 * Um passo por quadro de vídeo novo: roda os detectores, mede fps/latência (média móvel),
 * analisa rosto e mãos, vigia objetos para a IA, desenha e atualiza o painel.
 */
function loop() {
  if (!state.running) return;
  const now = performance.now();
  if (video.currentTime !== state.lastVideoTime) {
    state.lastVideoTime = video.currentTime;
    state.frame++;

    const t0 = performance.now();
    const faces = state.face.detectForVideo(video, now);
    const hands = state.showHands ? state.hand.detectForVideo(video, now) : null;
    if (state.frame % CFG.objectEveryNFrames === 0) {
      const det = state.object.detectForVideo(video, now);
      state.objects = det.detections
        .map((d) => ({ name: d.categories[0]?.categoryName, score: d.categories[0]?.score || 0, box: d.boundingBox }))
        .filter((o) => o.name && o.name !== "person" && o.box);
      noteObjects(now);
    }
    const spent = performance.now() - t0;
    state.latency = state.latency ? state.latency * 0.9 + spent * 0.1 : spent;

    const dt = state.lastFrameAt ? now - state.lastFrameAt : 0;
    state.lastFrameAt = now;
    if (dt > 0) state.fps = state.fps ? state.fps * 0.9 + (1000 / dt) * 0.1 : 1000 / dt;

    state.current = faces.faceLandmarks.length ? analyzeFace(faces, now, dt) : null;
    state.hands = hands ? analyzeHands(hands, now) : [];
    if (state.frame % 4 === 0) watchForObjects(now);
    render(faces, now);

    if (now - state.lastPanelAt > CFG.panelEveryMs) {
      state.lastPanelAt = now;
      updatePanel(faces.faceLandmarks.length, now);
    }
  }
  requestAnimationFrame(loop);
}

// ---------- Rosto ----------

/**
 * Interpreta o primeiro rosto: direção da cabeça e dos olhos, piscadas e expressão.
 * Tudo é comparado com o rosto neutro calibrado, então funciona com câmeras em ângulos diferentes.
 * Anuncia (log + voz) só mudanças estáveis.
 * @returns {object} leitura atual usada por render() e updatePanel().
 */
function analyzeFace(result, now, dt) {
  const lm = result.faceLandmarks[0];
  const bs = Object.fromEntries((result.faceBlendshapes[0]?.categories || []).map((c) => [c.categoryName, c.score]));
  const geo = geometry(lm);
  const angles = matrixAngles(result.facialTransformationMatrixes?.[0]);

  if (state.calibrating || !state.calibrated) collectCalibration(geo, bs, angles, lm);
  const c = state.calib;

  // Cabeça. Na imagem crua (não espelhada), nariz indo para a direita da imagem
  // significa que a pessoa virou para a ESQUERDA dela.
  const dYaw = geo.yaw - c.yaw;
  const dPitch = geo.pitch - c.pitch;
  let head = "centro";
  if (Math.abs(dYaw) / CFG.yawThreshold >= Math.abs(dPitch) / CFG.pitchThreshold) {
    if (dYaw > CFG.yawThreshold) head = "esquerda";
    else if (dYaw < -CFG.yawThreshold) head = "direita";
  } else {
    if (dPitch > CFG.pitchThreshold) head = "baixo";
    else if (dPitch < -CFG.pitchThreshold) head = "cima";
  }

  // Olhos.
  const d = (name) => Math.max(0, (bs[name] || 0) - (c.bs[name] || 0));
  const avg = (a, b) => (d(a) + d(b)) / 2;
  const blink = ((bs.eyeBlinkLeft || 0) + (bs.eyeBlinkRight || 0)) / 2;
  const closed = blink > CFG.blinkClosed;
  const dEyeX = geo.eyeX - c.eyeX;
  let eyes = "centro";
  if (closed) eyes = "fechados";
  else if (avg("eyeLookDownLeft", "eyeLookDownRight") > CFG.eyeDown) eyes = "baixo";
  else if (avg("eyeLookUpLeft", "eyeLookUpRight") > CFG.eyeUp) eyes = "cima";
  else if (dEyeX > CFG.eyeXThreshold) eyes = "esquerda";
  else if (dEyeX < -CFG.eyeXThreshold) eyes = "direita";

  const direction = head !== "centro" ? head : eyes in DIR ? eyes : "centro";

  // Posição no alvo (tela espelhada: esquerda da pessoa = esquerda da tela).
  const gx = clamp(-dYaw / (CFG.yawThreshold * 3) - dEyeX / (CFG.eyeXThreshold * 4), -1, 1);
  const gy = clamp(dPitch / (CFG.pitchThreshold * 3), -1, 1);
  state.gaze.x = state.gaze.x * 0.75 + gx * 0.25;
  state.gaze.y = state.gaze.y * 0.75 + gy * 0.25;

  // Piscadas.
  if (closed && !state.eyesClosed) state.closedSince = now;
  if (!closed && state.eyesClosed) {
    state.blinks++;
    state.sleepWarned = false;
  }
  state.eyesClosed = closed;
  const closedFor = closed ? now - state.closedSince : 0;

  // Expressão, relativa ao rosto neutro calibrado. Cada emoção é uma soma ponderada de
  // blendshapes (ex.: triste = canto da boca para baixo + sobrancelha interna para cima),
  // menos o sorriso, que contradiz as outras. Depois passa por média móvel (0,7/0,3).
  const smile = avg("mouthSmileLeft", "mouthSmileRight");
  const raw = {
    alegre: smile * 1.4,
    triste: avg("mouthFrownLeft", "mouthFrownRight") * 2.2 + d("browInnerUp") * 0.7 + d("mouthShrugLower") * 0.4 - smile,
    surpreso:
      d("jawOpen") * 0.8 + avg("eyeWideLeft", "eyeWideRight") * 0.7 + avg("browOuterUpLeft", "browOuterUpRight") * 0.6 - smile * 0.5,
    bravo: avg("browDownLeft", "browDownRight") * 1.3 + avg("mouthPressLeft", "mouthPressRight") * 0.5 + d("noseSneerLeft") * 0.4 - smile,
  };
  for (const k in raw) state.emo[k] = state.emo[k] * 0.7 + clamp(raw[k], 0, 1) * 0.3;
  const [topEmo, topScore] = Object.entries(state.emo).sort((a, b) => b[1] - a[1])[0];
  const emotion = topScore >= CFG.emotionMin ? topEmo : "neutro";

  state.attention.total += dt;
  if (direction === "centro") state.attention.center += dt;

  if (!state.calibrating) {
    if (stabilize(state.emotion, emotion, now)) {
      log(`Expressão: ${EMOTIONS[emotion].nome.toLowerCase()}`);
      if (emotion !== "neutro") speak(EMOTIONS[emotion].fala);
    }
    if (stabilize(state.direction, direction, now)) {
      log(`Olhar: ${DIR[direction].nome.toLowerCase()}`);
      speak(DIR[direction].fala);
    }
    if (closedFor > 1500 && !state.sleepWarned) {
      state.sleepWarned = true;
      log("Olhos fechados por mais de 1,5 s");
      speak("Ei, seus olhos estão fechados!");
    }
  }

  const rel = angles
    ? { yaw: Math.abs(angles.yaw - c.angles.yaw), pitch: Math.abs(angles.pitch - c.angles.pitch) }
    : null;

  return {
    lm,
    head,
    eyes,
    dYaw,
    dPitch,
    rel,
    direction: state.direction.value,
    emotion: state.emotion.value,
    confidence: state.emo[state.emotion.value] || 0,
    mouthOpen: (bs.jawOpen || 0) > 0.35,
    roll: geo.roll,
    closedFor,
  };
}

/**
 * Medidas geométricas normalizadas a partir dos pontos do rosto:
 *   yaw   = posição do nariz (1) entre as bochechas (234, 454), 0..1
 *   pitch = posição do nariz entre a testa (10) e o queixo (152), 0..1
 *   eyeX  = posição média das íris (468, 473) dentro dos cantos dos olhos (33/133, 362/263)
 *   roll  = ângulo da linha entre os olhos, em graus
 */
function geometry(lm) {
  const nose = lm[1];
  const a = lm[234];
  const b = lm[454];
  const minX = Math.min(a.x, b.x);
  const maxX = Math.max(a.x, b.x);
  const yaw = (nose.x - minX) / (maxX - minX || 1e-6);
  const pitch = (nose.y - lm[10].y) / (lm[152].y - lm[10].y || 1e-6);
  const ratio = (iris, c1, c2) => {
    const lo = Math.min(c1.x, c2.x);
    const hi = Math.max(c1.x, c2.x);
    return (iris.x - lo) / (hi - lo || 1e-6);
  };
  const eyeX = lm.length > 477 ? (ratio(lm[468], lm[33], lm[133]) + ratio(lm[473], lm[362], lm[263])) / 2 : 0.5;
  const roll =
    (Math.atan2((lm[263].y - lm[33].y) * canvas.height, (lm[263].x - lm[33].x) * canvas.width) * 180) / Math.PI;
  return { yaw, pitch, eyeX, roll };
}

// Ângulos (graus) da matriz de pose 4x4 (coluna principal) do MediaPipe.
// Usados só para mostrar graus no painel; a decisão de direção usa geometry().
function matrixAngles(matrix) {
  const m = matrix?.data;
  if (!m || m.length < 16) return null;
  const deg = 180 / Math.PI;
  return {
    yaw: Math.atan2(-m[2], Math.hypot(m[0], m[1])) * deg,
    pitch: Math.atan2(m[6], m[10]) * deg,
  };
}

/** Botão "Recalibrar" (tecla C): zera as amostras e mostra de novo a animação de calibração. */
function startCalibration() {
  calibShown = 0;
  state.calibSamples = [];
  state.calibrating = true;
  state.emo = { alegre: 0, triste: 0, surpreso: 0, bravo: 0 };
  log("Recalibrando");
  speak("Calibrando. Olhe para a câmera com o rosto neutro.");
}

/**
 * Junta amostras do rosto neutro. Ao chegar em CFG.calibFrames, guarda a média de cada medida
 * e de cada blendshape em state.calib, a referência "zero" para direção e expressão.
 */
function collectCalibration(geo, bs, angles, lm) {
  state.calibrating = true;
  state.calibSamples.push({ geo, bs, angles });
  if (state.calibSamples.length < CFG.calibFrames) return;

  const s = state.calibSamples;
  const mean = (f) => s.reduce((acc, x) => acc + f(x), 0) / s.length;
  const bsMean = {};
  for (const key of Object.keys(s[0].bs)) bsMean[key] = mean((x) => x.bs[key] || 0);
  state.calib = {
    yaw: mean((x) => x.geo.yaw),
    pitch: mean((x) => x.geo.pitch),
    eyeX: mean((x) => x.geo.eyeX),
    bs: bsMean,
    angles: { yaw: mean((x) => x.angles?.yaw || 0), pitch: mean((x) => x.angles?.pitch || 0) },
  };
  state.calibrating = false;
  state.calibrated = true;
  state.attention = { center: 0, total: 0 };
  log("Calibração concluída");
  speak("Pronto! Calibrado.");
}

/**
 * Anti-tremido: um valor novo só vira oficial depois de se manter por CFG.stableMs.
 * @param {{value: string, candidate: string|null, since: number}} slot
 * @returns {boolean} true no instante em que o valor muda (para anunciar uma vez só).
 */
function stabilize(slot, value, now) {
  if (value === slot.value) {
    slot.candidate = null;
    return false;
  }
  if (slot.candidate !== value) {
    slot.candidate = value;
    slot.since = now;
    return false;
  }
  if (now - slot.since >= CFG.stableMs) {
    slot.value = value;
    slot.candidate = null;
    return true;
  }
  return false;
}

// ---------- Mãos ----------

/** Classifica o gesto de cada mão e anuncia mudanças estáveis da mão principal. */
function analyzeHands(result, now) {
  const out = result.landmarks.map((lm) => ({ lm, gesture: gestureOf(lm) }));
  const main = out[0]?.gesture || "—";
  if (stabilize(state.gesture, main, now) && main !== "—") {
    log(`Gesto: ${main.toLowerCase()}`);
    speak(GESTURE_FALA[main] || `${main}.`);
  }
  return out;
}

/**
 * Gesto por regras simples: um dedo está "levantado" quando a ponta está mais longe do pulso (0)
 * que a articulação do meio. O polegar usa a distância até a base do mindinho (17).
 * A combinação dos 5 dedos define o gesto (Paz, Joinha, Rock...), senão "N dedos".
 */
function gestureOf(lm) {
  const w = canvas.width;
  const h = canvas.height;
  const dist = (i, j) => Math.hypot((lm[i].x - lm[j].x) * w, (lm[i].y - lm[j].y) * h);
  const size = dist(0, 9) || 1;
  const up = [
    dist(4, 17) > dist(3, 17) * 1.05 && dist(4, 5) > size * 0.45, // polegar
    dist(0, 8) > dist(0, 6) * 1.12,
    dist(0, 12) > dist(0, 10) * 1.12,
    dist(0, 16) > dist(0, 14) * 1.12,
    dist(0, 20) > dist(0, 18) * 1.12,
  ];
  const n = up.filter(Boolean).length;
  const is = (...pattern) => pattern.every((v, i) => v === up[i]);
  if (n === 5) return "Mão aberta";
  if (n === 0) return "Punho";
  if (is(false, true, true, false, false)) return "Paz";
  if (is(true, false, false, false, false) && lm[4].y < lm[3].y && lm[4].y < lm[5].y) return "Joinha";
  if (is(false, true, false, false, false)) return "Apontando";
  if (is(false, true, false, false, true)) return "Rock";
  if (is(true, false, false, false, true)) return "Hang loose";
  return `${n} ${n === 1 ? "dedo" : "dedos"}`;
}

// ---------- Objetos ----------

// Miniatura em tons de cinza para medir movimento e mudança de cena (barato).
const thumbCanvas = document.createElement("canvas");
thumbCanvas.width = 48;
thumbCanvas.height = 27;
const thumbCtx = thumbCanvas.getContext("2d", { willReadFrequently: true });

/** Copia o quadro atual para a miniatura 48×27 e devolve a luminância de cada pixel. */
function grabThumb() {
  thumbCtx.drawImage(video, 0, 0, 48, 27);
  const d = thumbCtx.getImageData(0, 0, 48, 27).data;
  const g = new Uint8Array(48 * 27);
  for (let i = 0; i < g.length; i++) g[i] = (d[i * 4] * 3 + d[i * 4 + 1] * 6 + d[i * 4 + 2]) / 10;
  return g;
}

/** Diferença média por pixel (0–255) entre duas miniaturas; Infinity se faltar uma. */
function thumbDiff(a, b) {
  if (!a || !b) return Infinity;
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += Math.abs(a[i] - b[i]);
  return sum / a.length;
}

// Identificação automática: imagem parada por um instante + cena diferente da última analisada.
// Não exige ver a mão: um objeto na frente da câmera costuma escondê-la.
// Travas de economia: aba visível, intervalo mínimo, teto por minuto e nada em andamento.
function watchForObjects(now) {
  const t = grabThumb();
  if (thumbDiff(t, state.thumb) > CFG.stillMotion) state.stillSince = now;
  state.thumb = t;
  if (!state.autoObjects || state.aiBusy || document.visibilityState !== "visible") return;
  if (now - state.stillSince < CFG.stillMs) return;
  if (now - state.lastAiAt < CFG.autoObjectCooldownMs) return;
  if (thumbDiff(t, state.lastAnalyzedThumb) < CFG.sceneChange) return;
  state.autoCalls = state.autoCalls.filter((at) => now - at < 60000);
  if (state.autoCalls.length >= CFG.autoPerMinute) return;
  state.autoCalls.push(now);
  askAI("objeto", { auto: true });
}

/** Registra no log objetos do detector ao vivo, no máximo uma vez a cada 8 s por categoria. */
function noteObjects(now) {
  for (const o of state.objects) {
    const last = state.seenObjects.get(o.name);
    if (!last || now - last > 8000) log(`Objeto: ${OBJETOS_PT[o.name] || o.name}`);
    state.seenObjects.set(o.name, now);
  }
}

// ---------- Desenho ----------

/**
 * Desenha o quadro no canvas, em camadas: vídeo espelhado + mãos, caixas da IA (somem aos poucos),
 * objetos ao vivo, cantoneiras e etiqueta do rosto (ou a animação de calibração), gestos e
 * indicador de gravação. `s` escala tudo: pela largura do vídeo (referência: 1280 px), mas nunca
 * menor que o necessário para o texto aparecer com ~11 px na tela (vídeo reduzido no celular).
 */
function render(faces, now) {
  const w = canvas.width;
  const h = canvas.height;
  const s = Math.max(w / 1280, displayRatio * 0.8);

  ctx.save();
  ctx.translate(w, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(video, 0, 0, w, h);
  if (state.showHands) for (const hand of state.hands) drawHand(hand.lm, s);
  ctx.restore();

  // Objetos identificados pela IA. A foto enviada já era espelhada como a tela,
  // então as coordenadas (0 a 1000) valem direto. Somem aos poucos.
  const ai = state.aiObjects;
  if (ai && now - ai.at < CFG.aiBoxMs) {
    const fadeStart = CFG.aiBoxMs * 0.7;
    ctx.save();
    ctx.globalAlpha = now - ai.at < fadeStart ? 1 : 1 - (now - ai.at - fadeStart) / (CFG.aiBoxMs - fadeStart);
    for (const o of ai.items) {
      const x = (o.caixa.x0 / 1000) * w;
      const y = (o.caixa.y0 / 1000) * h;
      const bw = ((o.caixa.x1 - o.caixa.x0) / 1000) * w;
      const bh = ((o.caixa.y1 - o.caixa.y0) / 1000) * h;
      if (bw < 4 || bh < 4) continue;
      ctx.strokeStyle = "rgba(140, 207, 255, 0.85)";
      ctx.lineWidth = 1.2 * s;
      ctx.setLineDash([6 * s, 5 * s]);
      ctx.strokeRect(x, y, bw, bh);
      ctx.setLineDash([]);
      plate([cap(o.nome)], x, y - 30 * s, s);
    }
    ctx.restore();
  }

  // Objetos comuns detectados ao vivo (sem espelhar o texto).
  for (const o of state.objects) {
    const x = w - (o.box.originX + o.box.width);
    ticks(x, o.box.originY, o.box.width, o.box.height, 16 * s, "rgba(255,255,255,0.75)", s);
    plate([`${cap(OBJETOS_PT[o.name] || o.name)}  ${Math.round(o.score * 100)}%`], x, o.box.originY - 30 * s, s);
  }

  const r = state.current;
  if (r) {
    const xs = r.lm.map((p) => (1 - p.x) * w);
    const ys = r.lm.map((p) => p.y * h);
    const x0 = Math.min(...xs) - 14 * s;
    const y0 = Math.min(...ys) - 14 * s;
    const bw = Math.max(...xs) - Math.min(...xs) + 28 * s;
    const bh = Math.max(...ys) - Math.min(...ys) + 28 * s;
    if (state.calibrating) {
      // O anel e o texto sempre cabem na tela, mesmo com o rosto bem perto da câmera.
      const R = Math.max(20 * s, Math.min(Math.max(bw, bh) * 0.58, h * 0.36, w / 2 - 44 * s));
      const cx = clamp(x0 + bw / 2, R + 40 * s, w - R - 40 * s);
      const cy = clamp(y0 + bh / 2, R + 40 * s, h - R - 80 * s);
      drawCalibration(cx, cy, R, now, s);
    } else {
      ticks(x0, y0, bw, bh, 18 * s, "rgba(140,207,255,0.8)", s);
      plate(
        [
          r.emotion === "neutro" ? "Neutro" : `${EMOTIONS[r.emotion].nome}  ${Math.round(r.confidence * 100)}%`,
          `Olhando: ${DIR[r.direction].nome.toLowerCase()}`,
        ],
        x0 + bw + 10 * s,
        y0,
        s,
      );
    }
  }

  for (const hand of state.hands) {
    const x = (1 - hand.lm[0].x) * w;
    const y = hand.lm[0].y * h + 14 * s;
    plate([hand.gesture], x - 30 * s, y, s);
  }

  if (state.recorder) {
    const secs = Math.floor((now - state.recStartedAt) / 1000);
    ctx.fillStyle = "#ff4d4d";
    ctx.beginPath();
    ctx.arc(28 * s, 30 * s, 6 * s, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = `500 ${Math.round(15 * s)}px "IBM Plex Sans", sans-serif`;
    ctx.fillStyle = "#fff";
    ctx.textBaseline = "middle";
    ctx.fillText(`${String(Math.floor(secs / 60)).padStart(2, "0")}:${String(secs % 60).padStart(2, "0")}`, 42 * s, 31 * s);
  }
}

/** Esqueleto da mão: linhas brancas finas e pontos vermelhos com leve brilho. Chamado dentro do espelho. */
function drawHand(lm, s) {
  const w = canvas.width;
  const h = canvas.height;
  ctx.save();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.75)";
  ctx.lineWidth = 1.4 * s;
  ctx.beginPath();
  for (const { start, end } of HandLandmarker.HAND_CONNECTIONS) {
    ctx.moveTo(lm[start].x * w, lm[start].y * h);
    ctx.lineTo(lm[end].x * w, lm[end].y * h);
  }
  ctx.stroke();
  ctx.fillStyle = "#ff4d4d";
  ctx.shadowColor = "rgba(255, 77, 77, 0.7)";
  ctx.shadowBlur = 6 * s;
  ctx.beginPath();
  for (const p of lm) {
    ctx.moveTo(p.x * w + 3.6 * s, p.y * h);
    ctx.arc(p.x * w, p.y * h, 3.6 * s, 0, Math.PI * 2);
  }
  ctx.fill();
  ctx.restore();
}

// Animação de calibração: anel de progresso, marcações, arcos girando e linha de varredura.
// (cx, cy, R) = centro e raio do anel em volta do rosto. calibShown persegue o progresso real
// para a barra deslizar em vez de pular.
let calibShown = 0;
function drawCalibration(cx, cy, R, now, s) {
  const target = state.calibSamples.length / CFG.calibFrames;
  calibShown += (target - calibShown) * 0.2; // progresso suave
  const p = Math.min(1, calibShown);
  const t = now / 1000;
  const TAU = Math.PI * 2;
  const start = -Math.PI / 2;

  ctx.save();
  ctx.lineCap = "round";

  // Anel de base.
  ctx.strokeStyle = "rgba(140, 207, 255, 0.16)";
  ctx.lineWidth = 2 * s;
  ctx.beginPath();
  ctx.arc(cx, cy, R, 0, TAU);
  ctx.stroke();

  // Marcações: acendem conforme o progresso.
  for (let i = 0; i < 72; i++) {
    const a = start + (i / 72) * TAU;
    const on = i / 72 <= p;
    const long = i % 6 === 0;
    const r1 = R + 8 * s;
    const r2 = R + (long ? 18 : 13) * s;
    ctx.strokeStyle = on ? "rgba(140, 207, 255, 0.85)" : "rgba(140, 207, 255, 0.14)";
    ctx.lineWidth = (long ? 1.6 : 1) * s;
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(a) * r1, cy + Math.sin(a) * r1);
    ctx.lineTo(cx + Math.cos(a) * r2, cy + Math.sin(a) * r2);
    ctx.stroke();
  }

  // Arco de progresso com brilho.
  ctx.shadowColor = "rgba(120, 190, 255, 0.95)";
  ctx.shadowBlur = 14 * s;
  ctx.strokeStyle = "#8ccfff";
  ctx.lineWidth = 3.2 * s;
  ctx.beginPath();
  ctx.arc(cx, cy, R, start, start + p * TAU);
  ctx.stroke();
  const ea = start + p * TAU;
  ctx.fillStyle = "#eaf6ff";
  ctx.beginPath();
  ctx.arc(cx + Math.cos(ea) * R, cy + Math.sin(ea) * R, 4 * s, 0, TAU);
  ctx.fill();

  // Arcos girando em sentidos opostos.
  ctx.shadowBlur = 6 * s;
  ctx.lineWidth = 1.4 * s;
  ctx.strokeStyle = "rgba(140, 207, 255, 0.55)";
  for (const [radius, speed, len] of [[R + 28 * s, 0.9, 0.55], [R - 12 * s, -1.3, 0.35]]) {
    for (let k = 0; k < 3; k++) {
      const a0 = t * speed + (k * TAU) / 3;
      ctx.beginPath();
      ctx.arc(cx, cy, radius, a0, a0 + len);
      ctx.stroke();
    }
  }

  // Linha de varredura subindo e descendo dentro do anel.
  ctx.beginPath();
  ctx.arc(cx, cy, R - 4 * s, 0, TAU);
  ctx.clip();
  const sy = cy + Math.sin(t * 2.2) * (R - 10 * s);
  const band = ctx.createLinearGradient(0, sy - 40 * s, 0, sy + 4 * s);
  band.addColorStop(0, "rgba(140, 207, 255, 0)");
  band.addColorStop(1, "rgba(140, 207, 255, 0.22)");
  ctx.shadowBlur = 0;
  ctx.fillStyle = band;
  ctx.fillRect(cx - R, sy - 40 * s, R * 2, 44 * s);
  ctx.strokeStyle = "rgba(200, 235, 255, 0.85)";
  ctx.lineWidth = 1.2 * s;
  ctx.beginPath();
  ctx.moveTo(cx - R, sy);
  ctx.lineTo(cx + R, sy);
  ctx.stroke();
  ctx.restore();

  // Texto discreto abaixo do anel.
  ctx.save();
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.shadowColor = "rgba(0, 0, 0, 0.6)";
  ctx.shadowBlur = 6 * s;
  ctx.fillStyle = "#eef5fb";
  ctx.font = `500 ${Math.round(16 * s)}px "IBM Plex Sans", sans-serif`;
  ctx.fillText(`Calibrando  ${Math.round(p * 100)}%`, cx, cy + R + 30 * s);
  ctx.fillStyle = "rgba(214, 226, 238, 0.75)";
  ctx.font = `400 ${Math.round(13 * s)}px "IBM Plex Sans", sans-serif`;
  ctx.fillText("Olhe para a câmera com o rosto neutro", cx, cy + R + 52 * s);
  ctx.restore();
}

/** Cantoneiras nos 4 cantos de um retângulo (moldura discreta de alvo). */
function ticks(x, y, w, h, len, color, s) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5 * s;
  ctx.beginPath();
  for (const [cx, cy, dx, dy] of [[x, y, 1, 1], [x + w, y, -1, 1], [x, y + h, 1, -1], [x + w, y + h, -1, -1]]) {
    ctx.moveTo(cx + dx * len, cy);
    ctx.lineTo(cx, cy);
    ctx.lineTo(cx, cy + dy * len);
  }
  ctx.stroke();
  ctx.restore();
}

/** Etiqueta de texto com fundo escuro translúcido, sempre mantida dentro do canvas. 1ª linha em destaque. */
function plate(lines, x, y, s) {
  ctx.save();
  ctx.font = `500 ${Math.round(14 * s)}px "IBM Plex Sans", sans-serif`;
  ctx.textBaseline = "top";
  const pad = 8 * s;
  const lh = 19 * s;
  const tw = Math.max(...lines.map((l) => ctx.measureText(l).width));
  const bw = tw + pad * 2;
  const bh = lines.length * lh + pad * 1.2;
  const px = Math.min(Math.max(4, x), canvas.width - bw - 4);
  const py = Math.min(Math.max(4, y), canvas.height - bh - 4);
  ctx.fillStyle = "rgba(8, 13, 19, 0.62)";
  ctx.beginPath();
  ctx.roundRect(px, py, bw, bh, 4 * s);
  ctx.fill();
  lines.forEach((l, i) => {
    ctx.fillStyle = i === 0 ? "#eef5fb" : "rgba(214, 226, 238, 0.75)";
    ctx.fillText(l, px + pad, py + pad * 0.7 + i * lh);
  });
  ctx.restore();
}

// ---------- Painel ----------

/** Monta a legenda do gráfico de expressão (cor + nome + porcentagem). */
function buildLegend() {
  $("legend").innerHTML = Object.keys(state.emo)
    .map(
      (k) =>
        `<li><span class="sw" style="background:${EMOTIONS[k].cor}"></span>${EMOTIONS[k].nome}<span class="pct" id="pct-${k}">0%</span></li>`,
    )
    .join("");
}

/** Atualiza todos os números e rótulos do painel lateral (chamado a cada CFG.panelEveryMs). */
function updatePanel(faceCount, now) {
  $("fps").textContent = Math.round(state.fps);
  $("latency").textContent = `${Math.round(state.latency)} ms`;
  $("faces").textContent = faceCount;
  $("blinks").textContent = state.blinks;
  const minutes = (now - state.startedAt) / 60000;
  $("bpm").textContent = minutes > 0.15 ? Math.round(state.blinks / minutes) : "—";
  $("hands").textContent = state.hands.length;
  const gestures = [...new Set(state.hands.map((h) => h.gesture))];
  $("gesture").textContent = gestures.length ? gestures.join(", ") : "—";
  renderObjectList(now);

  for (const k in state.emo) {
    state.history[k].push(state.emo[k]);
    if (state.history[k].length > CFG.historyLength) state.history[k].shift();
    $(`pct-${k}`).textContent = `${Math.round(state.emo[k] * 100)}%`;
  }
  drawTimeline();

  const r = state.current;
  const alert = $("alert");
  alert.classList.remove("warn");
  if (!r) {
    $("emoLabel").textContent = "Sem rosto";
    $("dirLabel").textContent = "—";
    for (const id of ["yaw", "pitch", "roll", "eyeDir", "mouth"]) $(id).textContent = "—";
    alert.textContent = "Procurando rosto";
    drawReticle(false);
    return;
  }

  $("emoLabel").textContent = state.calibrating ? "Calibrando" : EMOTIONS[r.emotion].nome;
  $("dirLabel").textContent = DIR[r.direction].nome;
  const side = r.dYaw > 0 ? "esq." : "dir.";
  const vert = r.dPitch > 0 ? "baixo" : "cima";
  $("yaw").textContent = r.rel ? `${Math.round(r.rel.yaw)}° ${side}` : "—";
  $("pitch").textContent = r.rel ? `${Math.round(r.rel.pitch)}° ${vert}` : "—";
  $("roll").textContent = `${Math.round(r.roll)}°`;
  $("eyeDir").textContent = r.eyes === "centro" ? "Frente" : cap(r.eyes);
  $("mouth").textContent = r.mouthOpen ? "Aberta" : "Fechada";
  const att = state.attention.total > 0 ? Math.round((state.attention.center / state.attention.total) * 100) : 0;
  $("attention").textContent = `${att}%`;

  if (state.calibrating) alert.textContent = "Calibrando";
  else if (r.closedFor > 1500) {
    alert.textContent = `Olhos fechados ${(r.closedFor / 1000).toFixed(1)} s`;
    alert.classList.add("warn");
  } else if (Math.abs(r.roll) > 12) alert.textContent = "Cabeça inclinada";
  else alert.textContent = "Normal";
  drawReticle(true);
}

// Lista do painel: o que a IA identificou (últimos 20 s) + o que o detector vê ao vivo.
// Só recria o HTML quando a lista muda (assinatura), e usa textContent (sem HTML vindo da IA).
function renderObjectList(now) {
  const rows = [];
  const ai = state.aiObjects;
  if (ai && now - ai.at < 20000) for (const o of ai.items) rows.push([cap(o.nome), o.detalhe, "ia"]);
  const names = new Set(rows.map((r) => r[0].toLowerCase()));
  for (const o of state.objects) {
    const nome = OBJETOS_PT[o.name] || o.name;
    if (!names.has(nome)) {
      names.add(nome);
      rows.push([cap(nome), `ao vivo, ${Math.round(o.score * 100)}%`, "live"]);
    }
  }
  const signature = JSON.stringify(rows.map((r) => r[0] + r[2]));
  if (signature === state.objectsSignature) return;
  state.objectsSignature = signature;

  const ul = $("objects");
  ul.replaceChildren();
  if (!rows.length) {
    const li = document.createElement("li");
    li.className = "empty";
    li.textContent = "Mostre um objeto para a câmera.";
    ul.append(li);
    return;
  }
  for (const [nome, detalhe, src] of rows) {
    const li = document.createElement("li");
    li.className = src;
    const strong = document.createElement("strong");
    strong.textContent = nome;
    const span = document.createElement("span");
    span.textContent = detalhe;
    li.append(strong, span);
    ul.append(li);
  }
}

/** Ajusta o canvas à densidade da tela (nitidez em telas retina) e devolve contexto e tamanho em CSS px. */
function hiDpi(c) {
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth;
  const h = c.clientHeight;
  if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
    c.width = Math.round(w * dpr);
    c.height = Math.round(h * dpr);
  }
  const g = c.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { g, w, h };
}

/** Gráfico de linhas das 4 expressões nos últimos ~14 s; a expressão atual fica mais grossa. */
function drawTimeline() {
  const { g, w, h } = hiDpi($("timeline"));
  g.clearRect(0, 0, w, h);
  g.strokeStyle = "#25303c";
  g.lineWidth = 1;
  g.beginPath();
  for (const f of [0.25, 0.5, 0.75]) {
    g.moveTo(0, Math.round(h * f) + 0.5);
    g.lineTo(w, Math.round(h * f) + 0.5);
  }
  g.stroke();
  const step = w / (CFG.historyLength - 1);
  for (const k in state.history) {
    const data = state.history[k];
    g.strokeStyle = EMOTIONS[k].cor;
    g.lineWidth = k === state.emotion.value ? 2 : 1.25;
    g.beginPath();
    data.forEach((v, i) => {
      const x = w - (data.length - 1 - i) * step;
      const y = h - 2 - v * (h - 4);
      i ? g.lineTo(x, y) : g.moveTo(x, y);
    });
    g.stroke();
  }
}

/** Alvo do olhar: ponto azul que mostra para onde a pessoa olha (state.gaze, de -1 a 1). */
function drawReticle(active) {
  const { g, w, h } = hiDpi($("reticle"));
  const cx = w / 2;
  const cy = h / 2;
  const R = w / 2 - 6;
  g.clearRect(0, 0, w, h);
  g.strokeStyle = "#25303c";
  g.lineWidth = 1;
  g.beginPath();
  g.arc(cx, cy, R, 0, Math.PI * 2);
  g.moveTo(cx + R / 3, cy);
  g.arc(cx, cy, R / 3, 0, Math.PI * 2);
  g.moveTo(cx - R, cy);
  g.lineTo(cx + R, cy);
  g.moveTo(cx, cy - R);
  g.lineTo(cx, cy + R);
  g.stroke();
  if (!active) return;
  const x = cx + state.gaze.x * R;
  const y = cy + state.gaze.y * R;
  g.strokeStyle = "rgba(140, 207, 255, 0.35)";
  g.beginPath();
  g.moveTo(cx, cy);
  g.lineTo(x, y);
  g.stroke();
  g.fillStyle = "#8ccfff";
  g.shadowColor = "rgba(140, 207, 255, 0.9)";
  g.shadowBlur = 8;
  g.beginPath();
  g.arc(x, y, 4, 0, Math.PI * 2);
  g.fill();
  g.shadowBlur = 0;
}

// ---------- Registro de eventos ----------

/** Adiciona uma linha com horário no topo do registro (guarda as últimas 60). */
function log(text) {
  const list = $("log");
  const li = document.createElement("li");
  const time = document.createElement("time");
  time.textContent = new Date().toLocaleTimeString("pt-BR");
  li.append(time, document.createTextNode(text));
  list.prepend(li);
  while (list.children.length > 60) list.lastChild.remove();
}

// ---------- Voz ----------

// Escolhe uma voz em português do Brasil (as vozes carregam de forma assíncrona).
let ptVoice = null;
function pickVoice() {
  const voices = speechSynthesis.getVoices();
  ptVoice = voices.find((v) => v.lang === "pt-BR") || voices.find((v) => v.lang?.startsWith("pt")) || null;
}
if ("speechSynthesis" in window) {
  pickVoice();
  speechSynthesis.onvoiceschanged = pickVoice;
}

/**
 * Fala em voz alta (Web Speech API). Falas comuns respeitam um intervalo e não interrompem a IA;
 * `priority` (resposta da IA) interrompe o que estiver tocando e bloqueia as comuns até terminar.
 */
function speak(text, { priority = false } = {}) {
  if (!state.voice || !("speechSynthesis" in window)) return;
  const now = performance.now();
  if (!priority && (state.aiSpeaking || now - state.lastSpoken < CFG.speakGapMs)) return;
  state.lastSpoken = now;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = "pt-BR";
  if (ptVoice) u.voice = ptVoice;
  u.rate = 1.05;
  if (priority) {
    state.aiSpeaking = true;
    u.onend = u.onerror = () => (state.aiSpeaking = false);
  }
  speechSynthesis.speak(u);
}

// ---------- IA (Gemini via /api/analyze) ----------

/** Foto do vídeo limpo (sem desenhos), espelhada e reduzida a `maxWidth`, em JPEG base64. */
function captureJpeg(maxWidth) {
  const k = Math.min(1, maxWidth / video.videoWidth);
  const c = document.createElement("canvas");
  c.width = Math.round(video.videoWidth * k);
  c.height = Math.round(video.videoHeight * k);
  const g = c.getContext("2d");
  g.translate(c.width, 0);
  g.scale(-1, 1); // espelhado: a esquerda da imagem é a esquerda da pessoa
  g.drawImage(video, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.8).split(",")[1];
}

/** Leituras locais enviadas junto com a foto, para a IA comentar com mais precisão. */
function aiContext() {
  const r = state.current;
  return {
    emocao: r?.emotion,
    direcao: r?.direction,
    cabeca: r?.head,
    olhos: r?.eyes,
    piscadas: state.blinks,
    rostos: Number($("faces").textContent),
    boca: r ? (r.mouthOpen ? "aberta" : "fechada") : undefined,
    inclinacao: r?.roll,
    gesto: state.hands[0]?.gesture,
    objetos: state.objects.map((o) => OBJETOS_PT[o.name] || o.name).join(", ").slice(0, 40) || undefined,
  };
}

/**
 * Envia uma foto ao /api/analyze e mostra o resultado (texto, voz, caixas na tela, lista).
 * @param {"objeto"|"cena"} mode  objeto = identificar o que está sendo mostrado; cena = descrição geral.
 * @param {{auto?: boolean}} opts auto = disparado por watchForObjects (silencioso no cooldown).
 */
async function askAI(mode = "cena", { auto = false } = {}) {
  if (!state.running || state.aiBusy) return;
  const now = performance.now();
  const wait = CFG.aiCooldownMs - (now - state.lastAiAt);
  const out = $("aiText");
  if (wait > 0) {
    if (!auto) out.textContent = `Aguarde ${Math.ceil(wait / 1000)} s para uma nova análise.`;
    return;
  }
  state.aiBusy = true;
  state.lastAiAt = now;
  state.lastAnalyzedThumb = state.thumb;
  $("btnAi").disabled = $("btnIdentify").disabled = true;
  $("aiModel").textContent = mode === "objeto" ? "Objetos" : "Cena";
  out.classList.remove("muted");
  out.classList.add("loading");
  out.textContent = mode === "objeto" ? "Identificando objetos" : "Analisando a cena";
  if (!auto) log(mode === "objeto" ? "Identificação de objetos pedida" : "Análise de cena pedida");
  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode, image: captureJpeg(CFG.aiImageWidth), context: aiContext() }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `Erro ${res.status}`);
    out.textContent = data.fala || "A IA não retornou descrição desta vez.";
    if (data.provider) $("aiModel").textContent = data.provider;
    state.aiObjects = { items: data.objetos || [], at: performance.now() };
    state.objectsSignature = "";
    log(
      data.objetos?.length
        ? `IA identificou: ${data.objetos.map((o) => o.nome).join(", ")}`
        : "IA não encontrou objetos em destaque",
    );
    speak(data.fala, { priority: true });
  } catch (err) {
    out.textContent = err.message || "A análise falhou. Tente de novo.";
    log(`Falha na análise: ${err.message || "erro desconhecido"}`);
    // Em erro, espera mais antes de tentar sozinho de novo (sem desligar o modo automático).
    if (auto) state.lastAiAt = performance.now() + 15000;
  } finally {
    out.classList.remove("loading");
    state.aiBusy = false;
    $("btnAi").disabled = $("btnIdentify").disabled = false;
  }
}

/** Liga/desliga a identificação automática (tecla A). */
function toggleAutoObjects() {
  state.autoObjects = !state.autoObjects;
  $("btnAuto").setAttribute("aria-pressed", state.autoObjects);
  state.lastAnalyzedThumb = null;
  log(state.autoObjects ? "Identificação automática ligada" : "Identificação automática desligada");
}

// ---------- Gravação e foto ----------

/** Grava o canvas (vídeo + anotações) com MediaRecorder; ao parar, baixa o arquivo .webm/.mp4. */
function toggleRecord() {
  if (state.recorder) {
    state.recorder.stop();
    return;
  }
  const mime =
    ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"].find((m) =>
      MediaRecorder.isTypeSupported(m),
    ) || "";
  const rec = new MediaRecorder(canvas.captureStream(30), mime ? { mimeType: mime } : undefined);
  state.chunks = [];
  rec.ondataavailable = (e) => e.data.size && state.chunks.push(e.data);
  rec.onstop = () => {
    const type = rec.mimeType || "video/webm";
    download(new Blob(state.chunks, { type }), `leitor-de-expressoes-${stamp()}.${type.includes("mp4") ? "mp4" : "webm"}`);
    state.recorder = null;
    $("btnRec").classList.remove("recording");
    $("recLabel").textContent = "Gravar";
    log("Gravação salva");
  };
  rec.start(1000);
  state.recorder = rec;
  state.recStartedAt = performance.now();
  $("btnRec").classList.add("recording");
  $("recLabel").textContent = "Parar";
  log("Gravação iniciada");
}

/** Baixa um PNG do quadro atual com as anotações. */
function snapshot() {
  canvas.toBlob((blob) => blob && download(blob, `leitor-de-expressoes-${stamp()}.png`), "image/png");
  log("Foto salva");
}

function download(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

// Utilitários: carimbo de data para nomes de arquivo, limite numérico e inicial maiúscula.
const stamp = () => new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const cap = (t) => (t ? t[0].toUpperCase() + t.slice(1) : t);

// ---------- Botões e atalhos ----------

/** Inverte um booleano de state e reflete no aria-pressed do botão. */
function toggle(key, id, label) {
  state[key] = !state[key];
  $(id).setAttribute("aria-pressed", state[key]);
  log(`${label} ${state[key] ? "ligada" : "desligada"}`);
}
const toggleHands = () => {
  toggle("showHands", "btnHands", "Leitura das mãos");
  if (!state.showHands) state.hands = [];
};
const toggleVoice = () => {
  toggle("voice", "btnVoice", "Voz");
  if (!state.voice) speechSynthesis?.cancel();
};

$("btnCalib").addEventListener("click", startCalibration);
$("btnHands").addEventListener("click", toggleHands);
$("btnVoice").addEventListener("click", toggleVoice);
$("btnRec").addEventListener("click", toggleRecord);
$("btnShot").addEventListener("click", snapshot);
$("btnAuto").addEventListener("click", toggleAutoObjects);
$("btnAi").addEventListener("click", () => askAI("cena"));
$("btnIdentify").addEventListener("click", () => askAI("objeto"));

// Atalhos de teclado (ignorados com Ctrl/Alt/Cmd para não brigar com os do navegador).
document.addEventListener("keydown", (e) => {
  if (!state.running || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
  const actions = {
    c: startCalibration,
    h: toggleHands,
    v: toggleVoice,
    r: toggleRecord,
    f: snapshot,
    i: () => askAI("objeto"),
    a: toggleAutoObjects,
    " ": () => askAI("cena"),
  };
  const fn = actions[e.key.toLowerCase()];
  if (fn) {
    e.preventDefault();
    fn();
  }
});
