// Browser client: camera capture + MediaPipe landmarks in the browser,
// temporal metrics and state evaluation on the Python server.
import { FaceLandmarker, FilesetResolver } from '/static/vendor/vision_bundle.mjs';

const LANDMARK_IDS = [
  // Left eye
  33, 160, 158, 133, 153, 144,
  // Right eye
  263, 387, 385, 362, 380, 373,
  // Mouth
  78, 308, 13, 14, 82, 87, 312, 317,
  // Head pose extras
  1, 152, 61, 291,
];
const LEFT_EYE = [33, 160, 158, 133, 153, 144];
const RIGHT_EYE = [263, 387, 385, 362, 380, 373];
const MODEL_URL = '/models/face_landmarker.task';
const WASM_PATH = '/static/vendor/wasm';
const TARGET_FPS = 30;
const NO_FACE_INTERVAL_MS = 250;

const STATE_LABELS = {
  NORMAL: 'NORMAL',
  WARNING: 'ADVERTENCIA',
  DROWSY: 'SOMNOLENCIA',
  UNKNOWN: 'SIN DATOS',
};
const REASON_LABELS = {
  eye_closure: 'cierre ocular',
  perclos_warning: 'PERCLOS elevado',
  perclos_drowsy: 'PERCLOS alto',
  yawn: 'bostezo',
  head_down: 'cabeza abajo',
  no_face: 'sin rostro',
  face_lost: 'rostro perdido',
  simulation: 'simulación',
};

const $ = (id) => document.getElementById(id);
const els = {
  video: $('video'),
  canvas: $('overlay'),
  placeholder: $('placeholder'),
  startBtn: $('start-btn'),
  stopBtn: $('stop-btn'),
  calibrateBtn: $('calibrate-btn'),
  resetBtn: $('reset-btn'),
  connDot: $('conn-dot'),
  connText: $('conn-text'),
  fpsText: $('fps-text'),
  sessionId: $('session-id'),
  stateCard: $('state-card'),
  stateValue: $('state-value'),
  stateReasons: $('state-reasons'),
  ear: $('metric-ear'),
  threshold: $('metric-threshold'),
  perclos: $('metric-perclos'),
  closed: $('metric-closed'),
  blinks: $('metric-blinks'),
  blinkRate: $('metric-blink-rate'),
  yawns: $('metric-yawns'),
  pitch: $('metric-pitch'),
  yaw: $('metric-yaw'),
  banner: $('banner'),
  calibrationOverlay: $('calibration-overlay'),
  calibrationStep: $('calibration-step'),
  calibrationHint: $('calibration-hint'),
  calibrationFill: $('calibration-bar-fill'),
  calibrationStatus: $('calibration-status'),
  permissionHint: $('permission-hint'),
  toast: $('toast'),
};

let socket = null;
let landmarker = null;
let stream = null;
let running = false;
let animationId = null;
let lastVideoTime = -1;
let lastSentAt = 0;
let lastNoFaceAt = 0;
let fps = 0;
let fpsFrames = 0;
let fpsWindowStart = performance.now();

let threshold = 0.21;
let alertCooldown = 3.0;
let lastAlertAt = 0;
let audioContext = null;

let calibrationActive = false;
let calibrationDurations = { open: 4, closed: 3, neutral: 3 };
let toastTimer = null;

const ctx = els.canvas.getContext('2d');

// --------------------------------------------------------------------------
// Startup and shutdown
// --------------------------------------------------------------------------

els.startBtn.addEventListener('click', () => start());
els.stopBtn.addEventListener('click', () => stop());
els.calibrateBtn.addEventListener('click', () => {
  if (!socket || socket.readyState !== WebSocket.OPEN) return;
  send({ type: calibrationActive ? 'calibrate_cancel' : 'calibrate_start' });
});
els.resetBtn.addEventListener('click', () => send({ type: 'reset' }));
window.addEventListener('beforeunload', () => stop());
document.addEventListener('visibilitychange', () => {
  if (document.hidden && running) stop();
});

async function start() {
  if (running) return;
  els.startBtn.disabled = true;
  els.permissionHint.textContent = 'Solicitando permiso de cámara…';

  try {
    ensureAudio();
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: 'user',
      },
      audio: false,
    });
    els.video.srcObject = stream;
    await els.video.play();

    els.permissionHint.textContent = 'Cargando modelo facial (3.6 MB)…';
    const fileset = await FilesetResolver.forVisionTasks(WASM_PATH);
    landmarker = await FaceLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: MODEL_URL, delegate: 'CPU' },
      runningMode: 'VIDEO',
      numFaces: 1,
      outputFaceBlendshapes: false,
      outputFacialTransformationMatrixes: false,
    });

    connectSocket();
    running = true;
    els.placeholder.hidden = true;
    els.stopBtn.disabled = false;
    els.calibrateBtn.disabled = false;
    els.resetBtn.disabled = false;
    els.permissionHint.textContent = '';
    lastVideoTime = -1;
    loop();
  } catch (error) {
    console.error(error);
    showToast(describeCameraError(error), 'error');
    stop();
  }
}

function stop() {
  running = false;
  if (animationId !== null) {
    cancelAnimationFrame(animationId);
    animationId = null;
  }
  if (socket) {
    socket.onclose = null;
    socket.close();
    socket = null;
  }
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
  if (landmarker) {
    landmarker.close();
    landmarker = null;
  }
  els.video.srcObject = null;
  els.canvas.getContext('2d').clearRect(0, 0, els.canvas.width, els.canvas.height);
  els.placeholder.hidden = false;
  els.startBtn.disabled = false;
  els.stopBtn.disabled = true;
  els.calibrateBtn.disabled = true;
  els.resetBtn.disabled = true;
  els.calibrateBtn.textContent = 'Calibrar';
  els.banner.hidden = true;
  els.calibrationOverlay.hidden = true;
  calibrationActive = false;
  setConnection(false);
  setState('UNKNOWN', []);
  els.permissionHint.textContent = 'La cámara requiere HTTPS o localhost.';
}

// --------------------------------------------------------------------------
// WebSocket
// --------------------------------------------------------------------------

function connectSocket() {
  const protocol = location.protocol === 'https:' ? 'wss' : 'ws';
  socket = new WebSocket(`${protocol}://${location.host}/ws`);
  socket.onopen = () => setConnection(true);
  socket.onclose = () => {
    setConnection(false);
    if (running) {
      showToast('Conexión con el servidor perdida. Pulsa Detener y vuelve a intentar.', 'error');
      els.calibrateBtn.disabled = true;
    }
  };
  socket.onerror = () => setConnection(false);
  socket.onmessage = (event) => {
    try {
      handleServerMessage(JSON.parse(event.data));
    } catch (error) {
      console.error('Mensaje inválido del servidor', error);
    }
  };
}

function send(payload) {
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify(payload));
  }
}

function handleServerMessage(message) {
  switch (message.type) {
    case 'hello':
      threshold = message.threshold ?? threshold;
      alertCooldown = message.alert_cooldown_seconds ?? alertCooldown;
      if (message.calibration) {
        calibrationDurations = {
          open: message.calibration.open_seconds,
          closed: message.calibration.closed_seconds,
          neutral: message.calibration.neutral_seconds,
        };
      }
      els.sessionId.textContent = message.session_id ?? '—';
      els.threshold.textContent = `umbral ${threshold.toFixed(3)}`;
      if (!message.model_available) {
        showToast('El modelo facial no está en el servidor.', 'error');
      }
      break;
    case 'report':
      updateReport(message);
      break;
    case 'calibration_started':
      calibrationActive = true;
      els.calibrateBtn.textContent = 'Cancelar calibración';
      els.calibrationStatus.textContent = 'Sigue las indicaciones sobre el video.';
      break;
    case 'calibration_done':
      calibrationActive = false;
      els.calibrateBtn.textContent = 'Calibrar';
      els.calibrationOverlay.hidden = true;
      threshold = message.threshold ?? threshold;
      els.threshold.textContent = `umbral ${threshold.toFixed(3)}`;
      els.calibrationStatus.textContent = `Calibración completada. Umbral EAR ${threshold.toFixed(3)}.`;
      showToast(`Calibración completada (umbral ${threshold.toFixed(3)})`, 'ok');
      break;
    case 'calibration_failed':
      calibrationActive = false;
      els.calibrateBtn.textContent = 'Calibrar';
      els.calibrationOverlay.hidden = true;
      els.calibrationStatus.textContent = 'Calibración descartada. Inténtalo de nuevo.';
      showToast(`Calibración descartada: ${message.message}`, 'error');
      break;
    case 'calibration_cancelled':
      calibrationActive = false;
      els.calibrateBtn.textContent = 'Calibrar';
      els.calibrationOverlay.hidden = true;
      els.calibrationStatus.textContent = 'Calibración cancelada.';
      break;
    case 'reset':
      calibrationActive = false;
      els.calibrateBtn.textContent = 'Calibrar';
      threshold = message.threshold ?? threshold;
      els.threshold.textContent = `umbral ${threshold.toFixed(3)}`;
      els.calibrationStatus.textContent = 'Calibración restablecida.';
      showToast('Calibración restablecida', 'ok');
      break;
    case 'error':
      showToast(message.message, 'error');
      break;
    default:
      break;
  }
}

// --------------------------------------------------------------------------
// Detection loop
// --------------------------------------------------------------------------

function loop() {
  if (!running) return;
  animationId = requestAnimationFrame(loop);

  if (!landmarker || !els.video.videoWidth) return;
  if (els.video.currentTime === lastVideoTime) return;
  lastVideoTime = els.video.currentTime;

  const now = performance.now();
  if (now - lastSentAt < 1000 / TARGET_FPS) return;
  lastSentAt = now;

  let result;
  try {
    result = landmarker.detectForVideo(els.video, now);
  } catch (error) {
    console.error('Error de detección', error);
    return;
  }

  prepareCanvas();
  drawVideo();

  const face = result.faceLandmarks && result.faceLandmarks[0];
  if (face) {
    drawLandmarks(face);
    sendLandmarks(face);
  } else if (now - lastNoFaceAt > NO_FACE_INTERVAL_MS) {
    lastNoFaceAt = now;
    send({ type: 'no_face' });
    setState('UNKNOWN', ['no_face']);
  }

  fpsFrames += 1;
  if (now - fpsWindowStart >= 1000) {
    fps = Math.round((fpsFrames * 1000) / (now - fpsWindowStart));
    fpsFrames = 0;
    fpsWindowStart = now;
    els.fpsText.textContent = `${fps} FPS`;
  }
}

function sendLandmarks(face) {
  const points = LANDMARK_IDS.map((index) => {
    const point = face[index];
    return point ? [point.x, point.y, point.z] : [0, 0, 0];
  });
  send({
    type: 'landmarks',
    width: els.video.videoWidth,
    height: els.video.videoHeight,
    points,
  });
}

// --------------------------------------------------------------------------
// Canvas
// --------------------------------------------------------------------------

function prepareCanvas() {
  if (els.canvas.width !== els.video.videoWidth) {
    els.canvas.width = els.video.videoWidth;
    els.canvas.height = els.video.videoHeight;
  }
}

function drawVideo() {
  const { width, height } = els.canvas;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.drawImage(els.video, 0, 0, width, height);
}

function drawLandmarks(face) {
  const { width, height } = els.canvas;
  ctx.fillStyle = 'rgba(80, 235, 160, 0.9)';
  for (const point of face) {
    ctx.fillRect(point.x * width, point.y * height, 1.4, 1.4);
  }
  drawEye(LEFT_EYE, face, '#ffd34d', width, height);
  drawEye(RIGHT_EYE, face, '#ff6bd6', width, height);
}

function drawEye(indices, face, color, width, height) {
  ctx.beginPath();
  indices.forEach((index, position) => {
    const point = face[index];
    if (!point) return;
    const x = point.x * width;
    const y = point.y * height;
    if (position === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.closePath();
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.stroke();
}

// --------------------------------------------------------------------------
// UI state
// --------------------------------------------------------------------------

function updateReport(report) {
  setState(report.state, report.reasons || []);

  els.ear.textContent = report.ear == null ? '—' : report.ear.toFixed(3);
  els.perclos.textContent = `${(report.perclos * 100).toFixed(1)} %`;
  els.closed.textContent = `${report.eye_closed_seconds.toFixed(1)} s`;
  els.blinks.textContent = String(report.blink_count);
  els.blinkRate.textContent = `${report.blink_rate.toFixed(1)} /min`;
  els.yawns.textContent = String(report.yawn_count);
  els.pitch.textContent =
    report.pitch == null ? '—' : `${report.pitch > 0 ? '+' : ''}${report.pitch.toFixed(0)}°`;
  els.yaw.textContent =
    report.yaw == null ? 'yaw —' : `yaw ${report.yaw > 0 ? '+' : ''}${report.yaw.toFixed(0)}°`;

  if (report.calibration) {
    showCalibration(report.calibration);
  } else if (!calibrationActive) {
    els.calibrationOverlay.hidden = true;
  }

  const drowsy = report.state === 'DROWSY' && !calibrationActive;
  els.banner.hidden = !drowsy;
  if (drowsy) {
    maybeBeep();
  }
}

function setState(state, reasons) {
  const key = state.toLowerCase();
  els.stateCard.className = `state-card state-${key}`;
  els.stateValue.textContent = STATE_LABELS[state] || state;
  const readable = (reasons || [])
    .map((reason) => REASON_LABELS[reason] || reason)
    .join(' · ');
  els.stateReasons.textContent = readable || (state === 'NORMAL' ? 'sin señales' : '—');
}

function showCalibration(calibration) {
  const labels = {
    open: 'Fase 1/3 · Ojos abiertos',
    closed: 'Fase 2/3 · Ojos cerrados',
    neutral: 'Fase 3/3 · Cabeza neutra',
  };
  const hints = {
    open: 'Mira al frente y mantén los ojos abiertos.',
    closed: 'Cierra los ojos con suavidad.',
    neutral: 'Mira al frente en tu postura natural.',
  };
  const phase = calibration.phase;
  const total = calibrationDurations[phase] || 1;
  const remaining = Math.max(0, calibration.remaining || 0);
  const elapsed = Math.min(1, Math.max(0, 1 - remaining / total));

  els.calibrationOverlay.hidden = false;
  els.calibrationStep.textContent = labels[phase] || 'Calibración';
  els.calibrationHint.textContent = `${hints[phase] || ''} (${remaining.toFixed(1)} s)`;
  els.calibrationFill.style.width = `${(elapsed * 100).toFixed(1)}%`;
}

function setConnection(online) {
  els.connDot.classList.toggle('online', online);
  els.connText.textContent = online ? 'Conectado' : 'Sin conexión';
  if (!online) {
    els.sessionId.textContent = '—';
  }
}

function showToast(message, type = '') {
  els.toast.textContent = message;
  els.toast.className = `toast ${type}`.trim();
  els.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    els.toast.hidden = true;
  }, 6000);
}

function describeCameraError(error) {
  if (error?.name === 'NotAllowedError') {
    return 'Permiso de cámara denegado. Concédelo en el navegador y recarga.';
  }
  if (error?.name === 'NotFoundError') {
    return 'No se encontró ninguna cámara.';
  }
  if (error?.name === 'NotReadableError') {
    return 'La cámara está en uso por otra aplicación.';
  }
  if (error?.name === 'SecurityError') {
    return 'La cámara requiere HTTPS o localhost.';
  }
  return `No se pudo iniciar la cámara: ${error?.message || error}`;
}

// --------------------------------------------------------------------------
// Audio
// --------------------------------------------------------------------------

function ensureAudio() {
  if (!audioContext) {
    const AudioCtor = window.AudioContext || window.webkitAudioContext;
    if (AudioCtor) audioContext = new AudioCtor();
  }
  if (audioContext && audioContext.state === 'suspended') {
    audioContext.resume();
  }
}

function maybeBeep() {
  const now = performance.now() / 1000;
  if (now - lastAlertAt < alertCooldown) return;
  lastAlertAt = now;
  beep();
}

function beep() {
  if (!audioContext) return;
  const start = audioContext.currentTime;
  [880, 660].forEach((frequency, index) => {
    const oscillator = audioContext.createOscillator();
    const gain = audioContext.createGain();
    const offset = index * 0.22;
    oscillator.type = 'sine';
    oscillator.frequency.value = frequency;
    gain.gain.setValueAtTime(0.0001, start + offset);
    gain.gain.exponentialRampToValueAtTime(0.28, start + offset + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, start + offset + 0.18);
    oscillator.connect(gain).connect(audioContext.destination);
    oscillator.start(start + offset);
    oscillator.stop(start + offset + 0.2);
  });
}

// Autostart for kiosks and end-to-end tests.
if (new URLSearchParams(location.search).get('autostart') === '1') {
  window.addEventListener('load', () => start());
}
