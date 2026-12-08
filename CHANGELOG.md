# Changelog

## [0.1.0] - 2026-12-08

### Añadido

- Versión web independiente: FastAPI + WebSocket + cliente de navegador.
- Núcleo reutilizado desde `driver-drowsiness`: métricas, analizadores, pose,
  estados, calibración y sesiones.
- Captura e inferencia de landmarks en el navegador con MediaPipe Tasks Vision
  (WASM); el servidor recibe solo 24 puntos por frame.
- Protocolo WebSocket validado: landmarks, ausencia de rostro, calibración,
  reset y ping.
- Calibración guiada por conexión con umbral EAR y referencia neutra de cabeza.
- Sesiones por conexión en JSONL + CSV (sin imágenes) en un volumen.
- HUD web con estado, métricas, banner de alerta, sonido WebAudio y controles.
- Dockerfile de producción para Coolify, healthcheck, usuario sin privilegios y
  descarga verificada del modelo y de los assets web.
- Scripts `download_model.py` y `vendor_mediapipe_web.py`.
- Pruebas del protocolo, sesión web y endpoints/WebSocket.
