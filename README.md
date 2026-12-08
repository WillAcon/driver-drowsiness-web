# Driver Drowsiness Detector · Web

Versión **web experimental** del detector de somnolencia. El navegador captura
la cámara y calcula los landmarks faciales con MediaPipe Tasks for Web; el
servidor Python recibe solo 24 puntos por frame, ejecuta las métricas y la
máquina de estados, y devuelve el reporte. **No se sube video.**

> ⚠️ Herramienta académica y experimental. No es un dispositivo médico ni un
> sistema certificado de seguridad vial.

- App de escritorio: <https://github.com/WillAcon/driver-drowsiness>
- Esta versión: <https://github.com/WillAcon/driver-drowsiness-web>

## Arquitectura

```text
Navegador
  getUserMedia ──► MediaPipe Tasks Vision (WASM) ──► 24 landmarks
       │                                              │
       │ WebSocket /ws (JSON)                         │
       ▼                                              ▼
FastAPI (Python 3.12)
  ├─ EAR, MAR, PERCLOS, pose de cabeza  (núcleo reutilizado)
  ├─ DrowsinessDetector: NORMAL / WARNING / DROWSY / UNKNOWN
  ├─ Calibración por conexión
  └─ Sesiones JSONL + CSV en /data/sessions
```

| Parte | Dónde se ejecuta | Qué hace |
|---|---|---|
| Captura y landmarks | Navegador | `getUserMedia` + MediaPipe WASM |
| Métricas y estados | Servidor | Python, mismo núcleo que la app de escritorio |
| Alertas | Navegador | WebAudio, cooldown de 3 s |
| Persistencia | Servidor | Solo métricas, sin imágenes |

## Endpoints

| Ruta | Descripción |
|---|---|
| `GET /` | Cliente web |
| `GET /health` | Estado, versión y disponibilidad del modelo |
| `GET /static/*` | JS, CSS y bundle de MediaPipe |
| `GET /models/face_landmarker.task` | Modelo para el navegador |
| `WS /ws` | Landmarks → reporte |

## Ejecución local

Requisitos: Python **3.11/3.12** y una cámara. La cámara del navegador exige
`https://` o `localhost`.

```bash
cd driver-drowsiness-web
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python scripts/download_model.py
python scripts/vendor_mediapipe_web.py
uvicorn web.backend.app:app --reload --port 8000
```

Abre <http://localhost:8000>, pulsa **Activar cámara** y permite el acceso.

Pruebas y calidad:

```bash
pytest
ruff check .
mypy src web
```

## Docker

```bash
docker build -t driver-drowsiness-web .
docker run --rm -p 8000:8000 \
  -v "$PWD/data:/data" \
  driver-drowsiness-web
```

El Dockerfile descarga el modelo y los assets de MediaPipe durante el build. No
incluye cámara: la captura ocurre en el navegador.

## Despliegue en Coolify

1. **New Resource → Application → GitHub** y elige
   `WillAcon/driver-drowsiness-web`, rama `main`.
2. **Build Pack:** `Dockerfile`.
3. **Port:** `8000`. **Healthcheck:** `/health`.
4. **Domain:** tu dominio; activa HTTPS (obligatorio para la cámara).
5. **Persistent Storage:** volumen en `/data`.
6. **Environment variables:**

```env
DROWSINESS_CONFIG=/app/config/settings.yaml
DROWSINESS_SESSION_DIR=/data/sessions
WEB_ALLOWED_ORIGINS=https://drowsy.tudominio.com
PORT=8000
```

7. **Auto deploy:** activa el webhook de la rama `main`.

Notas:

- Usa **1 réplica** al inicio: el estado de cada usuario vive en su conexión
  WebSocket. Para escalar horizontalmente haría falta Redis o mover el estado al
  cliente.
- Coolify/Traefik gestiona TLS y WebSocket. Si ves cortes, aumenta el timeout
  de lectura del proxy.
- El contenedor corre como usuario sin privilegios; si usas un bind mount en
  `/data`, asegúrate de que sea escribible (UID 10001).
- Sin volumen, las sesiones se pierden al recrear el contenedor.

## Protocolo WebSocket

Cliente → servidor:

```json
{"type": "landmarks", "width": 1280, "height": 720,
 "points": [[0.45, 0.32, -0.01], "... 24 puntos ..."]}
{"type": "no_face"}
{"type": "calibrate_start"}
{"type": "calibrate_cancel"}
{"type": "reset"}
{"type": "ping"}
```

Servidor → cliente:

```json
{"type": "hello", "session_id": "...", "threshold": 0.21, "calibration": {...}}
{"type": "report", "state": "NORMAL", "reasons": [], "ear": 0.31,
 "perclos": 0.04, "blink_count": 12, "pitch": 2.1, "yaw": -1.0,
 "calibration": null, "threshold": 0.21}
{"type": "calibration_started", "phase": "open"}
{"type": "calibration_done", "threshold": 0.22}
{"type": "error", "message": "..."}
```

Los 24 índices están en `web/backend/protocol.py` y en `web/static/app.js`.
Los timestamps los asigna el servidor.

## Configuración

Se reutiliza `config/settings.yaml`. Variables específicas de la web:

| Variable | Por defecto | Efecto |
|---|---|---|
| `DROWSINESS_CONFIG` | `config/settings.yaml` | Configuración YAML |
| `DROWSINESS_SESSION_DIR` | `sessions` | Carpeta de sesiones |
| `WEB_ALLOWED_ORIGINS` | vacío | Orígenes permitidos para WebSocket |
| `WEB_STATIC_DIR` | `web/static` | Assets del cliente |
| `PORT` / `HOST` | `8000` / `0.0.0.0` | Servidor |

## Privacidad

- El video nunca sale del dispositivo.
- Solo viajan 24 puntos faciales por frame (~300–1500 bytes).
- El servidor guarda métricas por sesión (JSONL/CSV), no imágenes ni landmarks.
- `session.log_events: false` desactiva el registro.
- Aun así, los puntos faciales son datos biométricos: informa y pide
  consentimiento antes de usarlo con personas reales.

## Limitaciones

- El PERCLOS implementado es un proxy por tiempo con ojos cerrados, no el P80
  clínico.
- La calibración es por conexión: al recargar hay que repetirla.
- La inferencia ocurre en el cliente; móviles modestos pueden bajar de 30 FPS.
- Un servidor con 1 réplica no comparte estado entre conexiones.
- Los umbrales son experimentales y requieren validación.

## Licencia

MIT. Ver `LICENSE` y `NOTICE`. MediaPipe Tasks Vision, el modelo FaceLandmarker,
OpenCV, NumPy, PyYAML, FastAPI y Uvicorn mantienen sus licencias originales.
