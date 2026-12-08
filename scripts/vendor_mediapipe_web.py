#!/usr/bin/env python3
"""Vendor the MediaPipe Tasks Vision web bundle used by the browser client.

The package is downloaded once from the npm registry, verified with a pinned
SHA-256 checksum and extracted into ``web/static/vendor``. The assets are not
versioned in Git; Docker builds and local setups run this script.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "web" / "static" / "vendor"

VERSION = "1.3.0"
TARBALL_URL = f"https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-{VERSION}.tgz"
EXPECTED_SHA256 = "3cd0ef3e0e24d772580eb79c021c971d6efa0f8406bd72ae0c5b46acc9209e7a"

_ALLOWED_PREFIXES = (
    "package/vision_bundle.mjs",
    "package/wasm/",
    "package/LICENSE",
    "package/NOTICE",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_members(archive: tarfile.TarFile) -> list[tarfile.TarInfo]:
    members = []
    for member in archive.getmembers():
        if not member.isfile() or not member.name.startswith(_ALLOWED_PREFIXES):
            continue
        if ".." in Path(member.name).parts:
            continue
        members.append(member)
    return members


def vendor(output: Path = DEFAULT_OUTPUT, *, force: bool = False) -> Path:
    marker = output / "vision_bundle.mjs"
    if marker.is_file() and not force:
        print(f"Los assets ya existen en {output} (usa --force para reemplazarlos)")
        return output

    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="mediapipe-web-") as tmp:
        tarball = Path(tmp) / "tasks-vision.tgz"
        print(f"Descargando {TARBALL_URL}")
        try:
            urllib.request.urlretrieve(TARBALL_URL, tarball)  # URL fija y verificada
        except (urllib.error.URLError, OSError) as exc:
            raise SystemExit(f"Error de descarga: {exc}") from exc

        checksum = _sha256(tarball)
        if checksum != EXPECTED_SHA256:
            raise SystemExit(
                "Checksum inválido para el paquete web. "
                f"Esperado {EXPECTED_SHA256}, obtenido {checksum}."
            )

        with tarfile.open(tarball, "r:gz") as archive:
            members = _safe_members(archive)
            if not any(m.name.endswith("vision_bundle.mjs") for m in members):
                raise SystemExit("El paquete no contiene vision_bundle.mjs")
            try:
                archive.extractall(tmp, members=members, filter="data")
            except TypeError:  # Python 3.11 sin filtro
                archive.extractall(tmp, members=members)

        package = Path(tmp) / "package"
        shutil.copy2(package / "vision_bundle.mjs", output / "vision_bundle.mjs")
        shutil.copytree(package / "wasm", output / "wasm")
        for name in ("LICENSE", "NOTICE"):
            source = package / name
            if source.is_file():
                shutil.copy2(source, output / name)

    print(f"MediaPipe Tasks Vision {VERSION} instalado en {output}")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    vendor(args.output, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
