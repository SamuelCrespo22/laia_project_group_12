"""Install a verified local copy of the baseline using read-only MLflow requests."""

import argparse
import json
import os
import tempfile
from pathlib import Path
from urllib.parse import quote

import requests
import yaml
from filelock import FileLock

from scripts.ingest_bts import sha256
from src.api.period import verify_bundle

MODEL = "laia-delay-severity"
ALIAS = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "configs/config.yaml").read_text()
)["mlflow"]["historical_import"]["baseline_alias"]


def synchronize(url, root, session, *, name=MODEL, version=None):
    host = url.rstrip("/")
    endpoint = (
        "model-versions/get" if version is not None else "registered-models/alias"
    )
    selection = {"version": version} if version is not None else {"alias": ALIAS}
    response = session.get(
        host + "/api/2.0/mlflow/" + endpoint,
        params={"name": name, **selection},
        timeout=(5, 30),
    )
    response.raise_for_status()
    release = response.json()["model_version"]
    if version is not None and str(release["version"]) != version:
        raise ValueError("Registry returned an unexpected model version")
    version = str(release["version"])
    (digest,) = [
        tag["value"] for tag in release["tags"] if tag["key"] == "bundle_sha256"
    ]
    if (
        not version.isdecimal()
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ValueError("Invalid registry version or bundle digest")
    if release["status"] != "READY" or not release["source"].startswith(
        "mlflow-artifacts:/"
    ):
        raise ValueError("Expected a ready baseline with proxied MLflow artifacts")
    prefix = release["source"].split(":/", 1)[1].strip("/") + "/artifacts/bundle/"
    directory = f"{version}-{digest}"
    root.mkdir(parents=True, exist_ok=True)
    target = root / directory
    with (
        FileLock(str(root / ".sync.lock"), timeout=120),
        tempfile.TemporaryDirectory(dir=root) as staging,
    ):
        stage = Path(staging)
        bundle = stage / "bundle"
        bundle.mkdir()

        def download(name):
            path = (bundle / name).resolve()
            if name.startswith("/") or not path.is_relative_to(bundle.resolve()):
                raise ValueError("Unsafe bundle artifact path")
            path.parent.mkdir(parents=True, exist_ok=True)
            endpoint = (
                host
                + "/api/2.0/mlflow-artifacts/artifacts/"
                + quote(prefix + name, safe="/")
            )
            with session.get(endpoint, stream=True, timeout=(5, 120)) as data:
                data.raise_for_status()
                with path.open("wb") as target_file:
                    for chunk in data.iter_content(1024**2):
                        target_file.write(chunk)

        if not target.exists():
            download("manifest.json")
            if sha256(bundle / "manifest.json") != digest:
                raise ValueError(
                    "Registry digest does not match the downloaded manifest"
                )
            manifest = json.loads((bundle / "manifest.json").read_bytes())
            for name in manifest["files"]:
                download(name)
            verify_bundle(bundle, digest)
            bundle.rename(target)
        else:
            verify_bundle(target, digest)
        pointer = stage / "current.json"
        pointer.write_text(
            json.dumps(
                {"version": version, "bundle_sha256": digest, "directory": directory}
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(pointer, root / "current.json")
    return version


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", default=MODEL)
    parser.add_argument(
        "--version",
        help="Install this immutable registry version instead of resolving the baseline alias",
    )
    args = parser.parse_args(argv)
    if not args.tracking_uri:
        parser.error("--tracking-uri or MLFLOW_TRACKING_URI is required")
    with requests.Session() as session:
        version = synchronize(
            args.tracking_uri,
            args.output,
            session,
            name=args.name,
            version=args.version,
        )
        print(f"Installed baseline version {version}")


if __name__ == "__main__":
    main()
