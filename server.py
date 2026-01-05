import argparse
import hashlib
import json
import logging
import os
import re
import socketserver
import threading
import time
import wave
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any
import hmac


# -------------------------
# Configuration / Utilities
# -------------------------

USERNAME_SAFE_RE = re.compile(r"[^a-zA-Z0-9._-]+")

def safe_component(s: str, fallback: str = "unknown") -> str:
    """Sanitize a path component."""
    s = (s or "").strip()
    if not s:
        return fallback
    s = USERNAME_SAFE_RE.sub("_", s)
    s = s.strip("._-")
    return s or fallback

def safe_filename(name: str) -> str:
    """Sanitize filename."""
    base = os.path.basename(name or "")
    base = base.strip()
    if not base:
        base = "unknown_file"
    base = USERNAME_SAFE_RE.sub("_", base)
    return base[:200]  # keep it reasonable

def read_exact(rfile, n: int) -> bytes:
    """Read exactly n bytes from buffered stream."""
    data = bytearray()
    while len(data) < n:
        chunk = rfile.read(n - len(data))
        if not chunk:
            raise EOFError(f"Expected {n} bytes, got {len(data)} bytes before EOF")
        data.extend(chunk)
    return bytes(data)

def pbkdf2_hash_password(password: str, salt: bytes) -> str:
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return dk.hex()

def make_salt() -> bytes:
    return os.urandom(16)

def write_wav_silence(path: Path, seconds: float = 1.0, rate: int = 44100) -> None:
    """Generate a simple mono 16-bit PCM silence WAV file."""
    nframes = int(seconds * rate)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * nframes)

def run_step(cmd, *, cwd, log_path: Path, env=None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n\n===== RUN {datetime.now().isoformat()} =====\n")
        lf.write("CMD: " + " ".join(map(str, cmd)) + "\n")
        lf.flush()
        subprocess.run(cmd, cwd=str(cwd), env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)


# -------------------------
# Simple user database
# -------------------------

class UserDB:
    """
    JSON file user database:
    {
      "alice": {"salt": "...hex...", "hash": "...hex...", "created": 1234567890}
    }
    """
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._data: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if self.db_path.exists():
            try:
                self._data = json.loads(self.db_path.read_text(encoding="utf-8"))
            except Exception:
                logging.exception("Failed to load user DB; starting empty.")
                self._data = {}
        else:
            self._data = {}

    def _save(self) -> None:
        tmp = self.db_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=2), encoding="utf-8")
        tmp.replace(self.db_path)

    def register(self, username: str, password: str) -> bool:
        username = safe_component(username)
        if len(password) < 4:
            raise ValueError("Password too short.")
        with self._lock:
            if username in self._data:
                return False
            salt = make_salt()
            pw_hash = pbkdf2_hash_password(password, salt)
            self._data[username] = {
                "salt": salt.hex(),
                "hash": pw_hash,
                "created": int(time.time()),
            }
            self._save()
            return True

    def verify(self, username: str, password: str) -> bool:
        username = safe_component(username)
        with self._lock:
            rec = self._data.get(username)
            if not rec:
                return False
            salt = bytes.fromhex(rec["salt"])
            expected = rec["hash"]
            got = pbkdf2_hash_password(password, salt)
            return hmac.compare_digest(expected, got)


# -------------------------
# TCP Protocol Handler
# -------------------------

class HRTFRequestHandler(socketserver.StreamRequestHandler):
    """
    Protocol:
      - Client sends JSON line: {"action": "...", ...}\n
      - Server responds with JSON line: {"status":"ok|error", ...}\n
      - For upload_image:
          client sends JSON line: {"action":"upload_image","filename":"x.jpg","size":123}\n
          then sends 123 raw bytes immediately
          server saves file and responds with JSON line
      - For generate_hrtf_audio:
          server responds JSON line with sizes, then sends two WAV blobs back-to-back
    """

    server: "HRTFServer"

    def setup(self):
        super().setup()
        self.username = None
        self.current_model = None
        self.expected_images = None
        self.received_images = 0
        self.pipeline_started = False


    def send_json(self, obj: Dict[str, Any]) -> None:
        line = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
        self.wfile.write(line)
        self.wfile.flush()

    def read_json_line(self) -> Optional[Dict[str, Any]]:
        try:
            line = self.rfile.readline()
        except ConnectionResetError:
            return None  # treat as disconnect
        if not line:
            return None
        try:
            return json.loads(line.decode("utf-8").strip())
        except json.JSONDecodeError:
            self.send_json({"status": "error", "message": "Invalid JSON"})
            return {}
        
    def handle(self):
        peer = f"{self.client_address[0]}:{self.client_address[1]}"
        logging.info("Client connected: %s", peer)

        while True:
            req = self.read_json_line()
            if req is None:
                logging.info("Client disconnected: %s", peer)
                return
            if req == {}:
                # invalid JSON already replied with error
                continue

            action = req.get("action")
            logging.info("RX %s: %s", peer, req)

            try:
                if action in ("login", "register"):
                    self.handle_login_register(req)
                elif action == "start_reconstruction":
                    self.handle_start_reconstruction(req)
                elif action == "upload_image":
                    self.handle_upload_image(req)
                elif action == "end_image_upload":
                    self.handle_end_image_upload(req)
                elif action == "generate_hrtf_audio":
                    self.handle_generate_hrtf_audio(req)
                else:
                    self.send_json({"status": "error", "message": f"Unknown action: {action}"})
            except Exception as e:
                logging.exception("Handler error for %s action=%s", peer, action)
                self.send_json({"status": "error", "message": f"Server exception: {type(e).__name__}: {e}"})

    def ensure_authed(self) -> bool:
        if not self.username:
            self.send_json({"status": "error", "message": "Not authenticated. Please login first."})
            return False
        return True

    def user_raw_dir(self) -> Path:
        # Requirement: folder named same as user name
        assert self.username is not None
        user_dir = self.server.data_root / safe_component(self.username)
        raw_dir = user_dir / "Raw images"
        raw_dir.mkdir(parents=True, exist_ok=True)
        return raw_dir

    def handle_login_register(self, req: Dict[str, Any]) -> None:
        action = req.get("action")
        username = req.get("username", "")
        password = req.get("password", "")

        if action == "register":
            try:
                created = self.server.user_db.register(username, password)
            except ValueError as e:
                self.send_json({"status": "error", "message": str(e)})
                return
            if not created:
                self.send_json({"status": "error", "message": "User already exists"})
                return
            self.username = safe_component(username)
            # Create filesystem structure
            self.user_raw_dir()
            self.send_json({"status": "ok", "message": "Registered"})
            return

        if action == "login":
            ok = self.server.user_db.verify(username, password)
            if not ok:
                self.send_json({"status": "error", "message": "Invalid credentials"})
                return
            self.username = safe_component(username)
            self.user_raw_dir()
            self.send_json({"status": "ok", "message": "Logged in"})
            return

        self.send_json({"status": "error", "message": "Unknown auth action"})

    def handle_start_reconstruction(self, req: Dict[str, Any]) -> None:
        if not self.ensure_authed():
            return

        model_name = safe_component(req.get("model_name", ""), fallback="default_model")
        self.current_model = model_name

        total = req.get("total_images")
        self.expected_images = int(total) if isinstance(total, int) else None
        self.received_images = 0
        self.pipeline_started = False

        # Create/Reset job state
        key = (safe_component(self.username), model_name)
        with self.server.jobs_lock:
            ev = threading.Event()
            self.server.jobs[key] = {"event": ev, "ok": False, "error": None, "original": None, "processed": None}

        self.send_json({"status": "ok", "message": "Upload session started", "model_name": model_name, "total_images": self.expected_images})

    def handle_upload_image(self, req: Dict[str, Any]) -> None:
        if not self.ensure_authed():
            return

        filename = safe_filename(req.get("filename", "unknown_file"))
        size = req.get("size")

        if not isinstance(size, int) or size < 0 or size > 200 * 1024 * 1024:
            self.send_json({"status": "error", "message": "Invalid 'size'"})
            return

        raw_dir = self.user_raw_dir()
        target = raw_dir / filename

        # Avoid overwriting: if exists
        if target.exists():
            stem = target.stem
            suffix = target.suffix
            i = 1
            while True:
                candidate = raw_dir / f"{stem}_{i}{suffix}"
                if not candidate.exists():
                    target = candidate
                    break
                i += 1

        try:
            blob = read_exact(self.rfile, size)
        except EOFError as e:
            self.send_json({"status": "error", "message": f"Incomplete image payload: {e}"})
            return

        target.write_bytes(blob)
        self.send_json({"status": "ok", "message": "Image saved", "saved_as": target.name, "bytes": size})

        self.received_images += 1
        logging.info("Upload progress user=%s model=%s %d/%s",
                    self.username, self.current_model, self.received_images, self.expected_images)

        if (
            not self.pipeline_started
            and self.expected_images is not None
            and self.received_images >= self.expected_images
        ):
            self.pipeline_started = True
            model_name = self.current_model or "default_model"
            username = safe_component(self.username)

            # Run pipeline in background; do NOT write to socket from background
            threading.Thread(
                target=self._run_pipeline_job,
                args=(username, model_name),
                daemon=True
            ).start()


    def handle_end_image_upload(self, req: Dict[str, Any]) -> None:
        if not self.ensure_authed():
            return
        self.send_json({"status": "ok", "message": "Upload finished"})


    def run_step(cmd, *, cwd, log_path: Path, env=None) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(f"\n\n===== RUN {datetime.now().isoformat()} =====\n")
            lf.write("CMD: " + " ".join(map(str, cmd)) + "\n")
            lf.flush()
            subprocess.run(cmd, cwd=str(cwd), env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)

    def handle_generate_hrtf_audio(self, req: Dict[str, Any]) -> None:
        if not self.ensure_authed():
            return
        model_name = safe_component(req.get("model_name", ""), fallback="default_model")
        self.run_full_pipeline_and_stream_audio(model_name)

    def _run_pipeline_job(self, username: str, model_name: str) -> None:
        key = (username, model_name)
        try:
            logging.info("AUTO PIPELINE START user=%s model=%s", username, model_name)
            original_wav, processed_wav = self._run_pipeline_only(username, model_name)

            with self.server.jobs_lock:
                job = self.server.jobs.get(key)
                if job:
                    job["ok"] = True
                    job["original"] = original_wav
                    job["processed"] = processed_wav
                    job["event"].set()

            logging.info("AUTO PIPELINE DONE user=%s model=%s", username, model_name)

        except Exception as e:
            logging.exception("AUTO PIPELINE FAILED user=%s model=%s", username, model_name)
            with self.server.jobs_lock:
                job = self.server.jobs.get(key)
                if job:
                    job["ok"] = False
                    job["error"] = f"{type(e).__name__}: {e}"
                    job["event"].set()

    def _run_pipeline_only(self, username: str, model_name: str):
        user_root = self.server.data_root / username
        raw_dir = user_root / "Raw images"
        cleaned_dir = user_root / "Cleaned images"
        masks_dir = user_root / "Masks"
        recon_ws = user_root / "Reconstruction Workspace" / model_name
        mesh_proc = user_root / "Mesh Processing" / model_name
        hrtf_out = user_root / "HRTF Output" / model_name
        logs_dir = user_root / "Logs" / model_name

        for d in (raw_dir, cleaned_dir, masks_dir, recon_ws, mesh_proc, hrtf_out, logs_dir):
            d.mkdir(parents=True, exist_ok=True)

        SCRIPT_DIR = Path(__file__).resolve().parent

        preprocess_py = SCRIPT_DIR / "preproces.py"
        mask_it_py = SCRIPT_DIR / "mask_it.py"
        reconstruct_py = SCRIPT_DIR / "reconstruct.py"
        auto_clean_py = SCRIPT_DIR / "auto_clean_head.py"
        filter_outliers_py = SCRIPT_DIR / "filter_outliers.py"
        align_hrtf_py = SCRIPT_DIR / "align_and_calculate_hrtf.py"

        missing = [p.name for p in [preprocess_py, mask_it_py, reconstruct_py, auto_clean_py, filter_outliers_py, align_hrtf_py] if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing scripts: {missing} in {SCRIPT_DIR}")

        # 1 preprocess
        run_step(
            [sys.executable, str(preprocess_py),
            "--input_images", str(raw_dir),
            "--cleaned_images", str(cleaned_dir),
            "--bg_color", "255,255,255"],
            cwd=SCRIPT_DIR,
            log_path=logs_dir / "01_preprocess.log"
        )

        # 2 mask
        run_step(
            [sys.executable, str(mask_it_py),
            "--input_dir", str(cleaned_dir),
            "--masked_images", str(masks_dir),
            "--bg_color", "255,255,255"],
            cwd=SCRIPT_DIR,
            log_path=logs_dir / "02_mask_it.log"
        )

        # 3 reconstruct
        run_step(
            [sys.executable, str(reconstruct_py),
            "--images", str(cleaned_dir),
            "--workspace", str(recon_ws),
            "--mask-path", str(masks_dir),
            "--mesh", "delaunay"],
            cwd=SCRIPT_DIR,
            log_path=logs_dir / "03_reconstruct.log"
        )

        dense_mesh = recon_ws / "dense" / "delaunay_mesh.ply"
        if not dense_mesh.exists():
            cands = sorted((recon_ws / "dense").glob("*.ply"))
            if not cands:
                raise FileNotFoundError(f"No mesh found under {recon_ws / 'dense'}")
            dense_mesh = cands[0]

        # 4 auto_clean_head
        cleaned_mesh = mesh_proc / "04_cleaned_head.ply"
        run_step(
            [sys.executable, str(auto_clean_py),
            str(dense_mesh), str(cleaned_mesh),
            "--max_tri_area", "0.0005"],
            cwd=SCRIPT_DIR,
            log_path=logs_dir / "04_auto_clean_head.log"
        )

        # 5 filter_outliers
        filtered_mesh = mesh_proc / "05_filtered_head.ply"
        run_step(
            [sys.executable, str(filter_outliers_py),
            str(cleaned_mesh), str(filtered_mesh)],
            cwd=SCRIPT_DIR,
            log_path=logs_dir / "05_filter_outliers.log"
        )

        # 6 align_and_calculate_hrtf
        run_step(
            [sys.executable, str(align_hrtf_py),
            str(filtered_mesh), str(hrtf_out)],
            cwd=SCRIPT_DIR,
            log_path=logs_dir / "06_align_and_calculate_hrtf.log"
        )

        # Provide WAVs (replace with your real outputs if known)
        original_wav = user_root / "original_audio.wav"
        processed_wav = user_root / "processed_hrtf_audio.wav"

        if not original_wav.exists():
            write_wav_silence(original_wav, seconds=1.0)
        if not processed_wav.exists():
            write_wav_silence(processed_wav, seconds=1.0)

        return original_wav, processed_wav

    def run_full_pipeline_and_stream_audio(self, model_name: str) -> None:
        if not self.ensure_authed():
            return

        #model_name = safe_component(req.get("model_name", ""), fallback="default_model")

        # --- Per-user folders (kept under username folder) ---
        user_root = self.server.data_root / safe_component(self.username)
        raw_dir = user_root / "Raw images"
        cleaned_dir = user_root / "Cleaned images"
        masks_dir = user_root / "Masks"
        recon_ws = user_root / "Reconstruction Workspace" / model_name
        mesh_proc = user_root / "Mesh Processing" / model_name
        hrtf_out = user_root / "HRTF Output" / model_name
        logs_dir = user_root / "Logs" / model_name

        for d in (raw_dir, cleaned_dir, masks_dir, recon_ws, mesh_proc, hrtf_out, logs_dir):
            d.mkdir(parents=True, exist_ok=True)

        # --- Script locations ---
        # Assumption: these scripts are located alongside your server.py.
        # If not, set SCRIPT_DIR to the folder where the scripts actually live.
        SCRIPT_DIR = Path(__file__).resolve().parent

        # Your uploaded preprocess script is named "preproces.py" (note the missing 's')
        preprocess_py = SCRIPT_DIR / "preproces.py"
        mask_it_py = SCRIPT_DIR / "mask_it.py"
        reconstruct_py = SCRIPT_DIR / "reconstruct.py"
        auto_clean_py = SCRIPT_DIR / "auto_clean_head.py"
        filter_outliers_py = SCRIPT_DIR / "filter_outliers.py"
        align_hrtf_py = SCRIPT_DIR / "align_and_calculate_hrtf.py"

        missing = [p.name for p in [
            preprocess_py, mask_it_py, reconstruct_py, auto_clean_py, filter_outliers_py, align_hrtf_py
        ] if not p.exists()]
        if missing:
            self.send_json({"status": "error", "message": f"Missing script(s): {missing}. Place them in {SCRIPT_DIR}."})
            return

        try:
            # ---------------------------
            # 1) preprocess (background removal -> cleaned images)
            # CLI: --input_images, --cleaned_images, --bg_color
            # ---------------------------
            run_step(
                [sys.executable, str(preprocess_py),
                "--input_images", str(raw_dir),
                "--cleaned_images", str(cleaned_dir),
                "--bg_color", "255,255,255"],
                cwd=SCRIPT_DIR,
                log_path=logs_dir / "01_preprocess.log"
            )

            # ---------------------------
            # 2) mask_it (generate binary masks)
            # CLI: --input_dir, --masked_images, --bg_color
            # ---------------------------
            run_step(
                [sys.executable, str(mask_it_py),
                "--input_dir", str(cleaned_dir),
                "--masked_images", str(masks_dir),
                "--bg_color", "255,255,255"],
                cwd=SCRIPT_DIR,
                log_path=logs_dir / "02_mask_it.log"
            )

            # ---------------------------
            # 3) reconstruct (COLMAP pipeline)
            # CLI: --images, --workspace, --mask-path (optional)
            # NOTE: Uses "delaunay" mesh so downstream knows where to look.
            # ---------------------------
            run_step(
                [sys.executable, str(reconstruct_py),
                "--images", str(cleaned_dir),
                "--workspace", str(recon_ws),
                "--mask-path", str(masks_dir),
                "--mesh", "delaunay"],
                cwd=SCRIPT_DIR,
                log_path=logs_dir / "03_reconstruct.log"
            )

            # Expected mesh from reconstruct.py when --mesh delaunay:
            dense_mesh = recon_ws / "dense" / "delaunay_mesh.ply"
            if not dense_mesh.exists():
                # Fallback: if your COLMAP version outputs a different name, try best-effort search.
                candidates = sorted((recon_ws / "dense").glob("*.ply"))
                if candidates:
                    dense_mesh = candidates[0]
                else:
                    raise FileNotFoundError(f"Could not find reconstructed mesh under: {recon_ws / 'dense'}")

            # ---------------------------
            # 4) auto_clean_head (remove large triangles + hole fill)
            # CLI: input_mesh output_mesh [--max_tri_area]
            # ---------------------------
            cleaned_mesh = mesh_proc / "04_cleaned_head.ply"
            run_step(
                [sys.executable, str(auto_clean_py),
                str(dense_mesh),
                str(cleaned_mesh),
                "--max_tri_area", "0.0005"],
                cwd=SCRIPT_DIR,
                log_path=logs_dir / "04_auto_clean_head.log"
            )

            # ---------------------------
            # 5) filter_outliers (local plane projection + smoothing)
            # CLI: input_mesh output_mesh [options...]
            # ---------------------------
            filtered_mesh = mesh_proc / "05_filtered_head.ply"
            run_step(
                [sys.executable, str(filter_outliers_py),
                str(cleaned_mesh),
                str(filtered_mesh)],
                cwd=SCRIPT_DIR,
                log_path=logs_dir / "05_filter_outliers.log"
            )

            # ---------------------------
            # 6) align_and_calculate_hrtf
            # CLI (per bottom of file): python <script> <mesh.ply> <out_project_dir> [numcalc_dir]
            #
            # IMPORTANT: your script uses some relative paths (e.g. "./mesh2hrtf-tools-code/...")
            # so we run it with cwd=SCRIPT_DIR to preserve its internal assumptions.
            # ---------------------------
            run_step(
                [sys.executable, str(align_hrtf_py),
                str(filtered_mesh),
                str(hrtf_out)],
                cwd=SCRIPT_DIR,
                log_path=logs_dir / "06_align_and_calculate_hrtf.log"
            )

            # ---------------------------
            # Return audio to Android client
            # ---------------------------
            # Best-effort: pick the two newest .wav files produced anywhere inside the user's model output.
            # If none, create silence so client protocol still works.
            original_wav = user_root / "original_audio.wav"
            processed_wav = user_root / "processed_hrtf_audio.wav"

            write_wav_silence(original_wav, seconds=1.0)
            original_bytes = original_wav.read_bytes()

        except subprocess.CalledProcessError as e:
            # Provide the last step’s log file hint.
            self.send_json({
                "status": "error",
                "message": f"Pipeline failed at command: {e.cmd} (exit={e.returncode})",
                "logs_dir": str(logs_dir),
            })
        except Exception as e:
            self.send_json({
                "status": "error",
                "message": f"Pipeline exception: {type(e).__name__}: {e}",
                "logs_dir": str(logs_dir),
            })

class HRTFServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True

    def __init__(self, server_address, handler_cls, data_root: Path, user_db: UserDB):
        super().__init__(server_address, handler_cls)
        self.data_root = data_root
        self.user_db = user_db
        self.jobs_lock = threading.Lock()
        self.jobs = {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="192.168.0.15")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--data-dir", default="./storage")
    parser.add_argument("--user-db", default="./users.json")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s"
    )

    data_root = Path(args.data_dir).resolve()
    data_root.mkdir(parents=True, exist_ok=True)

    user_db = UserDB(Path(args.user_db).resolve())

    with HRTFServer((args.host, args.port), HRTFRequestHandler, data_root=data_root, user_db=user_db) as srv:
        logging.info("Listening on %s:%d", args.host, args.port)
        logging.info("Data root: %s", data_root)
        srv.serve_forever()


if __name__ == "__main__":
    main()
