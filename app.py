"""SpotClean AI - antarmuka mobile web (Streamlit).

Alur (sesuai diagram arsitektur):
    unggah foto -> validasi input -> inferensi YOLO11 -> visualisasi + statistik -> hasil

Jalankan:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

import config


class InputError(Exception):
    """File yang diunggah tidak valid (format, ukuran, atau tidak terbaca)."""


class InferenceError(Exception):
    """Model tidak dapat dimuat atau proses inferensi gagal."""


@dataclass
class Detection:
    class_id: int
    label: str
    confidence: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 dalam piksel


# --------------------------------------------------------------------------- #
# Validasi input
# --------------------------------------------------------------------------- #
def validate_upload(filename: str, data: bytes) -> Image.Image:
    """Periksa format, ukuran, dan keterbacaan berkas; kembalikan gambar RGB.

    Memeriksa isi berkas (bukan hanya ekstensi), sehingga PDF/MP4 yang diganti
    namanya menjadi .jpg tetap ditolak.
    """
    ext = Path(filename or "").suffix.lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(e.lstrip(".").upper() for e in config.ALLOWED_EXTENSIONS))
        raise InputError(f"Format '{ext or 'tanpa ekstensi'}' tidak didukung. Gunakan {allowed}.")

    if not data:
        raise InputError("Berkas kosong.")

    max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
    if len(data) > max_bytes:
        raise InputError(f"Ukuran berkas melebihi batas {config.MAX_UPLOAD_MB} MB.")

    try:
        with Image.open(BytesIO(data)) as probe:
            fmt = probe.format
            width, height = probe.size
            probe.verify()
    except Exception as exc:  # berkas rusak / bukan gambar
        raise InputError("Berkas rusak atau bukan gambar yang dapat dibaca.") from exc

    if fmt not in config.ALLOWED_FORMATS:
        raise InputError(f"Isi berkas berformat {fmt}, bukan JPG/JPEG/PNG.")

    if width * height > config.MAX_IMAGE_PIXELS:
        raise InputError("Resolusi gambar terlalu besar untuk diproses.")

    try:
        with Image.open(BytesIO(data)) as img:
            img.load()  # memicu galat bila berkas terpotong
            img = ImageOps.exif_transpose(img)  # foto ponsel sering memakai rotasi EXIF
            return img.convert("RGB")
    except Exception as exc:
        raise InputError("Berkas rusak atau bukan gambar yang dapat dibaca.") from exc


# --------------------------------------------------------------------------- #
# Model dan inferensi
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Memuat model...")
def load_model(path: str):
    """Muat model sekali dan pakai ulang untuk semua unggahan."""
    model_file = Path(path)
    if not model_file.is_file():
        raise InferenceError(f"Berkas model tidak ditemukan: {model_file}")
    try:
        from ultralytics import YOLO

        return YOLO(str(model_file))
    except Exception as exc:
        raise InferenceError(f"Model gagal dimuat: {exc}") from exc


def check_class_mapping(model) -> list[str]:
    """Bandingkan nama kelas pada model dengan CLASS_NAMES di config.py."""
    names = getattr(model, "names", None)
    if not isinstance(names, dict):
        return []
    model_names = {int(k): str(v).strip().lower() for k, v in names.items()}
    config_names = {k: v.strip().lower() for k, v in config.CLASS_NAMES.items()}
    if model_names != config_names:
        return [
            "Nama kelas pada model tidak sama dengan CLASS_NAMES di config.py. "
            f"Model: {model_names}; config: {config_names}."
        ]
    return []


def _to_numpy(value) -> np.ndarray:
    return value.cpu().numpy() if hasattr(value, "cpu") else np.asarray(value)


def detect(
    model,
    image: Image.Image,
    conf: float | None = None,
    iou: float | None = None,
) -> list[Detection]:
    """Jalankan inferensi dan kembalikan prediksi, diurutkan dari confidence tertinggi.

    conf  : ambang confidence minimum (default config.CONF_THRESHOLD)
    iou   : ambang IoU untuk NMS (default config.IOU_THRESHOLD)
    """
    conf = config.CONF_THRESHOLD if conf is None else conf
    iou = config.IOU_THRESHOLD if iou is None else iou
    try:
        # Ultralytics menganggap array numpy berformat BGR, sedangkan gambar kita RGB.
        bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
        results = model.predict(
            source=bgr,
            imgsz=config.IMG_SIZE,
            conf=conf,
            iou=iou,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = _to_numpy(boxes.xyxy).reshape(-1, 4)
        confs = _to_numpy(boxes.conf).reshape(-1)
        classes = _to_numpy(boxes.cls).reshape(-1)
    except Exception as exc:
        raise InferenceError(f"Inferensi gagal: {exc}") from exc

    detections = []
    for (x1, y1, x2, y2), conf, cls in zip(xyxy, confs, classes):
        class_id = int(cls)
        detections.append(
            Detection(
                class_id=class_id,
                label=config.CLASS_NAMES.get(class_id, f"class_{class_id}"),
                confidence=float(conf),
                box=(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))),
            )
        )
    detections.sort(key=lambda d: d.confidence, reverse=True)
    return detections


# --------------------------------------------------------------------------- #
# Statistik dan visualisasi
# --------------------------------------------------------------------------- #
def count_by_class(detections: list[Detection]) -> dict[str, int]:
    """Jumlah prediksi per kelas; kelas tanpa deteksi bernilai 0 (US-04, US-05)."""
    counts = {name: 0 for name in config.CLASS_NAMES.values()}
    for det in detections:
        counts[det.label] = counts.get(det.label, 0) + 1
    return counts


def draw_detections(image: Image.Image, detections: list[Detection]) -> Image.Image:
    """Gambar bounding box, label kelas, dan confidence score pada salinan gambar."""
    canvas = np.array(image.convert("RGB"))  # salinan, RGB
    height, width = canvas.shape[:2]
    short_side = min(height, width)
    thickness = max(2, round(short_side / 300))
    font_scale = max(0.5, short_side / 900)

    for det in detections:
        x1, y1, x2, y2 = det.box
        x1, x2 = max(0, min(x1, width - 1)), max(0, min(x2, width - 1))
        y1, y2 = max(0, min(y1, height - 1)), max(0, min(y2, height - 1))
        color = config.CLASS_COLORS.get(det.class_id, (255, 255, 0))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        text = f"{det.label} {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        top = y1 - th - baseline - 4
        if top < 0:  # kotak menempel di tepi atas: letakkan label di dalam kotak
            top = y1
        cv2.rectangle(canvas, (x1, top), (min(x1 + tw + 6, width - 1), top + th + baseline + 4), color, -1)
        cv2.putText(
            canvas,
            text,
            (x1 + 3, top + th + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return Image.fromarray(canvas)


# --------------------------------------------------------------------------- #
# Antarmuka
# --------------------------------------------------------------------------- #
CSS = """
<style>
/* Beri ruang untuk bar atas Streamlit (menu tema Light/Dark/System ada di sana). */
.block-container {max-width: 820px; padding-top: 4.5rem; padding-bottom: 2rem;}

/* Header */
.sc-hero {position: relative; overflow: hidden; padding: 1.4rem 1.5rem; border-radius: 18px;
          margin-bottom: 1.2rem; color: #fff;
          background: linear-gradient(135deg, #2a9d8f 0%, #1f7a72 45%, #264653 100%);
          box-shadow: 0 10px 28px rgba(38, 70, 83, .22);}
.sc-hero::after {content: ""; position: absolute; right: -50px; top: -50px; width: 180px; height: 180px;
                 border-radius: 50%; background: rgba(255, 255, 255, .08);}
.sc-hero h1 {margin: 0; padding: 0; font-size: 1.9rem; font-weight: 800; color: #fff; letter-spacing: -.01em;}
.sc-hero p {margin: .4rem 0 0 0; opacity: .9; font-size: .93rem; line-height: 1.45; max-width: 36rem;}
.sc-chips {display: flex; flex-wrap: wrap; gap: .4rem; margin-top: .9rem;}
.sc-chip {display: inline-flex; align-items: center; gap: .4rem; padding: .22rem .65rem; border-radius: 999px;
          background: rgba(255, 255, 255, .15); font-size: .78rem;}
.sc-dot {width: .55rem; height: .55rem; border-radius: 50%; display: inline-block; flex: none;}

/* Judul langkah */
.sc-step {font-size: .75rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
          opacity: .6; margin: 0 0 .35rem 0;}

/* Ringkasan */
.sc-stats {display: grid; grid-template-columns: repeat(3, 1fr); gap: .6rem; margin: .2rem 0 1rem 0;}
.sc-stat {padding: .8rem .9rem; border-radius: 12px; background: rgba(128, 128, 128, .10);
          border: 1px solid rgba(128, 128, 128, .18);}
.sc-stat .v {font-size: 1.45rem; font-weight: 750; line-height: 1.15; word-break: break-word;}
.sc-stat .k {font-size: .75rem; opacity: .7; margin-top: .2rem;}

/* Jumlah per kelas */
.sc-rows {display: flex; flex-direction: column; gap: .5rem; margin: .3rem 0 1rem 0;}
.sc-row {display: grid; grid-template-columns: 8rem 1fr 2rem; align-items: center; gap: .6rem; font-size: .88rem;}
.sc-row .name {display: flex; align-items: center; gap: .45rem;}
.sc-bar {height: .55rem; border-radius: 999px; background: rgba(128, 128, 128, .15); overflow: hidden;}
.sc-bar > span {display: block; height: 100%; border-radius: 999px;}
.sc-row .n {text-align: right; font-weight: 700;}
.sc-zero {opacity: .45;}

.sc-foot {text-align: center; font-size: .75rem; opacity: .5; margin-top: 2rem;}

@media (max-width: 520px) {
  .sc-hero {padding: 1.1rem 1.15rem;}
  .sc-hero h1 {font-size: 1.55rem;}
  .sc-stats {gap: .4rem;}
  .sc-stat {padding: .6rem .65rem;}
  .sc-stat .v {font-size: 1.15rem;}
  .sc-row {grid-template-columns: 6.5rem 1fr 1.6rem;}
}
</style>
"""


def _clamp(value: float, bounds: tuple[float, float]) -> float:
    return min(max(value, bounds[0]), bounds[1])


def _reset_thresholds() -> None:
    st.session_state["conf_threshold"] = _clamp(config.CONF_THRESHOLD, config.CONF_RANGE)
    st.session_state["iou_threshold"] = _clamp(config.IOU_THRESHOLD, config.IOU_RANGE)


def threshold_controls() -> tuple[float, float]:
    """Slider ambang deteksi; nilainya bertahan selama sesi dan dapat dikembalikan ke bawaan."""
    if "conf_threshold" not in st.session_state or "iou_threshold" not in st.session_state:
        _reset_thresholds()

    with st.expander("⚙️ Pengaturan deteksi"):
        conf = st.slider(
            "Confidence minimum",
            min_value=config.CONF_RANGE[0],
            max_value=config.CONF_RANGE[1],
            step=0.05,
            key="conf_threshold",
            help="Hanya prediksi dengan keyakinan di atas nilai ini yang ditampilkan. "
            "Naikkan untuk mengurangi prediksi ragu-ragu; turunkan agar lebih banyak objek terdeteksi.",
        )
        iou = st.slider(
            "Batas tumpang tindih kotak (IoU)",
            min_value=config.IOU_RANGE[0],
            max_value=config.IOU_RANGE[1],
            step=0.05,
            key="iou_threshold",
            help="Dua kotak sekelas yang tumpang tindihnya melebihi nilai ini dianggap objek yang sama, "
            "dan yang keyakinannya lebih rendah dibuang. Turunkan bila muncul banyak kotak ganda.",
        )
        st.button("Kembalikan ke bawaan", on_click=_reset_thresholds)
    return float(conf), float(iou)


def run_detection(image: Image.Image, key: tuple, conf: float, iou: float) -> dict:
    """Jalankan deteksi; hasil terakhir disimpan di sesi agar tidak diulang tanpa perubahan."""
    cached = st.session_state.get("result")
    if cached and cached["key"] == key:
        return cached

    start = time.perf_counter()
    with st.spinner("Memproses..."):
        model = load_model(str(config.MODEL_PATH))
        detections = detect(model, image, conf=conf, iou=iou)
    result = {
        "key": key,
        "detections": detections,
        "elapsed": time.perf_counter() - start,
        "warnings": check_class_mapping(model),
        "conf": conf,
        "iou": iou,
    }
    st.session_state["result"] = result
    return result


def _rgb(class_id: int) -> str:
    r, g, b = config.CLASS_COLORS.get(class_id, (150, 150, 150))
    return f"rgb({r},{g},{b})"


def hero_html() -> str:
    chips = "".join(
        f'<span class="sc-chip"><span class="sc-dot" style="background:{_rgb(cid)}"></span>{name}</span>'
        for cid, name in config.CLASS_NAMES.items()
    )
    return (
        '<div class="sc-hero"><h1>🧹 SpotClean AI</h1>'
        "<p>Unggah foto fasilitas, lalu AI menandai kerusakan dan kotoran yang terlihat. "
        "Hasil adalah bantuan inspeksi dan wajib ditinjau petugas.</p>"
        f'<div class="sc-chips">{chips}</div></div>'
    )


def stats_html(total: int, top: str, elapsed: float) -> str:
    items = [(str(total), "Total deteksi"), (top, "Kelas terbanyak"), (f"{elapsed:.2f} dtk", "Waktu proses")]
    cells = "".join(f'<div class="sc-stat"><div class="v">{v}</div><div class="k">{k}</div></div>' for v, k in items)
    return f'<div class="sc-stats">{cells}</div>'


def count_rows_html(counts: dict[str, int]) -> str:
    ids = {name: cid for cid, name in config.CLASS_NAMES.items()}
    peak = max(counts.values(), default=0) or 1
    rows = []
    for name, n in counts.items():
        color = _rgb(ids.get(name, -1))
        zero = " sc-zero" if n == 0 else ""
        width = round(100 * n / peak)
        rows.append(
            f'<div class="sc-row{zero}">'
            f'<div class="name"><span class="sc-dot" style="background:{color}"></span>{name}</div>'
            f'<div class="sc-bar"><span style="width:{width}%;background:{color}"></span></div>'
            f'<div class="n">{n}</div></div>'
        )
    return '<div class="sc-rows">' + "".join(rows) + "</div>"


def step_label(text: str) -> None:
    st.markdown(f'<div class="sc-step">{text}</div>', unsafe_allow_html=True)


def footer() -> None:
    st.markdown(
        '<div class="sc-foot">SpotClean AI · YOLO11 · hasil deteksi perlu ditinjau petugas</div>',
        unsafe_allow_html=True,
    )


def show_results(image: Image.Image, result: dict) -> None:
    detections: list[Detection] = result["detections"]

    for warning in result["warnings"]:
        st.warning(warning)

    counts = count_by_class(detections)
    total = len(detections)
    top = max(counts, key=counts.get) if total else "-"

    with st.container(border=True):
        step_label("3 · Hasil deteksi")
        st.markdown(stats_html(total, top, result["elapsed"]), unsafe_allow_html=True)

        if detections:
            annotated = draw_detections(image, detections)
            tab_result, tab_original = st.tabs(["🔍 Hasil", "🖼️ Foto asli"])
            with tab_result:
                st.image(annotated, width="stretch")
            with tab_original:
                st.image(image, width="stretch")
            buffer = BytesIO()
            annotated.save(buffer, format="PNG")
            st.download_button(
                "⬇️ Unduh gambar hasil",
                buffer.getvalue(),
                file_name="spotclean_hasil.png",
                mime="image/png",
                width="stretch",
            )
        else:
            # Hasil kosong adalah hasil normal, bukan kegagalan (US-05).
            st.success(
                "Tidak ada objek yang memenuhi kriteria deteksi "
                f"(confidence ≥ {result['conf']:.2f}). Bila ragu, turunkan confidence minimum di Pengaturan deteksi."
            )

        st.markdown("**Jumlah per kelas**")
        st.markdown(count_rows_html(counts), unsafe_allow_html=True)

        if detections:
            with st.expander(f"Detail prediksi ({total})"):
                st.table(
                    [
                        {"Kelas": d.label, "Confidence": f"{d.confidence:.2f}", "Posisi (x1,y1,x2,y2)": str(d.box)}
                        for d in detections
                    ]
                )

        st.caption(f"Confidence ≥ {result['conf']:.2f} · IoU {result['iou']:.2f}")


def main() -> None:
    st.set_page_config(page_title="SpotClean AI", page_icon="🧹", layout="centered")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(hero_html(), unsafe_allow_html=True)

    with st.container(border=True):
        step_label("1 · Unggah foto")
        # Tanpa pembatasan 'type' agar semua kesalahan format ditangani validate_upload
        # dengan pesan yang seragam.
        uploaded = st.file_uploader("Unggah foto (JPG, JPEG, PNG)", label_visibility="collapsed")
        st.caption(f"JPG, JPEG, atau PNG · maksimal {config.MAX_UPLOAD_MB} MB")

    conf, iou = threshold_controls()

    if uploaded is None:
        st.info("👆 Unggah satu foto untuk memulai.")
        footer()
        return

    data = uploaded.getvalue()
    try:
        image = validate_upload(uploaded.name, data)
    except InputError as exc:
        st.error(f"Input tidak valid: {exc}")
        footer()
        return

    file_key = hashlib.md5(data).hexdigest()
    with st.container(border=True):
        step_label("2 · Periksa foto")
        st.image(image, caption=uploaded.name, width="stretch")
        if st.button("🔎 Deteksi gangguan", type="primary", width="stretch"):
            st.session_state["active_file"] = file_key

    if st.session_state.get("active_file") != file_key:
        footer()
        return

    # Setelah foto ini dideteksi sekali, menggeser slider langsung memperbarui hasil.
    try:
        result = run_detection(image, (file_key, round(conf, 3), round(iou, 3)), conf, iou)
    except InferenceError as exc:
        st.error(f"Proses deteksi gagal: {exc}")
        footer()
        return

    show_results(image, result)
    footer()


if __name__ == "__main__":
    main()
