"""Collects session data into a ReportData object (kept separate from widgets for testability)."""
from __future__ import annotations

from app.state import AppState
from core.metrics import mask_area
from core.report_generator import ReportData, ReportImage, histogram_png
from core.segmentation import ModelState, binary_mask_image, colored_mask, render_overlay

IMAGE_CHOICES = {
    "original": "Original MRI image",
    "processed": "Final processed image (working image)",
    "stages": "Latest result of every DIP stage",
    "mask": "YOLO predicted binary mask",
    "colored": "YOLO coloured mask",
    "overlay": "YOLO overlay",
}


def segmentation_summary(state: AppState) -> tuple[dict | None, list[dict], dict]:
    run, res = state.segmentation, state.displayed_segmentation()
    if run is None or res is None:
        return None, [], {}
    total = res.image_shape[0] * res.image_shape[1]
    mc = res.max_confidence()
    summary = {
        "Model input": run.source_label,
        "Confidence threshold": f"{res.conf_threshold:.2f}",
        "NMS IoU threshold": f"{res.iou_threshold:.2f}",
        "Inference size": f"{res.imgsz} px",
        "Detected regions": str(res.count) if res.count else "0 — no region was detected by the model",
        "Highest detection confidence": f"{mc:.3f}" if mc is not None else "—",
        "Inference time": f"{res.inference_ms:.1f} ms (wall-clock)",
        "Inference device": res.device,
    }
    dets = [{"id": str(i + 1), "class": d.class_name, "confidence": f"{d.confidence:.3f}",
             "area": f"{d.area_px} ({100 * d.area_px / total:.2f} %)",
             "box": ", ".join(f"{v:.0f}" for v in d.box)} for i, d in enumerate(res.detections)]
    measurements = {}
    if res.has_mask:
        a = mask_area(res.union_mask())
        measurements = {
            "Predicted mask area": f"{a.pixels} px",
            "Image area": f"{a.total} px",
            "Predicted Mask Area Percentage": f"{a.percentage:.3f} %",
        }
    return summary, dets, measurements


def build_report_data(state: AppState, include: dict[str, bool]) -> ReportData:
    if state.image is None:
        raise ValueError("No image loaded.")
    info = dict(state.image.info())
    info["Path"] = str(state.image.path)
    rows = [{"operation": e.op_name, "params": e.params_text(), "time": f"{e.exec_ms:.1f} ms",
             "status": e.status if not e.message else f"{e.status}: {e.message}"} for e in state.history.entries]
    images: list[ReportImage] = []
    working = state.working_image()
    if include.get("original"):
        images.append(ReportImage("Original MRI image", state.original, "Unmodified input"))
    if include.get("processed") and state.history.current >= 0:
        images.append(ReportImage("Final processed image", working, state.working_label()))
    if include.get("stages"):
        for lbl, kind, img in state.stage_results():
            if kind == "dip":
                images.append(ReportImage(lbl, img, "Traditional DIP result"))
    run, res = state.segmentation, state.displayed_segmentation()
    if run is not None and res is not None:
        if include.get("mask") and res.has_mask:
            images.append(ReportImage("YOLO predicted mask", binary_mask_image(res), "Model prediction (not ground truth)"))
        if include.get("colored") and res.has_mask:
            images.append(ReportImage("YOLO coloured mask", colored_mask(res), "One colour per predicted region"))
        if include.get("overlay"):
            images.append(ReportImage("YOLO overlay", render_overlay(run.source_image, res,
                                                                     float(state.settings.get("mask_opacity"))),
                                      "Model prediction on: " + run.source_label))
    summary, dets, measurements = segmentation_summary(state)
    m = state.model
    model_info = m.info.as_dict() if m.state == ModelState.READY else None
    hist = histogram_png(state.original, working if state.history.current >= 0 else None)
    return ReportData(
        image_info=info, history_rows=rows, images=images, model_info=model_info,
        model_state=f"{m.state.value} — {m.message.splitlines()[0] if m.message else ''}",
        segmentation=summary, detections=dets, measurements=measurements,
        evaluation=state.evaluation, evaluation_note=state.evaluation_note, histogram_png=hist,
    )
