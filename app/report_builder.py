"""Collects session data into a ReportData object (kept separate from widgets for testability)."""
from __future__ import annotations

from app.state import AppState
from core.classification import DISPLAY, ModelState, heatmap_image, probability_chart
from core.report_generator import ReportData, ReportImage, histogram_png

IMAGE_CHOICES = {
    "original": "Original MRI image",
    "processed": "Final processed image (working image)",
    "stages": "Latest result of every DIP stage",
    "overlay": "ConvNeXt Grad-CAM overlay",
    "heatmap": "Grad-CAM heatmap",
    "probs": "Class probability chart",
}


def classification_summary(state: AppState) -> tuple[dict | None, list[dict]]:
    run = state.classification
    if run is None:
        return None, []
    r = run.result
    summary = {
        "Model input": run.source_label,
        "Predicted class": r.pred_label,
        "Confidence (softmax probability)": f"{r.confidence * 100:.2f} %",
        "Margin to 2nd class": f"{r.margin() * 100:.2f} percentage points",
        "Inference time": f"{r.inference_ms:.1f} ms" + (f" + Grad-CAM {r.cam_ms:.1f} ms" if r.cam is not None else ""),
        "Inference device": r.device,
    }
    if state.true_label:
        ok = state.true_label == r.pred_class
        summary["Known label (entered by user)"] = DISPLAY.get(state.true_label, state.true_label)
        summary["Prediction vs known label"] = "Correct" if ok else "Incorrect"
    probs = [{"class": name, "probability": f"{p * 100:.2f} %"} for name, p in r.ranked()]
    return summary, probs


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
    run = state.classification
    if run is not None:
        r = run.result
        if include.get("overlay") and r.cam is not None:
            images.append(ReportImage(f"Grad-CAM overlay — {r.pred_label} {r.confidence * 100:.1f} %",
                                      state.cam_overlay(), "Model attention on: " + run.source_label
                                      + " (not a tumour outline)"))
        if include.get("heatmap") and r.cam is not None:
            images.append(ReportImage("Grad-CAM heatmap", heatmap_image(r.cam), "Red = regions that raised the "
                                      "predicted class score most"))
        if include.get("probs"):
            images.append(ReportImage("Class probabilities", probability_chart(r), "Softmax output of the classifier"))
    summary, probs = classification_summary(state)
    m = state.model
    model_info = m.info.as_dict() if m.state == ModelState.READY else None
    hist = histogram_png(state.original, working if state.history.current >= 0 else None)
    return ReportData(
        image_info=info, history_rows=rows, images=images, model_info=model_info,
        model_state=f"{m.state.value} — {m.message.splitlines()[0] if m.message else ''}",
        classification=summary, probabilities=probs,
        evaluation=state.evaluation, evaluation_note=state.evaluation_note, histogram_png=hist,
    )
