"""Automatically generated parameter controls (sliders + spin boxes, combos, check boxes)."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel,
                               QSizePolicy, QSlider, QSpinBox, QWidget)

from core.operations import Param


class _NumberControl(QWidget):
    changed = Signal()

    def __init__(self, p: Param) -> None:
        super().__init__()
        self.p = p
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.is_float = p.kind == "float"
        self.factor = 1 / (p.step or 0.1) if self.is_float else 1
        step = p.step or 1
        if self.is_float:
            self.spin = QDoubleSpinBox()
            self.spin.setDecimals(2 if (p.step or 0.1) < 0.1 else 1)
            self.spin.setSingleStep(step)
        else:
            self.spin = QSpinBox()
            self.spin.setSingleStep(int(step))
        self.spin.setRange(p.minimum, p.maximum)
        self.spin.setSuffix(p.suffix)
        self.spin.setFixedWidth(76)
        self.spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        smax = p.maximum
        # very wide integer ranges (e.g. min area) use the spin box only
        self.use_slider = not (not self.is_float and p.maximum - p.minimum > 5000)
        if self.use_slider:
            self.slider.setRange(int(round(p.minimum * self.factor)), int(round(smax * self.factor)))
            self.slider.setSingleStep(int(step * self.factor) if self.is_float else int(step))
            self.slider.setPageStep(max(1, int((smax - p.minimum) * self.factor / 10)))
            lay.addWidget(self.slider, 1)
        else:
            self.slider.hide()
            lay.addStretch(1)
        lay.addWidget(self.spin)
        self.set_value(p.default)
        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)

    def _from_slider(self, v: int) -> None:
        val = v / self.factor if self.is_float else v
        if self.p.odd_only and not self.is_float and val % 2 == 0:
            val += 1
        self.spin.blockSignals(True)
        self.spin.setValue(val)
        self.spin.blockSignals(False)
        self.changed.emit()

    def _from_spin(self, v) -> None:
        if self.p.odd_only and not self.is_float and int(v) % 2 == 0:
            self.spin.blockSignals(True)
            v = int(v) + 1 if int(v) + 1 <= self.p.maximum else int(v) - 1
            self.spin.setValue(v)
            self.spin.blockSignals(False)
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(v * self.factor)) if self.is_float else int(v))
        self.slider.blockSignals(False)
        self.changed.emit()

    def value(self) -> Any:
        return float(self.spin.value()) if self.is_float else int(self.spin.value())

    def set_value(self, v: Any) -> None:
        self.spin.blockSignals(True)
        self.slider.blockSignals(True)
        self.spin.setValue(v)
        self.slider.setValue(int(round(float(v) * self.factor)) if self.is_float else int(v))
        self.spin.blockSignals(False)
        self.slider.blockSignals(False)


class ParamPanel(QWidget):
    changed = Signal(dict)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(10)
        self.grid.setVerticalSpacing(7)
        self.controls: dict[str, tuple[Param, QWidget]] = {}
        self.params: tuple[Param, ...] = ()

    def set_params(self, params: tuple[Param, ...]) -> None:
        from ui.widgets.common import clear_layout
        clear_layout(self.grid)
        self.controls.clear()
        self.params = params
        if not params:
            lbl = QLabel("This operation has no adjustable parameters.")
            lbl.setProperty("role", "muted")
            lbl.setWordWrap(True)
            self.grid.addWidget(lbl, 0, 0, 1, 2)
            return
        self.grid.setColumnStretch(0, 0)
        self.grid.setColumnStretch(1, 1)
        for row, p in enumerate(params):
            if p.kind == "bool":
                w = QCheckBox(p.label)
                w.setChecked(bool(p.default))
                w.toggled.connect(self._emit)
                self.grid.addWidget(w, row, 0, 1, 2)
            else:
                lbl = QLabel(p.label)               # compact: label and control on one row
                lbl.setProperty("role", "key")
                self.grid.addWidget(lbl, row, 0)
                if p.kind == "choice":
                    w = QComboBox()
                    w.addItems(list(p.choices))
                    w.setCurrentText(str(p.default))
                    w.currentTextChanged.connect(self._emit)
                    w.setMinimumWidth(80)
                    w.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
                else:
                    w = _NumberControl(p)
                    w.changed.connect(self._emit)
                self.grid.addWidget(w, row, 1)
            if p.help:
                w.setToolTip(p.help)
            self.controls[p.key] = (p, w)

    def _emit(self, *_args) -> None:
        self.changed.emit(self.values())

    def values(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, (p, w) in self.controls.items():
            if p.kind == "bool":
                out[key] = w.isChecked()
            elif p.kind == "choice":
                out[key] = w.currentText()
            else:
                out[key] = w.value()
        return out

    def set_values(self, values: dict[str, Any], emit: bool = False) -> None:
        for key, v in values.items():
            if key not in self.controls:
                continue
            p, w = self.controls[key]
            w.blockSignals(True)
            if p.kind == "bool":
                w.setChecked(bool(v))
            elif p.kind == "choice":
                w.setCurrentText(str(v))
            else:
                w.set_value(v)
            w.blockSignals(False)
        if emit:
            self._emit()

    def reset(self) -> None:
        self.set_values({p.key: p.default for p in self.params}, emit=True)
