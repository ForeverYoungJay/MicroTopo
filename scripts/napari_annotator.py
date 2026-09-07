#!/usr/bin/env python3
"""Local napari instance annotation and QC application."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from topometa.annotation import AnnotationProject, relabel_contiguous, validate_mask


def run_gui(project: AnnotationProject, *, annotator: str, start_sample: str | None) -> None:
    try:
        import napari
        from qtpy.QtCore import Qt, QTimer
        from qtpy.QtWidgets import (
            QApplication,
            QComboBox,
            QFormLayout,
            QHBoxLayout,
            QLabel,
            QLineEdit,
            QMessageBox,
            QPlainTextEdit,
            QPushButton,
            QVBoxLayout,
            QWidget,
        )
    except ImportError as exc:
        raise SystemExit(
            "Install the local annotation dependencies with: "
            "python3 -m pip install -r requirements-annotation.txt"
        ) from exc

    viewer = napari.Viewer(title="TopoMeta-SAM2 — ExOne instance annotation")

    class AnnotationPanel(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.index = project.sample_ids.index(start_sample) if start_sample else 0
            self.loading = False
            self.dirty = False
            self.image_layer = None
            self.initial_layer = None
            self.overlay_layer = None
            self.labels_layer = None
            self.autosave = QTimer(self)
            self.autosave.setSingleShot(True)
            self.autosave.setInterval(1200)
            self.autosave.timeout.connect(self.save_current)

            self.sample_label = QLabel()
            self.metadata_label = QLabel()
            self.qc_label = QLabel("QC not run")
            self.qc_label.setWordWrap(True)
            self.annotator_edit = QLineEdit(annotator)
            self.reviewer_edit = QLineEdit()
            self.status_combo = QComboBox()
            self.status_combo.addItems(("pending", "needs_revision", "passed", "reconciled"))
            self.notes_edit = QPlainTextEdit()
            self.notes_edit.setPlaceholderText("Ambiguous boundaries, pores/artifacts, or QC decisions…")
            self.notes_edit.setMaximumHeight(100)

            previous_button = QPushButton("← Previous")
            next_button = QPushButton("Next →")
            unfinished_button = QPushButton("Next unfinished")
            save_button = QPushButton("Save now")
            complete_button = QPushButton("Save + mark complete")
            qc_button = QPushButton("Run structural QC")
            relabel_button = QPushButton("Relabel IDs 1…N")
            quit_button = QPushButton("Save and quit")
            previous_button.clicked.connect(lambda: self.navigate(-1))
            next_button.clicked.connect(lambda: self.navigate(1))
            unfinished_button.clicked.connect(self.next_unfinished)
            save_button.clicked.connect(self.save_current)
            complete_button.clicked.connect(self.mark_complete)
            qc_button.clicked.connect(self.run_qc)
            relabel_button.clicked.connect(self.relabel_ids)
            quit_button.clicked.connect(self.quit_application)

            navigation = QHBoxLayout()
            navigation.addWidget(previous_button)
            navigation.addWidget(next_button)
            form = QFormLayout()
            form.addRow("Annotator", self.annotator_edit)
            form.addRow("QC reviewer", self.reviewer_edit)
            form.addRow("QC status", self.status_combo)
            layout = QVBoxLayout(self)
            layout.addWidget(self.sample_label)
            layout.addWidget(self.metadata_label)
            layout.addLayout(navigation)
            layout.addWidget(unfinished_button)
            layout.addLayout(form)
            layout.addWidget(QLabel("Annotation notes"))
            layout.addWidget(self.notes_edit)
            layout.addWidget(save_button)
            layout.addWidget(complete_button)
            layout.addWidget(qc_button)
            layout.addWidget(relabel_button)
            layout.addWidget(quit_button)
            layout.addWidget(self.qc_label)
            layout.addStretch(1)

            self.annotator_edit.textChanged.connect(self.mark_dirty)
            self.reviewer_edit.textChanged.connect(self.mark_dirty)
            self.status_combo.currentTextChanged.connect(self.mark_dirty)
            self.notes_edit.textChanged.connect(self.mark_dirty)
            self.load_current()

        @property
        def sample_id(self) -> str:
            return project.sample_ids[self.index]

        def mark_dirty(self, *_args) -> None:
            if self.loading:
                return
            self.dirty = True
            self.autosave.start()

        def _mask_changed(self, _event=None) -> None:
            self.mark_dirty()

        def load_current(self) -> None:
            self.loading = True
            sample_id = self.sample_id
            row = project.by_id[sample_id]
            image, mask = project.load(sample_id)
            initial = project.initial_mask(sample_id)
            overlay = project.overlay(sample_id)
            if self.image_layer is None:
                self.image_layer = viewer.add_image(image, name="RGB image")
                if overlay is not None:
                    self.overlay_layer = viewer.add_image(overlay, name="SAM2 reference overlay", visible=False)
                if initial is not None:
                    self.initial_layer = viewer.add_labels(
                        initial, name="Initial SAM2 (read-only)", visible=False, opacity=0.45
                    )
                    self.initial_layer.editable = False
                self.labels_layer = viewer.add_labels(mask, name="Editable instances", opacity=0.55)
                self.labels_layer.preserve_labels = True
                self.labels_layer.contiguous = True
                self.labels_layer.events.data.connect(self._mask_changed)
            else:
                self.image_layer.data = image
                if self.overlay_layer is not None and overlay is not None:
                    self.overlay_layer.data = overlay
                if self.initial_layer is not None and initial is not None:
                    self.initial_layer.data = initial
                self.labels_layer.data = mask
            self.labels_layer.selected_label = int(mask.max()) + 1
            viewer.layers.selection.active = self.labels_layer
            viewer.reset_view()

            self.annotator_edit.setText(row.get("annotator", "") or self.annotator_edit.text())
            self.reviewer_edit.setText(row.get("qc_reviewer", ""))
            qc_status = row.get("qc_status", "pending")
            self.status_combo.setCurrentText(qc_status if qc_status in {
                "pending", "needs_revision", "passed", "reconciled"
            } else "pending")
            self.notes_edit.setPlainText(row.get("annotation_notes", ""))
            mode = "independent blank-mask agreement" if project.agreement_mode else row.get("selection_stratum", "")
            self.sample_label.setText(
                f"<b>{self.index + 1}/{len(project.sample_ids)} — {sample_id}</b>"
            )
            self.metadata_label.setText(
                f"Mode/stratum: {mode}<br>Annotation: {row.get('annotation_status', 'not_started')}"
                f"<br>Initial instances: {row.get('instance_count', 'n/a')}"
                f" | difficulty: {float(row.get('difficulty_score', 0)):.3f}"
            )
            self.qc_label.setText("QC not run for current edits")
            self.loading = False
            self.dirty = False

        def save_current(self, *, annotation_status: str | None = None) -> bool:
            if self.loading or self.labels_layer is None:
                return False
            try:
                qc = project.save(
                    self.sample_id,
                    np.asarray(self.labels_layer.data),
                    annotator=self.annotator_edit.text(),
                    notes=self.notes_edit.toPlainText(),
                    annotation_status=annotation_status,
                    qc_status=self.status_combo.currentText(),
                    qc_reviewer=self.reviewer_edit.text(),
                )
            except Exception as exc:
                QMessageBox.critical(self, "Save failed", str(exc))
                return False
            self.dirty = False
            self.qc_label.setText(
                f"Autosaved — {qc.status}; instances={qc.instance_count}; "
                f"disconnected IDs={qc.disconnected_instance_ids}; tiny={qc.instances_smaller_than_4px}"
            )
            return True

        def navigate(self, step: int) -> None:
            self.autosave.stop()
            if self.dirty and not self.save_current():
                return
            self.index = (self.index + step) % len(project.sample_ids)
            self.load_current()

        def next_unfinished(self) -> None:
            if self.dirty and not self.save_current():
                return
            for offset in range(1, len(project.sample_ids) + 1):
                index = (self.index + offset) % len(project.sample_ids)
                row = project.by_id[project.sample_ids[index]]
                if row.get("annotation_status") != "complete":
                    self.index = index
                    self.load_current()
                    return
            QMessageBox.information(self, "Annotation", "Every image is marked complete.")

        def run_qc(self) -> None:
            qc = validate_mask(np.asarray(self.labels_layer.data), self.image_layer.data.shape[:2])
            self.qc_label.setText(
                f"{qc.status}: instances={qc.instance_count}; foreground={qc.foreground_fraction:.3f}; "
                f"disconnected IDs={qc.disconnected_instance_ids}; tiny={qc.instances_smaller_than_4px}; "
                f"warnings={qc.warnings or 'none'}"
            )

        def mark_complete(self) -> None:
            if not self.annotator_edit.text().strip():
                QMessageBox.warning(self, "Missing annotator", "Enter the annotator name before completion.")
                return
            qc = validate_mask(np.asarray(self.labels_layer.data), self.image_layer.data.shape[:2])
            if qc.errors:
                QMessageBox.critical(self, "QC failed", qc.errors)
                return
            if qc.warnings:
                response = QMessageBox.question(
                    self, "QC warnings", f"{qc.warnings}\n\nMark complete anyway?"
                )
                if response != QMessageBox.Yes:
                    return
            if self.save_current(annotation_status="complete"):
                project.by_id[self.sample_id]["annotation_status"] = "complete"
                self.metadata_label.setText(self.metadata_label.text().replace("in_progress", "complete").replace("not_started", "complete"))

        def relabel_ids(self) -> None:
            response = QMessageBox.question(
                self, "Relabel instances", "Renumber positive IDs contiguously without changing pixels?"
            )
            if response == QMessageBox.Yes:
                self.labels_layer.data = relabel_contiguous(np.asarray(self.labels_layer.data))
                self.labels_layer.selected_label = int(self.labels_layer.data.max()) + 1
                self.mark_dirty()

        def quit_application(self) -> None:
            self.autosave.stop()
            if self.dirty and not self.save_current():
                return
            application = QApplication.instance()
            if application is not None:
                application.quit()

    panel = AnnotationPanel()
    viewer.window.add_dock_widget(panel, name="Annotation workflow", area="right")
    viewer.bind_key("Control-S", lambda _viewer: panel.save_current())
    viewer.bind_key("PageUp", lambda _viewer: panel.navigate(-1))
    viewer.bind_key("PageDown", lambda _viewer: panel.navigate(1))
    viewer.bind_key("Control-Enter", lambda _viewer: panel.mark_complete())
    viewer.bind_key("Control-Q", lambda _viewer: panel.quit_application())
    app = QApplication.instance()
    if app is not None:
        app.setQuitOnLastWindowClosed(True)
        app.aboutToQuit.connect(lambda: panel.save_current() if panel.dirty else None)
        viewer.window._qt_window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        original_close_event = viewer.window._qt_window.closeEvent

        def close_event(event) -> None:
            if panel.dirty:
                panel.save_current()
            original_close_event(event)
            QTimer.singleShot(0, app.quit)

        viewer.window._qt_window.closeEvent = close_event
    napari.run()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--annotator", default="")
    parser.add_argument("--agreement-mode", action="store_true")
    parser.add_argument(
        "--stratum", choices=("all", "population_random", "challenge_enriched"), default="all"
    )
    parser.add_argument("--start-sample")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    project = AnnotationProject(
        args.package, agreement_mode=args.agreement_mode, stratum=args.stratum
    )
    if args.start_sample and args.start_sample not in project.sample_ids:
        raise SystemExit(f"Unknown or filtered sample: {args.start_sample}")
    if args.check_only:
        counts = {}
        for row in project.rows:
            counts[row.get("annotation_status", "unknown")] = counts.get(row.get("annotation_status", "unknown"), 0) + 1
        print(f"package={project.package}")
        print(f"mode={'agreement' if args.agreement_mode else 'primary'} samples={len(project.sample_ids)}")
        print(f"status_counts={counts}")
        return
    run_gui(project, annotator=args.annotator, start_sample=args.start_sample)


if __name__ == "__main__":
    main()
