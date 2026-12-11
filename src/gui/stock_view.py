"""Component sourcing view with direct Octopart searches."""

from __future__ import annotations

from urllib.parse import quote_plus

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.ai.schemas import CircuitSpec, ComponentSpec


class StockView(QWidget):
    """Lists generated parts and opens their live Octopart search pages."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._spec: CircuitSpec | None = None
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        title = QLabel("Live Component Stock")
        title.setObjectName("titleLabel")
        layout.addWidget(title)

        self._description = QLabel(
            "Select a component to open its current Octopart search page for "
            "availability, pricing, and distributor offers."
        )
        self._description.setWordWrap(True)
        self._description.setObjectName("subtitleLabel")
        layout.addWidget(self._description)

        self._table = QTableWidget(0, 5)
        self._table.setHorizontalHeaderLabels(["Ref", "Value", "Package", "MPN", "Octopart"])
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setAlternatingRowColors(True)
        header = self._table.horizontalHeader()
        for column in range(4):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self._table, 1)

        footer = QHBoxLayout()
        self._count = QLabel("Generate a circuit to see its components.")
        self._count.setObjectName("subtitleLabel")
        footer.addWidget(self._count)
        footer.addStretch()
        self._open_selected = QPushButton("Open Selected on Octopart")
        self._open_selected.setObjectName("secondaryButton")
        self._open_selected.setEnabled(False)
        self._open_selected.clicked.connect(self._open_selected_part)
        footer.addWidget(self._open_selected)
        layout.addLayout(footer)

    @staticmethod
    def search_url(component: ComponentSpec) -> str:
        """Return the public Octopart search URL for the best available identifier."""
        query = component.manufacturer_pn or component.value or component.package or component.ref
        return f"https://octopart.com/search?q={quote_plus(query)}"

    def load_circuit(self, spec: CircuitSpec) -> None:
        self._spec = spec
        self._table.setRowCount(0)
        for component in spec.components:
            row = self._table.rowCount()
            self._table.insertRow(row)
            self._table.setItem(row, 0, QTableWidgetItem(component.ref))
            self._table.setItem(row, 1, QTableWidgetItem(component.value))
            self._table.setItem(row, 2, QTableWidgetItem(component.package))
            self._table.setItem(row, 3, QTableWidgetItem(component.manufacturer_pn))
            button = QPushButton("Open")
            button.clicked.connect(lambda _checked=False, c=component: self._open_component(c))
            self._table.setCellWidget(row, 4, button)
        self._count.setText(f"{spec.component_count} component(s) ready for sourcing.")
        self._open_selected.setEnabled(spec.component_count > 0)

    def _open_component(self, component: ComponentSpec) -> None:
        QDesktopServices.openUrl(QUrl(self.search_url(component)))

    def _open_selected_part(self) -> None:
        if not self._spec:
            return
        row = self._table.currentRow()
        if row < 0:
            row = 0
        self._open_component(self._spec.components[row])
