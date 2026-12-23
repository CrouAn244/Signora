"""Màu và kiểu chữ. Cỡ chữ lớn để đọc được từ cuối phòng khi trình chiếu."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

INK = "#14252B"
MUTED = "#52676E"
LINE = "#C9D6D9"
PAPER = "#EEF3F4"
SURFACE = "#FFFFFF"
ACCENT = "#0A5C70"
ACCENT_SOFT = "#D6E9EE"
WARN = "#8A5200"
WARN_SOFT = "#FFECC7"
STOP = "#B3261E"
STOP_SOFT = "#FBDDD9"
GOOD = "#1C6B3A"
GOOD_SOFT = "#D8F0DF"

# Cặp cam/xanh phân biệt được cả với người mù màu đỏ-lục.
LEFT_HAND = "#FF9F1C"
RIGHT_HAND = "#3FA7FF"
BODY = "#F4F7F8"

STYLE = f"""
* {{ font-family: "Segoe UI"; font-size: 17px; color: {INK}; }}
QMainWindow, QWidget#page {{ background: {PAPER}; }}
QToolTip {{ background: {INK}; color: white; border: 0; padding: 6px; }}

QTabWidget::pane {{ border: 0; border-top: 2px solid {LINE}; background: {PAPER}; }}
QTabBar::tab {{
  background: transparent; color: {MUTED}; font-size: 20px; font-weight: 600;
  padding: 10px 22px; margin-right: 4px; border-bottom: 4px solid transparent;
}}
QTabBar::tab:selected {{ color: {ACCENT}; border-bottom-color: {ACCENT}; }}
QTabBar::tab:hover:!selected {{ color: {INK}; }}
QTabBar::tab:focus {{ color: {INK}; }}

QFrame#panel, QFrame#card {{
  background: {SURFACE}; border: 1px solid {LINE}; border-radius: 10px;
}}
QFrame#card[state="unknown"] {{ background: {WARN_SOFT}; border-color: {WARN}; }}
QFrame#card[state="redo"] {{ background: {ACCENT_SOFT}; border: 2px dashed {ACCENT}; }}
QFrame#card[state="missing"] {{ background: {STOP_SOFT}; border-color: {STOP}; }}
QFrame#card[state="confirmed"] {{ background: {GOOD_SOFT}; border-color: {GOOD}; }}
QFrame#card[selected="true"] {{ border: 3px solid {ACCENT}; }}

QLabel#brand {{ font-size: 26px; font-weight: 700; color: {ACCENT}; }}
QLabel#title {{ font-size: 20px; font-weight: 600; }}
QLabel#word {{ font-size: 60px; font-weight: 700; }}
QLabel#entryWord {{ font-size: 40px; font-weight: 700; }}
QLabel#cardWord {{ font-size: 27px; font-weight: 700; }}
QLabel#chain {{ font-size: 22px; color: {MUTED}; }}
QLabel#muted, QLabel#score {{ color: {MUTED}; }}
QLabel#error {{ color: {STOP}; font-weight: 600; }}
QLabel#badge {{
  background: {WARN_SOFT}; color: {WARN}; border-radius: 6px; padding: 2px 9px;
  font-size: 15px; font-weight: 600;
}}
QFrame#card[state="unknown"] QLabel#badge {{ background: {SURFACE}; }}
QLabel#status {{ border-radius: 6px; padding: 5px 12px; font-weight: 600; }}
QLabel#status[state="ok"] {{ background: {GOOD_SOFT}; color: {GOOD}; }}
QLabel#status[state="wait"] {{ background: {WARN_SOFT}; color: {WARN}; }}
QLabel#status[state="bad"] {{ background: {STOP_SOFT}; color: {STOP}; }}
QLabel#banner {{ background: {STOP_SOFT}; color: {STOP}; padding: 10px 16px; font-weight: 600; }}
QLabel#aiNote {{ background: {WARN_SOFT}; color: {WARN}; border-radius: 6px; padding: 8px 12px; }}

QPushButton {{
  background: {SURFACE}; border: 1px solid {MUTED}; border-radius: 8px;
  padding: 8px 16px; font-weight: 600;
}}
QPushButton:hover {{ background: {ACCENT_SOFT}; border-color: {ACCENT}; }}
QPushButton:focus {{ border: 2px solid {ACCENT}; padding: 7px 15px; }}
QPushButton:checked {{ background: {ACCENT_SOFT}; border-color: {ACCENT}; color: {ACCENT}; }}
QPushButton:disabled {{ color: #93A3A8; border-color: {LINE}; background: {PAPER}; }}
QPushButton#primary {{ background: {ACCENT}; color: white; border-color: {ACCENT}; }}
QPushButton#primary:hover {{ background: #084657; }}
QPushButton#primary:focus {{ border: 2px solid {INK}; }}
QPushButton#stop {{ background: {STOP}; color: white; border-color: {STOP}; }}
QPushButton#stop:hover {{ background: #8E1D17; }}
QPushButton#primary:disabled, QPushButton#stop:disabled {{
  background: {LINE}; color: {MUTED}; border-color: {LINE};
}}
QPushButton#choice {{ text-align: left; }}
QPushButton#small {{ padding: 4px 10px; font-size: 15px; }}
QPushButton#small:focus {{ padding: 3px 9px; }}

QLineEdit, QPlainTextEdit, QComboBox, QListWidget {{
  background: {SURFACE}; border: 1px solid {MUTED}; border-radius: 8px; padding: 7px 10px;
  selection-background-color: {ACCENT}; selection-color: white;
}}
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus {{ border: 2px solid {ACCENT}; }}
QLineEdit#sentence {{ font-size: 28px; font-weight: 600; }}
QPlainTextEdit#query {{ font-size: 24px; }}
QComboBox::drop-down {{ border: 0; width: 28px; }}
QComboBox QAbstractItemView {{ background: {SURFACE}; selection-background-color: {ACCENT}; }}
QListWidget::item {{ padding: 6px 2px; }}
QScrollArea, QScrollArea > QWidget > QWidget#flow {{ background: transparent; border: 0; }}
QProgressBar {{
  background: {ACCENT_SOFT}; border: 0; border-radius: 5px; min-height: 10px; max-height: 10px;
}}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 5px; }}
QCheckBox {{ spacing: 8px; }}
QScrollBar:vertical {{ background: transparent; width: 12px; margin: 0; }}
QScrollBar::handle:vertical {{
  background: {MUTED}; border-radius: 4px; min-height: 36px; margin: 2px;
}}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QMenu {{ background: {SURFACE}; border: 1px solid {MUTED}; padding: 4px; }}
QMenu::item {{ padding: 8px 18px; }}
QMenu::item:selected {{ background: {ACCENT_SOFT}; }}
"""


def apply_theme(app: QApplication) -> None:
    """Luôn dùng nền sáng: máy để chế độ tối thì ô chọn, thanh cuộn của hệ thống lệch màu."""
    app.setStyle("Fusion")
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    palette = app.palette()
    palette.setColor(QPalette.ColorRole.Accent, QColor(ACCENT))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(ACCENT))
    app.setPalette(palette)
