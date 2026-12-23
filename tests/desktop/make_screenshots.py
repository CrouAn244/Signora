"""Chạy app thật với API giả và camera hình que, chụp các trạng thái chính vào docs/desktop/.

python -m tests.desktop.make_screenshots [thư mục ra]
"""

import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from apps.desktop.camera import CameraState
from apps.desktop.config import Settings
from apps.desktop.context import ApiState
from apps.desktop.main_window import MainWindow
from apps.desktop.theme import apply_theme
from signora.contracts.lookup import (
    Entry,
    IllustrationSet,
    IllustrationStep,
    LookupRequest,
    LookupResponse,
    Match,
    UnsupportedPart,
)
from signora.contracts.results import SegmentStatus
from tests.desktop.fake_api import FakeApi, segment
from tests.desktop.synthetic import SyntheticBackend, SyntheticCamera, clip, step_image

OK, UNSURE = SegmentStatus.ACCEPTED, SegmentStatus.UNCERTAIN
SOURCE = "VieSign (README), nguồn YouTube/QIPEDC; chưa truy vết được URL từng video"
RIGHTS = "chưa xác minh, chỉ phát trong demo local phục vụ học tập"


def lookup(request: LookupRequest) -> LookupResponse:
    text = request.text

    def entry(name: str, region: str | None = None, **more: object) -> Entry:
        return Entry.model_validate(
            {
                "entry_id": name,
                "label_vi": name,
                "region": region,
                "attribution": SOURCE,
                "rights_status": RIGHTS,
            }
            | more
        )

    steps = IllustrationSet(
        illustration_set_version="v1",
        steps=[
            IllustrationStep(
                step_index=i + 1,
                step_count=3,
                description_vi=note,
                image_url=f"/v1/media/step{i}.png",
            )
            for i, note in enumerate(
                (
                    "Hai tay buông ngang bụng, lòng bàn tay hướng vào người.",
                    "Tay trái đưa lên ngang vai, các ngón khép.",
                    "Hạ tay về vị trí ban đầu.",
                )
            )
        ],
    )
    variants = {
        "uống nước": [
            entry("uống nước", video_url="/v1/media/clip.mp4", illustrations=steps),
            entry("uống nước 2", "Hà Nội", video_url="/v1/media/clip.webm"),
        ],
        "bác sĩ": [entry("bác sĩ")],
        "đau đầu": [entry("đau đầu", video_url="/v1/media/clip.webm")],
    }
    matches, missing = [], []
    for word, kind in (("uống nước", "longest"), ("bác sĩ", "exact")):
        if (at := text.find(word)) >= 0:
            matches.append(
                Match.model_validate(
                    {
                        "start": at,
                        "end": at + len(word),
                        "text": word,
                        "label_vi": word,
                        "match_type": kind,
                        "score": 1,
                        "needs_confirmation": False,
                        "variants": variants[word],
                    }
                )
            )
    unknown = {"không": "từ phủ định, chưa có ký hiệu"} | dict.fromkeys(
        ("nhức đầu", "tôi"), "ngoài từ điển"
    )
    for word, reason in unknown.items():
        if (at := text.find(word)) >= 0:
            missing.append(UnsupportedPart(start=at, end=at + len(word), text=word, reason=reason))
    if (at := text.find("nhức đầu")) >= 0:
        matches.append(
            Match(
                start=at,
                end=at + 8,
                text="nhức đầu",
                label_vi="đau đầu",
                match_type="semantic",
                score=0.83,
                needs_confirmation=True,
                variants=variants["đau đầu"],
            )
        )
    return LookupResponse(
        text=text, matches=matches, unsupported_parts=missing, catalog_version="demo-c1"
    )


class Shooter:
    def __init__(self, app: QApplication, window: MainWindow, folder: Path) -> None:
        self.app, self.window, self.folder = app, window, folder

    def wait(self, condition: Callable[[], object], timeout: float = 15) -> None:
        deadline = time.monotonic() + timeout
        while not condition():
            if time.monotonic() > deadline:
                raise TimeoutError("quá hạn chờ trạng thái để chụp")
            self.app.processEvents()
            time.sleep(0.005)

    def pause(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        self.wait(lambda: time.monotonic() > end)

    def shoot(self, name: str) -> None:
        self.pause(0.3)
        self.window.grab().save(str(self.folder / f"{name}.png"))
        print(name)


def main() -> int:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/desktop").resolve()
    folder.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "0")
    app = QApplication(sys.argv[:1])
    apply_theme(app)
    with FakeApi() as api:
        script = api.script
        script.lookup = lookup
        script.media = {
            "clip.mp4": ("video/mp4", clip(".mp4")),
            "clip.webm": ("video/webm", clip(".webm")),
            **{f"step{i}.png": ("image/png", step_image(i * 0.7)) for i in range(3)},
        }
        window = MainWindow(
            Settings(api_url=api.url, countdown_s=2), SyntheticBackend(), SyntheticCamera
        )
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)  # vẽ thật nhưng không hiện ra
        window.resize(1366, 768)
        window.show()
        shot = Shooter(app, window, folder)
        word, sequence, tra = window.word, window.sequence, window.lookup

        shot.wait(lambda: window.context.state is ApiState.READY)
        shot.shoot("mot-tu-trong")
        window.camera.start()
        shot.wait(lambda: window.camera.state is CameraState.ON)
        word.panel.toggle()
        shot.shoot("mot-tu-dem-nguoc")
        shot.wait(lambda: word._recorder)
        shot.pause(0.6)
        shot.shoot("mot-tu-dang-ghi")
        script.recognize = lambda _: segment(["cảm ơn", "xin lỗi", "chào*"])
        word.panel.toggle()
        shot.wait(lambda: word.card)
        shot.shoot("mot-tu-ket-qua")
        word.confirm()
        word.panel.toggle()
        shot.wait(lambda: word._recorder)
        script.recognize = lambda _: segment(["uống*", "ăn", "muốn*"], status=UNSURE)
        shot.pause(0.3)
        word.panel.toggle()
        shot.wait(lambda: word.card)
        shot.shoot("mot-tu-chua-chac")

        window.tabs.setCurrentIndex(1)
        script.frames_per_segment = 12
        script.stream_words = [
            (["bác sĩ", "y tá", "bệnh viện"], OK),
            (["ở", "đi", "về"], OK),
            (["đi", "đâu", "nhà*"], UNSURE),
            (["đâu", "nào", "ai*"], OK),
        ]
        sequence.panel.toggle()
        shot.wait(lambda: len(sequence.deck.cards) == 4)
        shot.shoot("chuoi-dang-nhan")
        sequence._delete(sequence.deck.cards[2].card_id)
        sequence.panel.toggle()
        shot.wait(lambda: sequence._session is None)
        sequence.confirm()
        script.stream_words = [(["bạn*", "tôi", "nó"], OK), (["khỏe*", "vui", "học*"], OK)]
        sequence.panel.toggle()
        shot.wait(lambda: len(sequence.deck.cards) == 2)
        sequence._redo(sequence.deck.cards[1].card_id)
        sequence.panel.toggle()
        shot.wait(lambda: sequence._session is None)
        shot.shoot("chuoi-xac-nhan")

        window.tabs.setCurrentIndex(2)
        shot.shoot("tra-cuu-trong")
        tra.query.setPlainText("bác sĩ 😀, tôi nhức đầu, không uống nước")
        tra.search()
        shot.wait(lambda: tra.parts)
        shot.shoot("tra-cuu-chua-co-clip")
        tra.select(len(tra.parts) - 1)
        shot.wait(lambda: tra.entry.player.frames_shown > 12)
        shot.shoot("tra-cuu-clip")
        tra.entry.show_steps.click()
        tra.entry.steps.next.click()
        shot.pause(0.5)
        shot.shoot("tra-cuu-minh-hoa")
        ache = next(i for i, part in enumerate(tra.parts) if part.candidates)
        tra.confirm(ache, tra.parts[ache].candidates[0])
        shot.wait(lambda: tra.entry.player.frames_shown > 12)
        shot.shoot("tra-cuu-xac-nhan-goi-y")

        window.tabs.setCurrentIndex(0)
        window.camera._fail("Camera ngừng gửi hình")
        window.camera.blocked = True
        window.camera.state_changed.emit(CameraState.ERROR)
        script.version = script.version.model_copy(update={"extractor_version": "khac-2"})
        window.context.check_api()
        shot.wait(lambda: window.context.state is ApiState.INCOMPATIBLE)
        shot.shoot("loi-camera-va-phien-ban")
        window.close()
        assert window.clean
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
