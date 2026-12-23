"""Hàng đợi sinh ảnh minh hoạ (SN-032). Script này không gọi mạng: An tự đưa outbox vào Antigravity.

  init                                    tạo legal-basis.json để điền
  enqueue --batch pilot-1 --words mẹ,cơm  xếp các bước của từ đã duyệt khung
  take --count 3                          đánh dấu đã gửi và xuất outbox/job-NNNNN
  receive JOB TỆP --model TÊN             nhận ảnh kết quả vào staging
  fail JOB MÃ                             xác nhận lần gửi hỏng; enqueue lại sẽ thử lần mới
  cancel-queued                           bỏ các job chưa gửi
  status                                  số job theo trạng thái và job đang chờ kết quả

Hướng dẫn: docs/illustrations/README.md
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from ml.data.manifests import load_manifest
from ml.illustrations.jobs import BASIS_TEMPLATE, DEFAULT_WORK, JobError, JobQueue
from ml.illustrations.refs import DEFAULT_ROOT, RefError, RefStore


def label_ids(words: str) -> list[int]:
    known = {label.label_vi: label.label_id for label in load_manifest("app-demo").labels}
    wanted = [word.strip() for word in words.split(",") if word.strip()]
    unknown = [word for word in wanted if word not in known]
    if unknown or not wanted:
        raise JobError(f"không có trong từ vựng app: {', '.join(unknown) or '(trống)'}")
    return [known[word] for word in wanted]


def run(args: argparse.Namespace, queue: JobQueue) -> None:
    if args.command == "init":
        path = queue.root / "legal-basis.json"
        if path.exists():
            raise JobError(f"{path} đã có, không ghi đè")
        path.write_text(json.dumps(BASIS_TEMPLATE, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"điền căn cứ vào {path}")
    elif args.command == "enqueue":
        print(f"thêm {queue.enqueue(args.batch, label_ids(args.words))} job")
    elif args.command == "take":
        for job, folder in queue.take(args.count):
            print(f"job {job.job_id}: bước {job.step_index}/{job.step_count}, gửi từ {folder}")
    elif args.command == "receive":
        job = queue.receive(args.job, args.file, model=args.model, session_ref=args.session)
        print(f"đã nhận job {job.job_id} vào {queue.results / str(job.result_name)}")
    elif args.command == "fail":
        queue.fail(args.job, args.code)
        print(f"job {args.job}: hỏng ({args.code})")
    elif args.command == "cancel-queued":
        print(f"bỏ {queue.cancel_queued()} job chưa gửi")
    else:
        print(json.dumps(queue.summary(), ensure_ascii=False))
        for job in queue.jobs("sent"):
            print(f"  đang chờ kết quả: job {job.job_id}, gửi lúc {job.sent_at}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--refs", type=Path, default=DEFAULT_ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "cancel-queued", "status"):
        commands.add_parser(name)
    enqueue = commands.add_parser("enqueue")
    enqueue.add_argument("--batch", required=True)
    enqueue.add_argument("--words", required=True, help="các từ cách nhau dấu phẩy")
    commands.add_parser("take").add_argument("--count", type=int, default=1)
    receive = commands.add_parser("receive")
    receive.add_argument("job", type=int)
    receive.add_argument("file", type=Path)
    receive.add_argument("--model", required=True)
    receive.add_argument("--session", help="mã phiên, không dán nội dung hội thoại")
    fail = commands.add_parser("fail")
    fail.add_argument("job", type=int)
    fail.add_argument("code", help="ví dụ quota, no_image, refused, wrong_file")
    args = parser.parse_args(argv)
    try:
        with JobQueue(args.work, RefStore(args.refs)) as queue:
            run(args, queue)
    except (JobError, RefError) as error:
        print(f"Không làm được: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
