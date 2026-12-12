"""``estatelens fetch`` then ``estatelens run``. Nothing else is needed."""

from __future__ import annotations

import argparse
import json

from . import advice, report, sources


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="estatelens", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help="download the images, estate returns and guidance")
    commands.add_parser("run", help="run every experiment and write reports/report.json")
    asked = commands.add_parser("ask", help="ask the guidance a question")
    asked.add_argument("question", nargs="+")
    commands.add_parser("show", help="print the headline numbers from the last run")

    arguments = parser.parse_args(argv)

    if arguments.command == "fetch":
        counts = sources.fetch_all()
        advice.fetch()
        print(json.dumps(counts, indent=1))
        return 0

    if arguments.command == "run":
        report.run()
        return 0

    if arguments.command == "ask":
        question = " ".join(arguments.question)
        retriever = advice.Retriever()
        threshold = advice.calibrate(retriever)["threshold"]
        answer = advice.advise(question, retriever, threshold=threshold)
        if not answer["answered"]:
            print(f"No answer: {answer['reason']} (confidence {answer['confidence']:.2f})")
            return 0
        for line in answer["lines"]:
            print(f"- {line['sentence'].strip()}")
            print(f"    {line['citation']}")
        return 0

    path = report.REPORTS / "report.json"
    if not path.exists():
        print("No report yet. Run `estatelens run` first.")
        return 1
    loaded = json.loads(path.read_text())
    print(json.dumps({key: loaded[key] for key in ("vision", "deterioration") if key in loaded}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
