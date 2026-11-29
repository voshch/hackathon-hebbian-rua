"""Procedures extracted from successful agent runs, one markdown file per task.

Each file under kb/procedures/ has a header of `key: <json>` lines that says what
it matches and how often it worked, and a body with the grounding: the calls that
worked, the outcome, and the failures that came before a fix.
"""

import argparse
import itertools
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
INSTRUCTION = "Instruction: "
LOOKING = {"preview_pose", "observe", "finish"}
FAILED = re.compile(
    r"\b(unclear|impossible|cannot|can't|could not|couldn't|unable|failed|"
    r"not possible|not reachable|unreachable|no \w+ (is )?defined)\b",
    re.IGNORECASE,
)
CORRECTION = re.compile(r"^(no|nope|wrong|undo|not that|that's not|again)\b", re.I)
RELATIVE = re.compile(
    r"\b(up|down|left|right|front|forward|back|backward|turn|rotate|more|bit|"
    r"little|by|further|higher|lower)\b"
)
ABSOLUTE = re.compile(
    r"\b(as possible|all the way|max|maximum|highest|lowest|home|reset)\b"
)
OUTCOME_KEYS = ("status", "state", "outcome", "detail", "reason", "advice", "error")
STOP_WORDS = {"the", "a", "an", "please", "to", "of", "and", "it", "you", "your"}
MIN_SCORE = 0.5
MIN_OVERLAP = 0.75


def data_directory() -> Path:
    return Path(os.environ.get("HACKATHON_DATA") or REPO_ROOT / "data")


def root() -> Path:
    return Path(
        os.environ.get("HACKATHON_PROCEDURES") or REPO_ROOT / "kb" / "procedures"
    )


def normalize(task: str) -> str:
    text = task.lower()
    text = re.sub(r"(\d)([a-z])", r"\1 \2", text)
    return " ".join(re.findall(r"\d+(?:\.\d+)?|[a-z']+", text))


def key(task: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", normalize(task)).strip("_")[:80]


def instruction(task: str) -> tuple[str, bool]:
    """The user's own words from a task that may carry injected context, and whether it did."""
    if INSTRUCTION in task:
        return task.rsplit(INSTRUCTION, 1)[1].strip(), True
    return task.strip(), False


def _outcomes(value: Any) -> list[str]:
    found: list[str] = []
    if isinstance(value, list):
        for item in value:
            found += _outcomes(item)
    elif isinstance(value, dict):
        for name, item in value.items():
            if name in ("jaw_yaw_ranges", "requested"):
                continue
            if name in OUTCOME_KEYS and isinstance(item, str):
                found.append(item)
            else:
                found += _outcomes(item)
    return list(dict.fromkeys(found))


def _completed(entry: dict[str, Any]) -> bool:
    if entry["is_error"]:
        return False
    result = entry["result"]
    if isinstance(result, dict) and isinstance(result.get("phase"), dict):
        return result["phase"].get("state") == "completed"
    return True


@dataclass
class Attempt:
    source: str
    task: str
    entries: list[dict[str, Any]] = field(default_factory=list)
    corrected: bool = False
    guided: bool = False

    @property
    def reason(self) -> str:
        last = self.entries[-1]
        return last["arguments"]["reason"] if last["tool"] == "finish" else ""

    @property
    def actions(self) -> list[dict[str, Any]]:
        return [entry for entry in self.entries if entry["tool"] not in LOOKING]

    @property
    def worked(self) -> bool:
        return (
            bool(self.reason)
            and not FAILED.search(self.reason)
            and not self.corrected
            and any(_completed(entry) for entry in self.actions)
        )

    @property
    def looked(self) -> int:
        """preview_pose and observe calls before the first move."""
        count = 0
        for entry in self.entries:
            if entry["tool"] not in LOOKING:
                break
            count += entry["tool"] != "finish"
        return count


def attempts(directory: Path | None = None) -> list[Attempt]:
    """Every instruction in every recorded transcript, oldest first."""
    found: list[Attempt] = []
    base = (directory or data_directory()) / "agents"
    for path in sorted(base.glob("*/*/transcript.jsonl"), key=lambda p: p.parent.name):
        run = f"{path.parent.parent.name}/{path.parent.name}"
        mine: list[Attempt] = []
        for line in path.read_text().splitlines():
            entry = json.loads(line)
            task, guided = instruction(entry["task"])
            if task.startswith("/"):
                continue
            last = mine[-1] if mine else None
            if (
                last is None
                or last.task != task
                or last.entries[-1]["tool"] == "finish"
            ):
                last = Attempt(f"{run}#{len(mine)}", task, guided=guided)
                mine.append(last)
            last.entries.append(entry)
        for before, after in itertools.pairwise(mine):
            before.corrected = bool(CORRECTION.match(after.task))
        found += mine
    return found


def _call(entry: dict[str, Any]) -> str:
    return f"{entry['tool']} {json.dumps(entry['arguments'])}"


def _failures(attempt: Attempt) -> list[str]:
    lines = []
    actions = attempt.actions
    for number, entry in enumerate(actions):
        if _completed(entry):
            continue
        what = "; ".join(_outcomes(entry["result"]))[:300] or "error"
        fix = next(
            (later for later in actions[number + 1 :] if _completed(later)), None
        )
        lines.append(f"- {entry['tool']} went {what}")
        if fix is not None:
            lines.append(f"  then worked: {_call(fix)}")
    return lines


def _objects(task: str) -> list[str]:
    try:
        from hackathon import kb
    except ImportError:
        return []
    words = f"_{key(task)}_"
    return [name for name in kb.objects() if f"_{name}_" in words]


@dataclass
class Procedure:
    path: Path
    header: dict[str, Any]
    body: str

    @property
    def score(self) -> float:
        return (self.header["successes"] + 1) / (self.header["tries"] + 2)


def _write(path: Path, header: dict[str, Any], body: str) -> None:
    lines = ["---", *(f"{name}: {json.dumps(value)}" for name, value in header.items())]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join([*lines, "---", body.rstrip(), ""]))
    temporary.replace(path)


def read(path: Path) -> Procedure:
    text = path.read_text()
    _, head, body = text.split("---\n", 2)
    header = {}
    for line in head.splitlines():
        name, _, value = line.partition(": ")
        header[name] = json.loads(value)
    return Procedure(path, header, body)


def procedures() -> list[Procedure]:
    return [read(path) for path in sorted(root().glob("*.md"))]


def _body(task: str, tries: list[Attempt], wins: list[Attempt]) -> str:
    best = wins[-1]
    lines = [f"# {task}", "", "## Outcome", best.reason, "", "## Working calls"]
    lines += [
        f"{n}. {_call(e)}" for n, e in enumerate(best.actions, 1) if _completed(e)
    ]
    looked = [attempt.looked for attempt in tries]
    if max(looked):
        lines += [
            "",
            "## Skipped exploration",
            f"Runs spent {', '.join(map(str, looked))} preview or observe calls before "
            "the first move. The calls above went through, so they need none.",
        ]
    failures = [line for attempt in tries for line in _failures(attempt)]
    misses = [a for a in tries if not a.worked and a.reason]
    if failures or misses:
        lines += ["", "## Failures and fixes", *failures]
        lines += [f"- ended without success: {a.reason[:300]}" for a in misses]
    return "\n".join(lines)


def extract(directory: Path | None = None) -> list[tuple[Procedure, str]]:
    """Rewrite kb/procedures/ from every transcript, keeping bodies marked edited."""
    groups: dict[str, list[Attempt]] = {}
    for attempt in attempts(directory):
        groups.setdefault(key(attempt.task), []).append(attempt)
    written = []
    for name, tries in groups.items():
        wins = [attempt for attempt in tries if attempt.worked]
        path = root() / f"{name}.md"
        old = read(path) if path.is_file() else None
        if not wins and old is None:
            continue
        task = tries[-1].task
        header = {
            "match": sorted(
                {normalize(a.task) for a in tries}
                | set(old.header["match"] if old else [])
            ),
            "tries": len(tries),
            "successes": len(wins),
            "guided": sum(attempt.guided for attempt in tries),
            "relative": bool(RELATIVE.search(normalize(task)))
            and not ABSOLUTE.search(normalize(task)),
            "needs": [f"object:{name}" for name in _objects(task)],
            "sources": [attempt.source for attempt in tries],
            "edited": old.header["edited"] if old else False,
        }
        if old is not None and old.header["edited"]:
            body, status = old.body, "counts only, edited"
        elif wins:
            body, status = _body(task, tries, wins), "updated" if old else "new"
        else:
            body, status = old.body, "no success yet"
        _write(path, header, body)
        written.append((read(path), status))
    return written


def _overlap(one: str, other: str) -> float:
    a = set(one.split()) - STOP_WORDS
    b = set(other.split()) - STOP_WORDS
    if not a or not b or re.findall(r"\d+", one) != re.findall(r"\d+", other):
        return 0.0
    return len(a & b) / len(a | b)


def lookup(task: str) -> tuple[Procedure, float] | None:
    """The best procedure for a task: an exact phrasing, else near-identical words and equal numbers."""
    wanted = normalize(instruction(task)[0])
    best: tuple[Procedure, float] | None = None
    for procedure in procedures():
        if procedure.score < MIN_SCORE or not procedure.header["successes"]:
            continue
        similarity = max(
            _overlap(wanted, phrase) for phrase in procedure.header["match"]
        )
        if wanted in procedure.header["match"]:
            similarity = 1.0
        if similarity >= MIN_OVERLAP and (best is None or similarity > best[1]):
            best = (procedure, similarity)
    return best


def grounding(procedure: Procedure) -> str:
    """The procedure as context for the model, with object knowledge pulled in."""
    header = procedure.header
    lines = [
        f"Known procedure ({header['successes']} of {header['tries']} past runs worked, "
        f"{procedure.path.name}). Follow it and skip preview_pose unless the images "
        "show a different setup.",
    ]
    if header["relative"]:
        lines.append(
            "Its positions are from the recorded run. If the instruction is relative "
            "to where the tool is, make the same change from where it is now."
        )
    lines.append(procedure.body.strip())
    try:
        from hackathon import kb
    except ImportError:
        kb = None
    for need in header["needs"]:
        entry = kb and kb.load_object(need.removeprefix("object:"))
        if entry is not None:
            lines += ["", "Object knowledge base:", kb.render(entry)]
    return "\n".join(lines)


def _print_written(written: list[tuple[Procedure, str]]) -> None:
    if not written:
        print(f"no successful instruction in {data_directory() / 'agents'}")
    for procedure, status in written:
        header = procedure.header
        print(
            f"{header['successes']}/{header['tries']}  {procedure.path.name:44} {status}"
        )
    print(f"{len(written)} procedures in {root()}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m hackathon.procedures",
        description="Procedures cached from successful agent runs in "
        "data/agents/*/*/transcript.jsonl, as markdown under kb/procedures/. "
        "The cached agent (hk solve cached) puts a matching one in front of each "
        "instruction and re-extracts after it.",
    )
    verbs = parser.add_subparsers(dest="verb", metavar="VERB")
    verbs.add_parser(
        "extract",
        help="rewrite kb/procedures/ from every transcript, files with "
        '"edited": true keep their body and only get new counts',
    )
    verbs.add_parser("list", help="each procedure with successes/tries and phrasings")
    show = verbs.add_parser("match", help="what the agent would get for TASK")
    show.add_argument("task", nargs="+", help="instruction text as typed at hk solve")
    args = parser.parse_args(argv)
    if args.verb == "extract":
        _print_written(extract())
    elif args.verb == "list":
        for procedure in procedures():
            header = procedure.header
            print(
                f"{header['successes']}/{header['tries']}  {procedure.path.name:44} "
                f"{' | '.join(header['match'])}"
            )
    elif args.verb == "match":
        task = " ".join(args.task)
        found = lookup(task)
        if found is None:
            print(
                f"no procedure for {normalize(task)!r}, the agent reasons from scratch"
            )
            return 1
        procedure, similarity = found
        print(f"match {similarity:.2f}: {procedure.path}\n")
        print(grounding(procedure))
    else:
        parser.print_help()
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
