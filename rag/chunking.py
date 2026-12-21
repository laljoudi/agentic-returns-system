"""Split policy files into one chunk per numbered clause.

Parsing is strict: a malformed policy raises an error instead of being
skipped, because a silently missing clause would lead to wrong decisions.
"""

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from rag.config import POLICIES_DIR

STATUSES = {"active", "superseded"}
CLAUSE_START = re.compile(r"^(RET-\d+)\.(\d+) — (.+)$")


@dataclass(frozen=True)
class Clause:
    clause_ref: str  # e.g. "RET-001.2", the form used in expected_policy_ref
    policy_id: str
    clause_number: int
    title: str
    status: str
    effective_date: str
    text: str


def parse_front_matter(text, source):
    parts = text.split("---", 2)
    if len(parts) != 3 or parts[0].strip():
        raise ValueError(f"{source}: missing front matter")
    fields = {}
    for line in parts[1].strip().splitlines():
        key, separator, value = line.partition(":")
        if not separator:
            raise ValueError(f"{source}: bad front matter line {line!r}")
        fields[key.strip()] = value.strip().strip('"')

    missing = {"policy_id", "title", "effective_date", "status"} - fields.keys()
    if missing:
        raise ValueError(f"{source}: missing {sorted(missing)}")
    if fields["status"] not in STATUSES:
        raise ValueError(f"{source}: unknown status {fields['status']!r}")
    date.fromisoformat(fields["effective_date"])  # raises if invalid
    return fields, parts[2]


def chunk_policy(text, source="policy"):
    fields, body = parse_front_matter(text, source)
    found = []  # [clause number, lines of text]
    for line in body.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = CLAUSE_START.match(line)
        if match:
            if match[1] != fields["policy_id"]:
                raise ValueError(f"{source}: clause of {match[1]} in {fields['policy_id']}")
            found.append((int(match[2]), [match[3]]))
        elif line.startswith("RET-") or not found:
            raise ValueError(f"{source}: text outside a numbered clause: {line!r}")
        else:
            found[-1][1].append(line)  # continuation of a wrapped clause

    if not found:
        raise ValueError(f"{source}: no numbered clauses")
    return [
        Clause(
            clause_ref=f"{fields['policy_id']}.{number}",
            policy_id=fields["policy_id"],
            clause_number=number,
            title=fields["title"],
            status=fields["status"],
            effective_date=fields["effective_date"],
            text=" ".join(lines),
        )
        for number, lines in found
    ]


def load_clauses(policies_dir=POLICIES_DIR):
    clauses = []
    for path in sorted(Path(policies_dir).glob("*.md")):
        clauses.extend(chunk_policy(path.read_text(encoding="utf-8"), path.name))
    if not clauses:
        raise ValueError(f"No policies found in {policies_dir}")
    refs = [clause.clause_ref for clause in clauses]
    duplicates = sorted({ref for ref in refs if refs.count(ref) > 1})
    if duplicates:
        raise ValueError(f"Duplicate clauses: {duplicates}")
    return clauses
