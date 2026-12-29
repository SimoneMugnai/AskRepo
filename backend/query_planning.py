"""Split supported repository comparisons into focused questions."""

import re
from collections import defaultdict

_COORDINATION = re.compile(r"(?:\s*,\s*(?:and\s+)?|\s+and\s+)", re.IGNORECASE)
_OBJECT = r"(?:a|an|the)\s+[\w-]+(?:\s+[\w-]+)*?"
_POSSESSIVE = re.compile(r"['’]s\b|\bone another\b|\beach other\b", re.IGNORECASE)


def comparison_questions(question: str, repositories: list[str]) -> dict[str, str] | None:
    """Keep the original facet and return one question per named repository."""
    names = defaultdict(set)
    for repository in repositories:
        names[repository.casefold()].add(repository)
        names[repository.rsplit("/", 1)[-1].casefold()].add(repository)
    if not names or _POSSESSIVE.search(question):
        return None

    alternatives = "|".join(re.escape(name) for name in sorted(names, key=lambda name: (-len(name), name)))
    named = re.compile(rf"(?<![\w./`-])(?:`({alternatives})`|({alternatives}))(?![\w./`-])", re.IGNORECASE)
    question = question.strip().rstrip("?.")
    matches = list(named.finditer(question))
    if len(matches) not in {2, 3}:
        return None
    names_in_order = []
    for match in matches:
        owners = names[(match.group(1) or match.group(2)).casefold()]
        if len(owners) != 1:
            return None
        names_in_order.append(next(iter(owners)))
    if len(set(names_in_order)) != len(matches):
        return None
    if any(
        not _COORDINATION.fullmatch(question[left.end():right.start()])
        for left, right in zip(matches, matches[1:])
    ):
        return None

    lead = question[:matches[0].start()].strip().casefold()
    facet = question[matches[-1].end():].strip()
    if not facet:
        return None
    if re.search(r"\brespectively\b", facet, re.IGNORECASE):
        objects = re.fullmatch(rf"(represent)\s+({_OBJECT}(?:\s*,\s*(?:and\s+)?{_OBJECT}|\s+and\s+{_OBJECT})+)\s+respectively", facet, re.IGNORECASE)
        if lead not in {"compare how", "how do"} or not objects:
            return None
        parts = _COORDINATION.split(objects.group(2))
        if len(parts) != len(matches) or any(
            not re.fullmatch(_OBJECT, part, re.IGNORECASE) or re.search(r"\bor\b", part, re.IGNORECASE)
            for part in parts
        ):
            return None
        return {
            repository: f"How does {match.group(0)} {objects.group(1)} {part}?"
            for repository, match, part in zip(names_in_order, matches, parts)
        }

    if lead == "what does each of the":
        entrypoint = re.fullmatch(r"executables\s+(.+)", facet, re.IGNORECASE)
        if entrypoint is None:
            return None
        template, facet = "What does the {name} executable", entrypoint.group(1)
    elif lead in {"how do", "compare how"}:
        template = "How does {name}"
    else:
        return None
    facet = re.sub(r"\btheir\b", "its", facet, flags=re.IGNORECASE)
    facet = re.sub(r"\bfor different purposes\b", "and for what purpose", facet, flags=re.IGNORECASE)
    return {
        repository: f"{template.format(name=match.group(0))} {facet}?"
        for repository, match in zip(names_in_order, matches)
    }
