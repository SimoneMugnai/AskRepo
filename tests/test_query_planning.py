import pytest

from backend.query_planning import comparison_questions

REPOSITORIES = ["org/Alpha", "org/Beta", "org/Third"]


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        (
            "How do `org/Beta` and Alpha configure their external service credentials?",
            [("org/Beta", "How does `org/Beta` configure its external service credentials?"),
             ("org/Alpha", "How does Alpha configure its external service credentials?")],
        ),
        (
            "What does each of the Alpha, Third, and Beta executables print on its normal path?",
            [(f"org/{name}", f"What does the {name} executable print on its normal path?")
             for name in ("Alpha", "Third", "Beta")],
        ),
        (
            "How do Alpha and Beta use graphs for different purposes?",
            [(f"org/{name}", f"How does {name} use graphs and for what purpose?")
             for name in ("Alpha", "Beta")],
        ),
        (
            "Compare how Beta and Alpha represent a file and an order respectively.",
            [("org/Beta", "How does Beta represent a file?"),
             ("org/Alpha", "How does Alpha represent an order?")],
        ),
    ],
)
def test_comparison_preserves_facet_and_mention_order(question, expected):
    plans = comparison_questions(question, REPOSITORIES)
    assert plans is not None
    assert list(plans.items()) == expected


@pytest.mark.parametrize(
    "question",
    [
        "How do Alpha or Beta configure their services?",
        "How do Alpha and Unknown configure their services?",
        "How do Alpha's and Beta's settings differ?",
        "Compare how Beta and Alpha represent a file, an order and a record respectively.",
        "Compare how Beta and Alpha represent a file and order respectively.",
        "How do these repositories configure their services?",
    ],
)
def test_ambiguous_or_unrecognized_comparisons_decline(question):
    assert comparison_questions(question, REPOSITORIES) is None


def test_colliding_short_names_require_qualified_mentions():
    assert comparison_questions(
        "How do Alpha and Beta configure credentials?", [*REPOSITORIES, "other/Alpha"]
    ) is None
