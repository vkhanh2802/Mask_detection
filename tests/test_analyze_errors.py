from src.analyze_errors import match_errors

A = [0.0, 0.0, 10.0, 10.0]
B = [100.0, 100.0, 120.0, 120.0]


def test_correct_detection_is_not_an_error():
    assert match_errors([("with_mask", A)], [("with_mask", 0.9, A)]) == []


def test_miss_false_positive_and_class_swap():
    errors = match_errors(
        [("with_mask", A), ("without_mask", B)],
        [("without_mask", 0.9, A), ("with_mask", 0.8, [50.0, 50.0, 60.0, 60.0])],
    )
    assert [(e["type"], e["class"]) for e in errors] == [
        ("class_swap", "with_mask"),
        ("FP", "with_mask"),
        ("FN", "without_mask"),
    ]


def test_duplicate_detection_counts_as_false_positive():
    errors = match_errors([("with_mask", A)], [("with_mask", 0.9, A), ("with_mask", 0.5, A)])
    assert [(e["type"], e["conf"]) for e in errors] == [("FP", 0.5)]


def test_empty_sides():
    assert [e["type"] for e in match_errors([], [("with_mask", 0.9, A)])] == ["FP"]
    assert [e["type"] for e in match_errors([("with_mask", A)], [])] == ["FN"]
