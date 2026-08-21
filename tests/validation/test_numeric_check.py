from src.validation.numeric_check import check_numeric_grounding

STRUCTURED = {
    "necrotic_core_volume_cm3": 3.624,
    "edema_volume_cm3": 7.553,
    "enhancing_tumor_volume_cm3": 10.786,
    "whole_tumor_volume_cm3": 21.963,
    "tumor_core_volume_cm3": 14.41,
    "enhancing_ratio": 0.4910986659381687,
    "centroid_voxel": [150.895, 171.378, 101.566],
    "hemisphere": "right",
    "lobe": "frontal",
}


def test_fabricated_number_is_flagged():
    text = (
        "Whole tumor volume 21.96 cm3, with a midline shift of 5 mm and a "
        "Ki-67 proliferation index of 35%."
    )
    result = check_numeric_grounding(text, STRUCTURED)

    assert result.passed is False
    assert 5.0 in result.unsupported_numbers
    assert 35.0 in result.unsupported_numbers


def test_grounded_numbers_pass_with_tolerance():
    # rounded percentage (49.1 -> 49), nbsp before %, rounded centroid coords
    text = (
        "Whole tumor volume 21.963 cm ³. Enhancing tumor represents "
        "49 % of whole tumor volume (ratio 0.491). Centroid near (151, 171, 102)."
    )
    result = check_numeric_grounding(text, STRUCTURED)

    assert result.passed is True
    assert result.unsupported_numbers == []


def test_size_analogy_phrase_not_flagged():
    text = (
        "The whole tumor has a volume of approximately 21.963 cubic centimeters, "
        "about the size of a small plum, located in the right frontal lobe."
    )
    result = check_numeric_grounding(text, STRUCTURED)

    assert result.passed is True
    assert result.unsupported_numbers == []


def test_latex_unit_exponent_not_flagged():
    """A model that formats units in LaTeX ("$135.9 \\text{ cm}^3$") must not
    have the "^3" cubic-notation exponent misread as a fabricated number —
    real bug found comparing base vs finetuned model output, where the base
    model's LaTeX formatting inflated the apparent hallucination rate from
    ~0% to ~66% purely from this artifact.
    """
    text = (
        r"The whole tumor volume measures $21.963 \text{ cm}^3$, comprising a "
        r"necrotic core of $3.624 \text{ cm}^3$ and enhancing tumor of "
        r"$10.786 \text{ cm}^3$."
    )
    result = check_numeric_grounding(text, STRUCTURED)

    assert result.passed is True
    assert result.unsupported_numbers == []
