from rsiv.generation.extract import extract_checker


def test_last_python_block():
    text = "Draft:\n```python\nprint(1)\n```\nFixed:\n```python\nprint(2)\n```\n"
    assert extract_checker(text) == "print(2)\n"


def test_py_alias():
    assert extract_checker("```py\nimport json\n```") == "import json\n"


def test_info_string_and_surrounding_prose():
    assert extract_checker("Here it is.\n```python checker.py\nx = 1\n```\nDone.") == "x = 1\n"


def test_no_block_is_none():
    assert extract_checker("I cannot write this verifier.") is None
    assert extract_checker("```\nprint(1)\n```") is None
    assert extract_checker("") is None


def test_unterminated_block_is_none():
    assert extract_checker("```python\nprint(1)") is None
