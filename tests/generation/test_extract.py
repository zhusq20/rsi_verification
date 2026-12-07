import pytest

from rsiv.generation.extract import extract_checker, is_cut_off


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


def test_language_tag_is_case_insensitive():
    assert extract_checker("```Python\nx = 1\n```") == "x = 1\n"
    assert extract_checker("```PYTHON checker.py\nx = 2\n```") == "x = 2\n"
    assert extract_checker("```Py\nx = 3\n```") == "x = 3\n"


@pytest.mark.parametrize("text,cut", [
    ("```python\nprint(1)\n```\n", False),
    ("Draft:\n```python\nprint(1)\n```\nFixed:\n```python\nprint(2)", True),   # an earlier block is closed
    ("```python\nprint(1)", True),
    ("no fences at all", False),
    ("```json\n{}\n```\n```python\nx = 1\n```", False),
    ("```python\nx = 1\n```\n  ```", True),                                     # a stray, indented opener
])
def test_odd_fence_count_is_cut_off(text, cut):
    assert is_cut_off(text) is cut
