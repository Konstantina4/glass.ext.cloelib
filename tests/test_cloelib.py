import pytest

import glass.ext.cloelib


def test_import():
    assert hasattr(glass.ext.cloelib, "matter_cls")


def test_matter_cls_not_implemented_yet():
    with pytest.raises(NotImplementedError):
        glass.ext.cloelib.matter_cls(None, 10, [])