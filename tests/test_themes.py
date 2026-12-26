import dataclasses

import pytest

from tradingplot import DARK, LIGHT, Theme, get_theme


def test_named_themes_resolve():
    assert get_theme("dark") is DARK
    assert get_theme("light") is LIGHT


def test_theme_lookup_is_forgiving():
    assert get_theme(" DARK ") is DARK


def test_unknown_theme_raises():
    with pytest.raises(ValueError, match="unknown theme"):
        get_theme("midnight")


def test_invalid_theme_type_raises():
    with pytest.raises(TypeError):
        get_theme(42)


def test_theme_instances_pass_through():
    theme = Theme(
        name="custom",
        background="#000000",
        text="#ffffff",
        grid="#222222",
        bull_color="#0f0",
        bear_color="#f00",
        crosshair_color="#fff",
    )
    assert get_theme(theme) is theme


def test_themes_are_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        DARK.background = "#000000"


def test_theme_defaults():
    assert DARK.volume_alpha == 0.55
    assert LIGHT.background == "#ffffff"
