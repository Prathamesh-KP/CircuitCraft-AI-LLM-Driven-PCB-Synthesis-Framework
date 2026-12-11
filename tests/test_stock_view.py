"""Tests for public Octopart search links in the stock view."""

from src.ai.schemas import ComponentSpec
from src.gui.stock_view import StockView


def test_prefers_manufacturer_part_number_for_octopart_search():
    component = ComponentSpec(ref="U1", value="Regulator", manufacturer_pn="LM7805")
    assert StockView.search_url(component) == "https://octopart.com/search?q=LM7805"


def test_uses_component_value_when_no_mpn_exists():
    component = ComponentSpec(ref="R1", value="10k resistor")
    assert StockView.search_url(component) == "https://octopart.com/search?q=10k+resistor"
