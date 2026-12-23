"""Tests for the chat page and its pictures. They also notice a new topic that has no icon yet."""

import re

import pytest

from app import create_app
from campusassist import config
from campusassist.answers import Contact
from campusassist.chatbot import URGENT
from campusassist.log import ChatLog
from campusassist.topics import TOPICS

STATIC = config.ROOT / "static"
STYLES = (STATIC / "style.css").read_text(encoding="utf-8")
SCRIPT = (STATIC / "chat.js").read_text(encoding="utf-8")
ICONS = set(re.findall(r'<symbol id="([\w-]+)"', (STATIC / "icons.svg").read_text(encoding="utf-8")))


@pytest.fixture
def page(chatbot, tmp_path):
    client = create_app(chatbot, ChatLog(tmp_path / "log.db")).test_client()
    return client.get("/").get_data(as_text=True)


def test_the_page_already_has_every_contact_for_urgent_help(page, contacts):
    for contact in contacts["emergency"] + contacts["crisis"]:
        assert contact.name in page
        if contact.phone:
            assert f'href="{contact.call_link}"' in page


def test_each_kind_of_urgent_help_has_a_card(page):
    # chat.js finds the card by the kind of the reply.
    for kind in URGENT:
        assert f'<template id="{kind}">' in page
        assert f'"{kind}"' in SCRIPT


def test_a_phone_number_becomes_a_link_that_calls_it():
    contact = Contact(name="Helpdesk", phone="+60 3-8800 6800", details="", link="")
    assert contact.call_link == "tel:+60388006800"


def test_every_topic_has_an_icon():
    assert {topic.id for topic in TOPICS} - ICONS == set()


def test_every_group_has_its_own_colours():
    styled = re.findall(r'^\[data-group="(.+)"\] {', STYLES, re.MULTILINE)
    assert set(styled) == {topic.group for topic in TOPICS}


def test_no_icon_picture_or_font_is_missing(page):
    icons = re.findall(r"icons\.svg#([\w-]+)", page) + re.findall(r'contactItem\("(\w+)"', SCRIPT)
    assert set(icons) - ICONS == set()
    files = re.findall(r'url\("(.+?)"\)', STYLES)
    assert "fonts/sofia-sans.woff2" in files
    assert [name for name in files if not (STATIC / name).exists()] == []


def test_the_page_loads_nothing_from_other_websites(page):
    """Testers use the Wi-Fi of our laptop, and that may have no internet."""
    loaded = re.findall(r'<(?:link|script|img)\b[^>]*?(?:href|src)="([^"]+)"', page)
    assert loaded
    assert [address for address in loaded if not address.startswith("/static/")] == []
    assert "http" not in STYLES + SCRIPT
