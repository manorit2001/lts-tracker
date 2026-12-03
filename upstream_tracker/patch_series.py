# SPDX-License-Identifier: GPL-2.0-only
#
# Copyright (C) 2026 Texas Instruments Incorporated - https://www.ti.com/
# Author: Manorit Chawdhry
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License version 2 as
# published by the Free Software Foundation.
#
# This program is distributed WITHOUT ANY WARRANTY; without even the
# implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# See the GNU General Public License in LICENSE for more details.

"""Resolve a posted series from numbered messages and mail threading headers."""

from email import policy
from email.parser import BytesHeaderParser, BytesParser
from email.utils import getaddresses
import re


SERIES_FIELDS = ("series_id", "series_link", "series_subject")
SERIES_SCHEMA = 2
LORE_CITATION_COLUMNS = (
    "lore_cited_link", "lore_revision_status", "lore_latest_link", "lore_latest_subject", "lore_latest_series_link",
)

_NUMBERED_SUBJECT = re.compile(r"^((?:\[[^\[\]]+\]\s*)*?)\[([^\[\]]+?)\s+([0-9]{1,6})/([0-9]{1,6})\]")
_VERSION = re.compile(r"(?:^|\s)v([0-9]{1,6})(?=\s|$)", re.IGNORECASE)
_MESSAGE_ID = re.compile(r"<([^<>\s@]+@[^<>\s@]+)>")
_PATCH_POSTING_SUBJECT = re.compile(r"^(?:\[[^\[\]]+\]\s*)*?\[[^]]*\bPATCH(?:\b|(?=v[0-9]+\b))[^]]*\]", re.IGNORECASE)


def patch_number(subject):
    if not isinstance(subject, str):
        return None
    match = _NUMBERED_SUBJECT.match(subject.strip())
    if not match:
        return None
    prefix, tags, position, total = match.groups()
    tags = " ".join(re.findall(r"\[([^\[\]]+)\]", prefix) + [tags])
    tags = re.sub(r"\bPATCH(?=v[0-9])", "PATCH ", tags, flags=re.IGNORECASE)
    versions = _VERSION.findall(tags)
    if len(versions) > 1:
        return None
    label = " ".join(_VERSION.sub("", tags).lower().split())
    position, total = int(position), int(total)
    if total and position <= total:
        return (label, int(versions[0]) if versions else 1), position, total
    return None


def _headers(message, field):
    return [value for name, value in message.raw_items() if name.lower() == field]


def message_id(message):
    values = _headers(message, "message-id")
    match = _MESSAGE_ID.fullmatch(values[0].strip()) if len(values) == 1 else None
    return match[1] if match else ""


def patch_tags(subject):
    match = _PATCH_POSTING_SUBJECT.match(subject.strip()) if isinstance(subject, str) else None
    return match[0] if match else ""


def is_patch_posting(message):
    subject = str(message.get("Subject", ""))
    numbered = patch_number(subject)
    return bool(patch_tags(subject)) and (not numbered or numbered[1] > 0)


def message_text(message):
    parts = message.walk() if message.is_multipart() else (message,)
    text = []
    for part in parts:
        if part.is_multipart():
            continue
        payload = part.get_payload(decode=True)
        if payload is None:
            payload = part.get_payload()
            if not isinstance(payload, str):
                continue
        else:
            try:
                payload = payload.decode(part.get_content_charset() or "utf-8", errors="replace")
            except LookupError:
                payload = payload.decode("utf-8", errors="replace")
        text.append(payload)
    return "\n".join(text)


def message_patch(message):
    text = message_text(message).replace("\r\n", "\n")
    match = re.search(r"(?m)^diff --git ", text)
    return text[match.start():] if match else ""


def _sender(message):
    addresses = getaddresses(_headers(message, "from"))
    if len(addresses) == 1 and "@" in addresses[0][1]:
        mailbox, _, domain = addresses[0][1].rpartition("@")
        return f"{mailbox}@{domain.lower()}"
    return None


def _parent_id(message):
    reply_to = _MESSAGE_ID.findall(" ".join(_headers(message, "in-reply-to")))
    references = _MESSAGE_ID.findall(" ".join(_headers(message, "references")))
    if len(reply_to) > 1 or (reply_to and references and reply_to[0] != references[-1]):
        return None
    return (reply_to or references or [None])[-1]


def _thread_messages(mbox, full=False):
    parser_type = BytesParser if full else BytesHeaderParser
    parser = parser_type(policy=policy.default)
    messages = {}
    ambiguous = set()
    for part in re.split(rb"^From [^\n]*\n", mbox, flags=re.MULTILINE):
        message = parser.parsebytes(part)
        ids = _headers(message, "message-id")
        match = _MESSAGE_ID.fullmatch(ids[0].strip()) if len(ids) == 1 else None
        if match:
            msg_id = match[1]
            if msg_id in messages:
                fields = ("subject", "from", "in-reply-to", "references")
                if any(_headers(message, field) != _headers(messages[msg_id], field) for field in fields):
                    ambiguous.add(msg_id)
            else:
                messages[msg_id] = message
    for msg_id in ambiguous:
        del messages[msg_id]

    return messages


def thread_messages(mbox):
    return _thread_messages(mbox, full=True)


def _posting_root(messages, patch_id, number, sender):
    message = messages[patch_id]
    posting, position, total = number
    while parent_id := _parent_id(message):
        parent = messages.get(parent_id)
        if parent is None or _sender(parent) != sender:
            return None
        parent_number = patch_number(str(parent.get("Subject", "")))
        if not parent_number or parent_number[0] != posting or parent_number[2] != total:
            return None
        if parent_number[1] >= position:
            return None
        position = parent_number[1]
        if position == 0:
            return parent_id
        message, patch_id = parent, parent_id

    if position == 1 and total > 1 and not any(_headers(message, h) for h in ("in-reply-to", "references")):
        return patch_id
    return None


def series_anchor(mbox, patch_id):
    """Return the verified cover or first-patch anchor for the matched email."""
    return anchor_from_messages(_thread_messages(mbox), patch_id)


def anchor_from_messages(messages, patch_id):
    message = messages.get(patch_id)
    if message is None:
        return None
    number = patch_number(str(message.get("Subject", "")))
    sender = _sender(message)
    if not sender or not number or number[1] == 0:
        return None
    root_id = _posting_root(messages, patch_id, number, sender)
    if root_id is None:
        return None

    if root_id == patch_id:
        # A numbered 1/N without a sibling could be a partial or unthreaded posting.
        for other_id, other in messages.items():
            other_number = patch_number(str(other.get("Subject", "")))
            if (
                other_number and other_number[1] > 1 and _sender(other) == sender
                and _posting_root(messages, other_id, other_number, sender) == root_id
            ):
                break
        else:
            return None
    return root_id, str(messages[root_id]["Subject"])
