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

from urllib.parse import urlsplit

import requests


class ArchiveSession(requests.Session):
    def __init__(self, url):
        super().__init__()
        self.origin = self._origin(url)

    @staticmethod
    def _origin(url):
        parsed = urlsplit(url)
        return parsed.scheme, parsed.hostname, parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)

    def send(self, request, **kwargs):
        # Requests also calls send() for each redirect.
        if self._origin(request.url) != self.origin:
            raise requests.RequestException("archive request left its configured origin")
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = 15
        return super().send(request, **kwargs)
