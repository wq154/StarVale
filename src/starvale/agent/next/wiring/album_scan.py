"""Registers ``starvale.next.album_scan``."""

from __future__ import annotations

from maa.custom_action import CustomAction

from starvale.agent.client_config import parse_custom_param
from starvale.agent.next.l1 import runtime_adapter
from starvale.agent.next.l2.album import AlbumVision
from starvale.agent.next.l3.album import AlbumMacros
from starvale.agent.next.l4.album_scan import album_scan_task
from starvale.agent.registration import agent_action


def assemble(context) -> AlbumMacros:
    return AlbumMacros(AlbumVision(runtime_adapter.runtime_ops(context)))


@agent_action("starvale.next.album_scan")
class AlbumScanAction(CustomAction):
    def run(self, context, argv):
        params = parse_custom_param(argv.custom_action_param, "图鉴同步参数")
        return album_scan_task(assemble(context), params)
