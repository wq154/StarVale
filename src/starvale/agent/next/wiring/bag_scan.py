"""Registers ``starvale.next.bag_scan``."""

from __future__ import annotations

from maa.custom_action import CustomAction

from starvale.agent.client_config import parse_custom_param
from starvale.agent.next.l1 import runtime_adapter
from starvale.agent.next.l2.backpack import BagVision
from starvale.agent.next.l2.cooking_resources import living_items
from starvale.agent.next.l3.backpack import BagMacros
from starvale.agent.next.l4.bag_scan import bag_scan_task
from starvale.agent.registration import agent_action


def assemble(context) -> BagMacros:
    return BagMacros(BagVision(runtime_adapter.runtime_ops(context)), living_items())


@agent_action("starvale.next.bag_scan")
class BagScanAction(CustomAction):
    def run(self, context, argv):
        params = parse_custom_param(argv.custom_action_param, "背包扫描参数")
        return bag_scan_task(assemble(context), params)
