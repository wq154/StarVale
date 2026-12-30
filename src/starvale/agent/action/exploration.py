from __future__ import annotations

from maa.custom_action import CustomAction

from starvale.agent.daily.exploration import Exploration
from starvale.agent.registration import agent_action


@agent_action("starvale.exploration")
class ExplorationAction(CustomAction):
    def run(self, context, argv):
        del argv
        return Exploration(context).run_assist()
