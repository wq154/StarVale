"""Task adapter for the shared Star Code visit workflow."""
from maa.custom_action import CustomAction

from starvale.agent.client_config import parse_custom_param
from starvale.agent.daily.runtime import Runtime
from starvale.agent.registration import agent_action
from starvale.agent.star_visit import visit_by_star_code


@agent_action("starvale.star_visit")
class StarVisit(CustomAction):
    def run(self, context, argv):
        params = parse_custom_param(argv.custom_action_param)
        return visit_by_star_code(Runtime(context, allow_background=False), params.get("star_code", ""))
