import io
import os
from pathlib import Path
import sys

if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if isinstance(sys.stderr, io.TextIOWrapper):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from starvale.agent.runtime_paths import data_directory
from starvale.paths import app_root

project_dir = app_root()
data_dir = data_directory(project_dir)

if not os.environ.get("MAAFW_BINARY_PATH"):
    for maafw_dir in (project_dir / "maafw", Path.cwd() / "maafw"):
        if maafw_dir.is_dir():
            os.environ["MAAFW_BINARY_PATH"] = str(maafw_dir)
            break

from maa.agent.agent_server import AgentServer
from maa.tasker import Tasker

from starvale.agent.log_rotation import configure_agent_log_rotation

import starvale.agent.action.album_sync
import starvale.agent.action.auto_recovery
import starvale.agent.action.bazaar_bridge_fishing
import starvale.agent.action.beachcombing
import starvale.agent.action.claim_tasks
import starvale.agent.action.close_game
import starvale.agent.action.coastal_fishing
import starvale.agent.action.coastal_route_test
import starvale.agent.action.cooking
import starvale.agent.action.custom_movement
import starvale.agent.action.daily_config
import starvale.agent.action.daily_tasks
import starvale.agent.action.exploration
import starvale.agent.action.flower_placement
import starvale.agent.action.game_key
import starvale.agent.action.glenn_food
import starvale.agent.action.glenn_sell
import starvale.agent.action.inland_lake_fishing
import starvale.agent.action.pond_route
import starvale.agent.action.island_map
import starvale.agent.action.map_player_locate
import starvale.agent.action.minimap_goto
import starvale.agent.action.motion_calibrate_action
import starvale.agent.action.music_play
import starvale.agent.action.npc_chat
import starvale.agent.action.open_meteors
import starvale.agent.action.recipe_explore
import starvale.agent.action.recipe_hint
import starvale.agent.action.shop_bulk_buy
import starvale.agent.action.shop_item_scan
import starvale.agent.action.star_visit
import starvale.agent.action.start_game
import starvale.agent.action.tree_chopping
import starvale.agent.action.tree_chopping_pickup
import starvale.agent.next.wiring.album_scan  # refactored edition (starvale.agent.next)
import starvale.agent.next.wiring.bag_scan  # refactored edition (starvale.agent.next)
import starvale.agent.next.wiring.cooking_inventory_scan  # refactored edition (starvale.agent.next)
import starvale.agent.next.wiring.cooking_recipe_scan  # refactored edition (starvale.agent.next)
import starvale.agent.next.wiring.cooking_auto_cook  # refactored edition (starvale.agent.next)
import starvale.agent.next.wiring.cooking_value_cook  # refactored edition (starvale.agent.next)
import starvale.agent.recognition.ui_template


def main():
    agent_log_dir = data_dir / "debug" / "agent"
    agent_log_dir.mkdir(parents=True, exist_ok=True)
    Tasker.set_log_dir(str(agent_log_dir))
    configure_agent_log_rotation(agent_log_dir, Tasker.set_log_dir)
    if len(sys.argv) < 2:
        print("Usage: python main.py <socket_id>")
        print("socket_id is provided by AgentIdentifier.")
        sys.exit(1)
    socket_id = sys.argv[-1]
    if not AgentServer.start_up(socket_id):
        raise RuntimeError("AgentServer failed to start")
    if os.environ.get("STARVALE_NOTIFY_READY") == "1":
        print("STARVALE_AGENT_READY", flush=True)
    AgentServer.join()
    AgentServer.shut_down()


if __name__ == "__main__":
    main()
