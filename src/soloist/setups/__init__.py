from soloist.setups.critic import run_critic
from soloist.setups.solo import run_solo
from soloist.setups.team import run_team
from soloist.setups.tries import run_tries

SETUPS = {
    "solo": run_solo,
    "tries": run_tries,
    "team": run_team,
    "critic": run_critic,
}

__all__ = ["SETUPS", "run_critic", "run_solo", "run_team", "run_tries"]
