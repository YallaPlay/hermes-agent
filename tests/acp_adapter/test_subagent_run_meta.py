"""In-process ``session/load`` reports what a delegate child ran with."""
from unittest.mock import AsyncMock, MagicMock

import acp
import pytest

from acp_adapter.server import HermesACPAgent
from acp_adapter.session import SessionManager


@pytest.mark.asyncio
async def test_load_session_reports_what_a_subagent_child_ran_with():
    """The observer shows the child's own model and effort, not the editor's current picks."""
    agent = HermesACPAgent(session_manager=SessionManager(agent_factory=lambda: MagicMock(name="MockAIAgent")))
    agent._conn = MagicMock(spec=acp.Client)
    agent._conn.session_update = AsyncMock()

    parent = await agent.new_session(cwd="/tmp")
    db = agent.session_manager._get_db()
    db.create_session(parent.session_id, source="acp")
    db.create_session(
        "child-run-1", source="subagent", parent_session_id=parent.session_id, model="child-model",
        model_config={"reasoning_config": {"enabled": True, "effort": "high"}},
    )
    db.append_message("child-run-1", role="user", content="child goal text")

    resp = await agent.load_session(cwd="/tmp", session_id="child-run-1")

    assert resp.field_meta["hermes"]["subagentRun"] == {"model": "child-model", "effort": "high"}
