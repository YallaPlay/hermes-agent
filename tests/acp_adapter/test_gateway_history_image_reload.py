"""An image an editor attached is still an image after the session is reloaded (gateway mode).

Real wire: an ACP editor sends a prompt with an image block through an isolated gateway, the turn
completes and is flushed, then a SECOND editor process loads the session. Its replayed
``user_message_chunk`` updates must carry the image as an ACP ``image`` content block (the shape
vscode-hermes ``appendUserReplay`` renders), not only the ``[screenshot]`` text placeholder.
"""
import base64
import json

import pytest

from tests.acp_adapter.test_gateway_sessions import _ONE_PX_PNG, editor, viewer


def _user_chunks(frames, sid):
    return [f["params"]["update"] for f in frames
            if f.get("method") == "session/update" and f["params"].get("sessionId") == sid
            and f["params"]["update"].get("sessionUpdate") == "user_message_chunk"]


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
@pytest.mark.parametrize("daemon", [{"model": {"supports_vision": True}}], indirect=True)
async def test_reloaded_session_replays_user_image_block(daemon, tmp_path, model_peer):
    async with viewer(daemon) as ws:
        created = await ws.rpc("session.create", request_id="acp-image-reload", source="cli", cwd=str(tmp_path))
        sid = created["session_id"]
        async with editor(daemon, tmp_path) as acp:
            await acp.rpc("initialize", protocolVersion=1, clientCapabilities={})
            assert "result" in await acp.rpc("session/load", cwd=str(tmp_path), sessionId=sid, mcpServers=[])
            reply = await acp.rpc("session/prompt", sessionId=sid, prompt=[
                {"type": "text", "text": "RELOAD_IMG what is this?"},
                {"type": "image", "mimeType": "image/png", "data": base64.b64encode(_ONE_PX_PNG).decode()},
            ])
            assert reply.get("result", {}).get("stopReason") == "end_turn", reply
    async with editor(daemon, tmp_path) as acp:
        await acp.rpc("initialize", protocolVersion=1, clientCapabilities={})
        loaded = await acp.rpc("session/load", cwd=str(tmp_path), sessionId=sid, mcpServers=[])
        assert "result" in loaded, loaded
        chunks = _user_chunks(acp.frames, sid)
    texts = [c["content"]["text"] for c in chunks if c["content"]["type"] == "text"]
    images = [c["content"] for c in chunks if c["content"]["type"] == "image"]
    print("RELOAD_IMAGE_RECEIPT=" + json.dumps({"texts": texts, "image_blocks": len(images)}))
    assert any("RELOAD_IMG what is this?" in t for t in texts), texts
    assert len(images) == 1, chunks
    assert images[0]["mimeType"] == "image/png"
    assert base64.b64decode(images[0]["data"]) == _ONE_PX_PNG
    # The image follows its text chunk, so the client appends it to the same user bubble.
    order = [c["content"]["type"] for c in chunks]
    assert order.index("image") > order.index("text"), order
