import base64
import re
from pathlib import Path

import acp
import pytest
from acp.schema import (
    BlobResourceContents,
    EmbeddedResourceContentBlock,
    ImageContentBlock,
    ResourceContentBlock,
    TextContentBlock,
)

from acp_adapter import content as content_mod
from acp_adapter.server import HermesACPAgent, _content_blocks_to_openai_user_content


def test_acp_image_blocks_convert_to_openai_multimodal_content():
    content = _content_blocks_to_openai_user_content([
        TextContentBlock(type="text", text="What is in this image?"),
        ImageContentBlock(type="image", data="aGVsbG8=", mimeType="image/png"),
    ])

    assert content == [
        {"type": "text", "text": "What is in this image?"},
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,aGVsbG8="},
        },
    ]

def test_text_only_acp_blocks_stay_string_for_legacy_prompt_path():
    content = _content_blocks_to_openai_user_content([
        TextContentBlock(type="text", text="/help"),
    ])

    assert content == "/help"

def test_acp_resource_link_file_is_inlined_as_text(tmp_path):
    attached = tmp_path / "notes.md"
    attached.write_text("# Notes\n\nAttached file body", encoding="utf-8", newline="\n")

    content = _content_blocks_to_openai_user_content([
        TextContentBlock(type="text", text="Please read this file"),
        ResourceContentBlock(
            type="resource_link",
            name="notes.md",
            title="Project notes",
            uri=attached.as_uri(),
            mimeType="text/markdown",
        ),
    ])

    assert content == (
        "Please read this file\n"
        "[Attached file: Project notes (notes.md)]\n"
        f"URI: {attached.as_uri()}\n\n"
        "# Notes\n\nAttached file body"
    )

@pytest.mark.platforms("windows")
def test_native_drive_path_and_file_uri_refer_to_same_attachment(tmp_path):
    from acp_adapter.content import _path_from_file_uri
    path = tmp_path / "notes with spaces.md"
    path.write_text("body", encoding="utf-8")
    assert _path_from_file_uri(str(path)) == _path_from_file_uri(path.as_uri()) == path

@pytest.mark.asyncio
async def test_initialize_advertises_image_prompt_capability():
    response = await HermesACPAgent().initialize()

    assert response.agent_capabilities is not None
    assert response.agent_capabilities.prompt_capabilities is not None
    assert response.agent_capabilities.prompt_capabilities.image is True


# Attachments the prompt cannot carry whole: the model is told where the full file is, so its tools can read it.
def _blob(name, data, mime_type):
    return EmbeddedResourceContentBlock(type="resource", resource=BlobResourceContents(
        uri=name, blob=base64.b64encode(data).decode(), mime_type=mime_type))


@pytest.fixture
def doc_cache(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.platforms.base.DOCUMENT_CACHE_DIR", tmp_path / "doc_cache")
    return tmp_path / "doc_cache"


def _saved(text, prefix="saved to"):
    return Path(re.search(rf"{prefix} (\S+?)[:;\]]?(?:\s|$)", text).group(1))


def test_embedded_binary_blob_is_saved_and_named_not_dropped(doc_cache):
    parts = content_mod._embedded_resource_to_parts(
        _blob("trace.json.gz", b"\x1f\x8b" + b"\x00" * 64, "application/x-gzip"))
    assert len(parts) == 1 and "omitted" not in parts[0]["text"], parts
    saved = _saved(parts[0]["text"])
    assert saved.parent == doc_cache and "trace.json.gz" in saved.name
    assert saved.read_bytes()[:2] == b"\x1f\x8b"


def test_a_failed_save_keeps_the_omit_note(monkeypatch):
    def boom(data, filename):
        raise OSError("disk full")
    monkeypatch.setattr("gateway.platforms.base.cache_document_from_bytes", boom)
    parts = content_mod._embedded_resource_to_parts(_blob("x.bin", b"\x00\x01", "application/octet-stream"))
    assert "Binary embedded file omitted: 2 bytes" in parts[0]["text"]


def test_oversized_embedded_image_and_text_are_saved_whole(doc_cache):
    cap = content_mod._MAX_ACP_RESOURCE_BYTES
    image = b"\x89PNG" + b"\x00" * (cap + 1)
    [part] = content_mod._embedded_resource_to_parts(_blob("big.png", image, "image/png"))
    assert "too large to inline" in part["text"] and _saved(part["text"]).read_bytes() == image
    text = b"a" * (cap + 10)
    [part] = content_mod._embedded_resource_to_parts(_blob("big.txt", text, "text/plain"))
    assert _saved(part["text"], "full file saved to").stat().st_size == len(text)


def test_unsaved_conversion_writes_nothing(doc_cache):
    with content_mod.attachments_unsaved():
        parts = content_mod._embedded_resource_to_parts(_blob("x.bin", b"\x00\x01", "application/octet-stream"))
    assert "omitted" in parts[0]["text"] and not any(doc_cache.glob("*"))


def test_resource_links_not_inlined_whole_name_their_file(tmp_path):
    """A linked file already exists on disk: the model is pointed at it, no copy is made."""
    def link(path, mime_type):
        return content_mod._resource_link_to_parts(ResourceContentBlock(
            type="resource_link", uri=path.as_uri(), name=path.name, mime_type=mime_type))
    binary = tmp_path / "blob.bin"
    binary.write_bytes(b"\x00\x01\x02\x03")
    [part] = link(binary, "application/octet-stream")
    assert str(binary) in part["text"] and "use your tools" in part["text"]
    big = tmp_path / "big.png"
    big.write_bytes(b"\x89PNG" + b"\x00" * (content_mod._MAX_ACP_RESOURCE_BYTES + 1))
    [part] = link(big, "image/png")
    assert f"File is at {big}" in part["text"]
    long_text = tmp_path / "long.txt"
    long_text.write_text("a" * (content_mod._MAX_ACP_RESOURCE_BYTES + 5))
    [part] = link(long_text, "text/plain")
    assert f"full file at {long_text}" in part["text"]


@pytest.mark.asyncio
async def test_gateway_saves_to_the_owners_cache_and_keeps_a_stable_retry_identity(tmp_path):
    """The gateway saves into the owner's profile cache. Its retry identity is taken before saving (a saved
    path is new each time), and a retry of a held submit reuses what it staged without saving again."""
    from acp_adapter.gateway_server import GatewayACPAgent
    agent = GatewayACPAgent()
    agent._home = tmp_path / "owner"
    prompt = [acp.text_block("look at this"), _blob("dump.bin", b"\x00\xff" * 8, "application/octet-stream")]
    first = await agent._prepare_submit("s", prompt)
    cache = agent._home / "cache" / "documents"
    [saved] = cache.glob("doc_*_dump.bin")
    assert str(saved) in first[2][0] and saved.read_bytes() == b"\x00\xff" * 8
    agent._unacked["s"] = first
    assert await agent._prepare_submit("s", prompt) is first
    assert list(cache.glob("doc_*")) == [saved]
    # A later identical prompt is new work: same identity, its own saved copy.
    assert (await agent._prepare_submit("s", prompt))[0] == first[0]
    assert len(list(cache.glob("doc_*"))) == 2
