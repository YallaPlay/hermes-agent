"""An ACP edit mode picked while a turn runs lands when that turn ends, like a model or level pick.

The owner used to answer ``session_busy``; a session whose background notices start turns back to back
then has no idle moment to pick a mode in.
"""
import asyncio
import threading

import pytest

from tests.gateway.test_session_edit_policy import _info, _mutation, _runner
from tests.waiting import async_wait_until

pytestmark = pytest.mark.usefixtures('authority_cwd_in_tmp')  # symbolic profile_id: a relative home


async def _acp_session(tmp_path, monkeypatch, handle):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    monkeypatch.setattr(run, '_load_gateway_config', lambda *a: {})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = _runner(store)
    runner._handle_message = handle
    authority = await initialize_session_authority(runner, profile_id='owned', instance_id='first')
    editor = AuthorityConnection(authority, object(), {'user_id': 'human'})
    created = await editor.dispatch({'id': 1, 'method': 'session.create', 'params': {
        'request_id': 'acp', 'source': 'acp', 'cwd': str(tmp_path), 'model': 'frozen',
        'editor': {'mcp_servers': [], 'edit_approval_policy': 'ask'}}})
    return store, authority, editor, created['result']['session_id']


def _policy(authority, sid):
    from gateway.session_policy import policy_for_source
    return policy_for_source(authority.runner, authority.sessions[sid].source).edit_approval_policy


async def _settled(authority, receipt):
    from gateway.session_persistence import authority_persistence
    admissions = authority_persistence(authority).admissions
    await async_wait_until(lambda: admissions.get(admission_id=receipt.admission_id).status == 'terminal',
                           timeout=10, what='the turn settled')


@pytest.mark.asyncio
async def test_a_mode_picked_during_a_running_turn_applies_when_the_turn_ends(tmp_path, monkeypatch):
    from gateway.session_contract import SessionRef, Submission
    started, release = threading.Event(), asyncio.Event()
    seen, state = [], {}

    async def handle(event):
        seen.append((event.text, _policy(state['authority'], state['sid'])))
        if event.text == 'RUNNING':
            started.set()
            await release.wait()
        return 'ok'
    store, authority, editor, sid = await _acp_session(tmp_path, monkeypatch, handle)
    state.update(authority=authority, sid=sid)
    ref = SessionRef(authority.profile_id, sid)
    try:
        running = await authority.submit(editor.actor, Submission('running', ref, {'text': 'RUNNING'}, 'queue'))
        await async_wait_until(started.is_set, timeout=10, what='the first turn is running')
        picked = await editor.dispatch(_mutation(store.persistence, sid, 'pick', {'policy': 'session'}))
        assert picked.get('result', {}).get('status') == 'deferred', picked
        assert picked['result']['edit_approval_policy'] == 'session'
        # The running turn keeps the mode it started under, and viewers still read that one.
        assert _policy(authority, sid) == 'ask'
        assert (await _info(editor, sid))['edit_approval_policy'] == 'ask'
        # A later pick during the same turn replaces the first.
        later = await editor.dispatch(_mutation(store.persistence, sid, 'pick-2', {'policy': 'workspace_session'}))
        assert later.get('result', {}).get('status') == 'deferred', later

        release.set()
        await _settled(authority, running)
        # No further message is needed: the turn's end is the boundary.
        await async_wait_until(lambda: _policy(authority, sid) == 'workspace_session', timeout=10,
                               what='the mode published at the turn boundary')
        assert (await _info(editor, sid))['edit_approval_policy'] == 'workspace_session'
        await _settled(authority, await authority.submit(editor.actor, Submission('next', ref, {'text': 'NEXT'}, 'queue')))
        assert seen == [('RUNNING', 'ask'), ('NEXT', 'workspace_session')]
    finally:
        release.set()
        await editor.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_mode_committed_after_the_turn_settles_supersedes_the_deferred_one(tmp_path, monkeypatch):
    """The turn ended and the user picked again before the drain reached the boundary: the newer pick
    stays, the older deferred one is dropped rather than applied over it."""
    from gateway import session_deferred_pick
    from gateway.session_contract import SessionRef, Submission
    started, release = threading.Event(), asyncio.Event()

    async def handle(event):
        if event.text == 'RUNNING':
            started.set()
            await release.wait()
        return 'ok'
    store, authority, editor, sid = await _acp_session(tmp_path, monkeypatch, handle)
    ref = SessionRef(authority.profile_id, sid)
    held, entered = asyncio.Event(), asyncio.Event()
    real = session_deferred_pick.apply_deferred_pick

    async def gated(*args):
        if not held.is_set():
            entered.set()
            return None  # this boundary skips; the drain reaches the slot again on the next one
        return await real(*args)
    monkeypatch.setattr(session_deferred_pick, 'apply_deferred_pick', gated)
    try:
        running = await authority.submit(editor.actor, Submission('running', ref, {'text': 'RUNNING'}, 'queue'))
        await async_wait_until(started.is_set, timeout=10, what='the first turn is running')
        picked = await editor.dispatch(_mutation(store.persistence, sid, 'pick', {'policy': 'session'}))
        assert picked.get('result', {}).get('status') == 'deferred', picked
        release.set()
        await _settled(authority, running)
        await asyncio.wait_for(entered.wait(), 10)
        newer = await editor.dispatch(_mutation(store.persistence, sid, 'idle-pick', {'policy': 'workspace_session'}))
        assert newer.get('result', {}).get('edit_approval_policy') == 'workspace_session', newer
        assert newer['result'].get('status') != 'deferred'
        held.set()
        await _settled(authority, await authority.submit(editor.actor, Submission('next', ref, {'text': 'NEXT'}, 'queue')))
        assert _policy(authority, sid) == 'workspace_session'
        assert (await _info(editor, sid))['edit_approval_policy'] == 'workspace_session'
    finally:
        release.set()
        held.set()
        await editor.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_mode_pick_on_a_running_session_without_an_editor_is_still_refused(tmp_path, monkeypatch):
    """Only an ACP session has an editor edit mode: busy or idle, another surface's pick is a bad request."""
    from gateway.session_contract import SessionRef, Submission
    started, release = threading.Event(), asyncio.Event()

    async def handle(event):
        started.set()
        await release.wait()
        return 'ok'
    store, authority, editor, _sid = await _acp_session(tmp_path, monkeypatch, handle)
    try:
        gui = (await editor.dispatch({'id': 2, 'method': 'session.create', 'params': {
            'request_id': 'gui', 'source': 'gui', 'cwd': str(tmp_path), 'model': 'frozen'}}))['result']['session_id']
        ref = SessionRef(authority.profile_id, gui)
        await authority.submit(editor.actor, Submission('running', ref, {'text': 'RUNNING'}, 'queue'))
        await async_wait_until(started.is_set, timeout=10, what='the turn is running')
        refused = await editor.dispatch(_mutation(store.persistence, gui, 'pick', {'policy': 'session'}))
        assert refused.get('error', {}).get('data', {}).get('reason') == 'invalid_params', refused
    finally:
        release.set()
        await editor.close()
        store.close_all_db_handles()