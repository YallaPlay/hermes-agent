"""``PreparedMutations`` fences only transcript controls: metadata (``rename``, ``archive``) carries no
``expected_generation``, matching the owner's ``gateway.session_mutations._METADATA``."""
import pytest


class _Client:
    def __init__(self):
        self.sent = []

    async def rpc(self, method, **params):
        self.sent.append((method, params))
        if method == 'session.resume':
            return {'revision': 3, 'execution_generation': 7}
        return {'status': 'applied'}


@pytest.mark.asyncio
@pytest.mark.parametrize('operation, payload', [('archive', {'archived': True}), ('rename', {'title': 'T'})])
async def test_metadata_mutations_are_unfenced(operation, payload):
    from hermes_cli.gateway_mutations import PreparedMutations
    client = _Client()
    assert await PreparedMutations().apply(client, 's', operation, payload) == {'status': 'applied'}
    method, params = client.sent[-1]
    assert method == 'session.mutate' and params['operation'] == operation
    assert params['expected_revision'] == 3 and 'expected_generation' not in params


@pytest.mark.asyncio
async def test_transcript_mutations_stay_fenced():
    from hermes_cli.gateway_mutations import PreparedMutations
    client = _Client()
    await PreparedMutations().apply(client, 's', 'reset', {})
    assert client.sent[-1][1]['expected_generation'] == 7


def test_client_metadata_set_is_a_subset_of_the_owners():
    from gateway.session_mutations import _METADATA as owner
    from hermes_cli.gateway_mutations import _METADATA as client
    assert {'rename', 'archive'} <= client <= owner
