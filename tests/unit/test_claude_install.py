import json
import pytest

from agents_memory_ledger import doctor
from agents_memory_ledger.__main__ import main
from agents_memory_ledger.adapters import install


def test_claude_hook_lifecycle(tmp_path, monkeypatch, capsys):
    home, data = tmp_path / 'Claude profile', tmp_path / 'data'
    home.mkdir()
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(home))
    path = home / 'settings.json'
    other = {'type': 'command', 'command': 'echo personal'}
    initial = {'permissions': {'deny': ['Read(.env)']}, 'disableAllHooks': True,
               'hooks': {'PostToolUse': [{'matcher': 'Read', 'hooks': [other]}]}}
    path.write_text(json.dumps(initial), encoding='utf-8')

    def cli(*args):
        assert main(['agents', *args, '--data-dir', str(data)]) == 0
        return json.loads(capsys.readouterr().out)

    result = cli('install', 'claude-code')
    assert result['disabled'] and set(result['events'].values()) == {'installed'}
    assert '--agent claude-code' in result['next']
    saved = path.read_bytes()
    cli('install', 'claude-code')
    assert saved == path.read_bytes()
    assert cli('list')['claude-code']['events'] == result['events']
    assert json.loads(path.with_name(path.name + '.agents-memory-ledger.bak').read_bytes()) == initial
    config = json.loads(saved)
    assert config['hooks']['PreToolUse'][0]['matcher'] == '^mcp__agents_memory_ledger__fact_store$'
    assert config['hooks']['SessionStart'][0]['matcher'] == 'compact'
    assert 'matcher' not in config['hooks']['Stop'][0]
    del config['hooks']['UserPromptSubmit']
    del config['hooks']['Stop']
    path.write_text(json.dumps(config), encoding='utf-8')
    checked = doctor.examine(data, tmp_path/'no-codex', tmp_path/'no-hermes', fix=True)
    assert 'claude-code' in checked['repaired'] and not checked['ok']
    assert any('disableAllHooks' in f['message'] for f in checked['findings'])
    assert cli('remove', 'claude-code')['events'] == dict.fromkeys(
        ('PreToolUse', 'PostToolUse', 'UserPromptSubmit', 'Stop', 'SessionStart'), 'missing')
    assert json.loads(path.read_bytes()) == initial
    assert 'claude-code' not in install.installed(data)


def test_invalid_claude_settings_untouched(tmp_path, capsys):
    path = tmp_path / 'settings.json'
    path.write_bytes(b'{ broken')
    with pytest.raises(ValueError, match='settings.json'):
        install.install_claude_code(tmp_path/'data', tmp_path)
    assert path.read_bytes() == b'{ broken'
    # installing every agent found, or listing them, goes on past the broken file and names it
    homes = {agent: tmp_path / 'absent' / agent for agent in install.FOUND}
    homes['opencode'], homes['claude-code'] = tmp_path / 'opencode', tmp_path
    homes['opencode'].mkdir()
    found = install.install_found(tmp_path / 'data', homes)
    assert found['opencode']['plugin'] == 'installed' and 'settings.json' in found['claude-code']['error']
    flags = {'codex': '--codex-home', 'hermes': '--hermes-home', 'opencode': '--opencode-home',
             'dsh': '--dsh-home', 'zcode': '--zcode-config', 'claude-code': '--claude-home'}
    where = [word for agent, flag in flags.items() for word in (flag, str(homes[agent]))]
    assert main(['agents', 'list', '--data-dir', str(tmp_path / 'data'), *where]) == 0
    assert 'settings.json' in json.loads(capsys.readouterr().out)['claude-code']['error']
    assert path.read_bytes() == b'{ broken'
