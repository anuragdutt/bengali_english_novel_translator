import pytest

from novel import cli


def test_help_lists_doctor(capsys):
    with pytest.raises(SystemExit) as result:
        cli.main(["--help"])

    assert result.value.code == 0
    assert "doctor" in capsys.readouterr().out


def test_doctor_propagates_exit_code(monkeypatch):
    monkeypatch.setattr(cli, "run_doctor", lambda *_: 1)

    assert cli.main(["doctor"]) == 1
