"""Bash completion for hk, generated from its commands so a Tab runs no Python."""

import shlex

import click

from hackathon import policy
from hackathon.cli import ScenarioType, SolverType
from hackathon.scenario import scenarios_root

TEMPLATE = """\
_hk_scenarios() {
  local file
  for file in SCENARIOS_ROOT/*/scenario.toml; do
    [ -e "$file" ] || continue
    file=${file%/scenario.toml}
    printf '%s\\n' "${file##*/}"
  done
}

_hk_solvers() {
  local file
  for file in POLICY_ROOT/*/__init__.py; do
    [ -e "$file" ] || continue
    file=${file%/__init__.py}
    file=${file##*/}
    case "$file" in _*) continue ;; esac
    printf '%s\\n' "$file"
  done
}

_hk() {
  local cur=${COMP_WORDS[COMP_CWORD]} prev=${COMP_WORDS[COMP_CWORD-1]}
  local verb=${COMP_WORDS[1]} words="" flags="" positional=""
  COMPREPLY=()
  if [ "$COMP_CWORD" -eq 1 ]; then
    case "$cur" in
      -*) words="--help" ;;
      *) words="VERBS" ;;
    esac
    COMPREPLY=($(compgen -W "$words" -- "$cur"))
    return
  fi
  case "$prev" in
    --scenario) COMPREPLY=($(compgen -W "$(_hk_scenarios)" -- "$cur")); return ;;
VALUE_OPTIONS
  esac
  case "$verb" in
FLAGS
  esac
  case "$cur" in
    -*) words=$flags ;;
    *)
      if [ "$positional" = scenario ] && [ "$COMP_CWORD" -eq 2 ]; then
        words=$(_hk_scenarios)
      elif [ "$positional" = solver ] && [ "$COMP_CWORD" -eq 2 ]; then
        words=$(_hk_solvers)
      elif [ -z "$positional" ] && [ -z "$cur" ]; then
        words=$flags
      fi
      ;;
  esac
  COMPREPLY=($(compgen -W "$words" -- "$cur"))
}

complete -o default -F _hk hk
"""


def _long(options: list[str]) -> list[str]:
    return [option for option in options if option.startswith("--")]


def bash(group: click.Group) -> str:
    """The completion script for every visible verb and its long flags."""
    verbs = {
        name: command for name, command in group.commands.items() if not command.hidden
    }
    value_options: set[str] = set()
    cases = []
    for name, command in verbs.items():
        flags = ["--help"]
        positional = ""
        for param in command.params:
            if isinstance(param, click.Argument) and not positional:
                if isinstance(param.type, ScenarioType):
                    positional = "scenario"
                elif isinstance(param.type, SolverType):
                    positional = "solver"
                else:
                    positional = "other"
            elif isinstance(param, click.Option):
                names = _long(param.opts + param.secondary_opts)
                flags.extend(names)
                if not param.is_flag and not isinstance(param.type, ScenarioType):
                    value_options.update(names)
        cases.append(
            f'    {name}) flags="{" ".join(flags)}" positional={positional} ;;'
        )
    value_case = (
        f"    {'|'.join(sorted(value_options))}) return ;;" if value_options else ""
    )
    return (
        TEMPLATE.replace("SCENARIOS_ROOT", shlex.quote(str(scenarios_root())))
        .replace("POLICY_ROOT", shlex.quote(policy.__path__[0]))
        .replace("VERBS", " ".join(verbs))
        .replace("VALUE_OPTIONS", value_case)
        .replace("FLAGS", "\n".join(cases))
    )
