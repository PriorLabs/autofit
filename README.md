# Autofit

Autofit by Prior Labs is a Claude Code plugin that builds strong models for
tabular prediction problems, such as churn, demand, delivery times, conversion
or pricing. It builds on [TabPFN](https://priorlabs.ai), a foundation model for
tabular data.

## How it works

You point Claude Code at a table and say what to predict. Autofit sets up the
metric and the validation with you and scores plain TabPFN as a baseline. Then
an agent runs experiments to beat it, one idea at a time: features from domain
knowledge, dates and group statistics, TabPFN's settings. Every experiment is
scored on the same validation rows, fixed before the first one runs. The best
experiments are combined into an ensemble, and you get a fitted model, a report
and commands to predict new rows.

The run happens in the background. A sidebar lists every experiment with its
score, you can steer the agent in the chat, and you can approve each experiment
before it runs.

<p align="center">
  <img src="plugins/autofit/docs/screenshot.png" width="800" alt="An Autofit session in Claude Code: the chat with a steering note and progress updates, an experiment waiting for approval with its code change, and the sidebar with every experiment's score and one earlier experiment opened to its diff">
</p>

## Install

In Claude Code:

```text
/plugin marketplace add PriorLabs/autofit
/plugin install autofit@priorlabs
```

The requirements, sign-in, updates, cost and where your data goes are in the
plugin's [README](plugins/autofit/README.md). The documentation is at
[docs.priorlabs.ai/autofit](https://docs.priorlabs.ai/autofit).

## This repository

| Path | Contents |
| --- | --- |
| `plugins/autofit/` | The plugin, the only folder that installs |
| `tests/`, `qa/` | Tests and live test scenarios |

[CONTRIBUTING.md](CONTRIBUTING.md) covers development and releases, and
[SECURITY.md](SECURITY.md) how to report a security problem. Autofit is licensed
under [Apache 2.0](LICENSE).
