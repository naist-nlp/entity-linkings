from typing import Any


def log_evaluation_to_wandb(settings: dict[str, Any], metrics: dict[str, Any]) -> None:
    """Log one evaluation to W&B as a run of its own.

    As with training, the project, the run name and the like come from W&B's environment
    variables (WANDB_PROJECT, WANDB_NAME, ...). The settings go to the run config, and the
    metrics to its summary.
    """
    import wandb

    with wandb.init(config=settings, job_type="evaluation") as run:
        run.log(metrics)
