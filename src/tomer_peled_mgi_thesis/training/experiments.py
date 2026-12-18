"""Training configurations of the research questions (proposal, sections "Research Question 1" and "2").

All start from one base config: the hyperparameters chosen by the tuning study. Only the input settings change,
so the models differ only in what they see.

- RQ1: all modalities, monthly S1 and S2 (the base config itself), trained on all training sites.
- RQ2a: modalities added one by one in the proposal's order, from an S2-only baseline (`config.MODALITIES`).
- RQ2b: monthly vs yearly S1 and S2, all four combinations; monthly + monthly is the RQ1 model.
"""

import dataclasses

from tomer_peled_mgi_thesis.training.config import MODALITIES, TrainConfig, default_run_name


def rq1_config(base: TrainConfig) -> TrainConfig:
    """The RQ1 model: `base` with all modalities and monthly S1 and S2.

    Examples:
        >>> rq1_config(TrainConfig(modalities=("S2",))).modalities == MODALITIES
        True
    """
    return dataclasses.replace(base, modalities=MODALITIES, s1_temporal="monthly", s2_temporal="monthly")


def rq2a_configs(base: TrainConfig) -> dict[str, TrainConfig]:
    """RQ2a: one config per step of adding modalities in the proposal's order (S2, +S1, +SRTM, ... +LandScan).

    Monthly S1 and S2. The last step (all eight) equals the RQ1 model.

    Args:
        base: Tuned config.

    Returns:
        Run name -> config, in order; 8 configs.

    Examples:
        >>> [c.modalities[-1] for c in rq2a_configs(TrainConfig()).values()][:3]
        ['S2', 'S1', 'SRTM']
    """
    configs = [dataclasses.replace(rq1_config(base), modalities=MODALITIES[: k + 1]) for k in range(len(MODALITIES))]
    return {f"rq2a-{k + 1}-{default_run_name(c)}": c for k, c in enumerate(configs)}


def rq2b_configs(base: TrainConfig) -> dict[str, TrainConfig]:
    """RQ2b: all modalities with monthly / yearly S1 x monthly / yearly S2 (4 configs; monthly + monthly = RQ1).

    Args:
        base: Tuned config.

    Returns:
        Run name -> config.

    Examples:
        >>> sorted((c.s1_temporal, c.s2_temporal) for c in rq2b_configs(TrainConfig()).values())[0]
        ('monthly', 'monthly')
    """
    configs = [dataclasses.replace(rq1_config(base), s1_temporal=s1, s2_temporal=s2)
               for s1 in ("monthly", "yearly") for s2 in ("monthly", "yearly")]
    return {f"rq2b-{default_run_name(c)}": c for c in configs}
