# `dsp.stim_artifact_remover`

Period-based Artifact Reconstruction and Removal Method (`PARRM`) und Schmalband-Scanner für gefaltete Stimulationsaliase.

```python
from commonsense_dbs import stim_artifact_remover
```

## Alias-Erkennung, Periodenoptimierung & PARRM-Filterung

<div class="cs-autosummary" markdown>

| Funktion / Methode | Kurzbeschreibung |
|---|---|
| [`compute_aliased_stim_frequencies`](../generated/dsp.stim_artifact_remover.compute_aliased_stim_frequencies.md) | Compute stim fundamental and harmonics folded into $(0, f_s/2)$. |
| [`auto_detect_stim_frequency`](../generated/dsp.stim_artifact_remover.auto_detect_stim_frequency.md) | Detect active stimulation and/or narrowband subharmonic/alias peaks. |
| [`scan_narrowband_artifact_peaks`](../generated/dsp.stim_artifact_remover.scan_narrowband_artifact_peaks.md) | Scan $[4\text{ Hz}, f_s/2]$ for narrowband stimulation artifact lines. |
| [`find_period_lfp_parrm`](../generated/dsp.stim_artifact_remover.find_period_lfp_parrm.md) | Estimate exact stimulation period $T$ in samples (`FindPeriodLFP.m`). |
| [`periodic_filter_parrm`](../generated/dsp.stim_artifact_remover.periodic_filter_parrm.md) | Construct the linear PARRM periodic kernel (`PeriodicFilter.m`). |
| [`apply_parrm_filter`](../generated/dsp.stim_artifact_remover.apply_parrm_filter.md) | Apply the edge-corrected PARRM linear filter (`Example.m` line 32). |
| [`run_parrm`](../generated/dsp.stim_artifact_remover.run_parrm.md) | Run PARRM stimulation-artifact removal on a 1D `250 Hz µV` LFP signal. |

</div>
