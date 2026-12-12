# Records and attribution

Google Quantum AI, *Data for “Quantum error correction below the surface code
threshold”*, v1.0.0 (2024), [Zenodo 13273331](https://doi.org/10.5281/zenodo.13273331).
The acquisition and the published performance of the original decoders are described
in [Nature 638, 920–926 (2025)](https://doi.org/10.1038/s41586-024-08449-y).
The [pinned mirror](https://github.com/yasu-a/Hem3FinetuningDem/tree/e0e729af07e27f550cd31372cd8aa3ada43babb0/data/ler)
credits Google and records the data license as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Preserve that attribution and indicate changes when reusing the derived records.
No endorsement is implied.

We used the mirror's three complete d3_at_q6_7/Z experiments. Google’s ideal circuit
is named circuit.stim there. Detection events and actual observable flips are in
Stim b8 order. The pre-existing detector events are the benchmark inputs. Record
IDs are (round count, zero-based archive row). A row refers to the same shot in
all files for that group. We did not concatenate experiments or infer timestamps.

All nine member SHA-256 digests were checked against the pinned metadata. We could
not independently compare with a direct Zenodo download on the measurement host.
For a second source check use the original google_105Q_surface_code_d3_d5_d7.zip
(publisher MD5 21fa6ad35b395d838ebcdbc92e364a12) with an **empty** destination.

```sh
python -m triage.inputs --archive /path/to/google_105Q_surface_code_d3_d5_d7.zip --root work/original
```

Without --archive the loader reads only the nine files via the pinned mirror.
Checksums are fixed in triage/inputs.json, including checksums for local reruns.
A mismatch stops the experiment. The repository excludes raw measurements,
detector bitstrings, source circuits and model weights from other projects.
The derived arrays retain the actual logical bit to support independent scoring.
Changes comprise unpacking, model construction, our predictions, features, timings,
synthetic queue replay and scoring. Timing is local classical processing. Actual
device feedback latency, Google decoder calibration and live control were not measured.

The release loader fetches the pinned commit through GitHub's contents API
with the raw media type. We independently fetched all nine members through
this route and compared each byte to the files used for the study. This
verifies the mirror path, without resolving whether the original ZIP differs.
