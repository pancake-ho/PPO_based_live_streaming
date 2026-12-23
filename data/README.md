# DASH video ladders

The simulator uses constant-rate estimates from the bundled static manifests. Each row represents one available encoding of a complete two-second chunk. The repository contains metadata only.

| CLI name | Video | Chunks | Rates | Mbps |
| --- | --- | ---: | ---: | ---: |
| `bbb` | [Big Buck Bunny](bbb_2s_dataset_approx.csv) | 298 | 20 | 0.045–4.219 |
| `elephants` | [Elephants Dream](elephants.csv) | 326 | 20 | 0.046–4.228 |
| `forest` | [Of Forest and Men](forest_men.csv) | 226 | 19 | 0.046–3.798 |
| `swiss` | [The Swiss Account](swiss_account_dataset.csv) | 1,724 | 17 | 0.090–4.262 |
| `sintel` | [Sintel](sintel_dataset.csv) | 444 | 9 | 0.258–6.214 |
| `tears` | [Tears of Steel](tears_of_steel_dataset.csv) | 298 | 4 | 0.452–1.609 |

Pass an alias or a CSV path to `--datasets`. The [loader](../proposed/environment/dash.py) requires contiguous `chunk_idx` values starting at 1, unique nonnegative `rep_idx` values per chunk, a fixed ladder of positive integer `bitrate_kbps` values and constant positive `duration_sec`. The simulator computes transmission size from rate and duration. The estimated `size_bytes` column is for reference.

## Rebuild one CSV

Run from the repository root with an unused output filename.

```bash
python -m proposed.run.manifest data/BigBuckBunny_2s_onDemand_2014_05_09.mpd bbb.csv
```

The converter reads video bandwidths in a single static period, orders them by rate and assigns IDs from zero. It discards an incomplete final chunk. Set `--seconds` to change the assumed duration. Variable segment timelines and measured per-segment sizes are outside this model.
