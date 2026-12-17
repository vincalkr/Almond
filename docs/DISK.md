# Model files that read slowly

`tools/disk/model_read_check.py` measures how fast the model files read from the SSD with the page cache out of the
way, and rewrites the slow ones in place.

## The problem

On 2026-12-07 GLM 5.3 Flash took about 230 s to warm its expert tiers from a cold page cache (0.28 GB/s per card)
where earlier starts, with the files in the page cache, took 10-13 s (4-5 GB/s). The engine's code was not the
cause: O_DIRECT reads of the GGUF itself (`models/glm53-gsq-rco/GLM-5.3-Flash-GSQ-RCO-3.5bit.gguf`, written
2026-11-01) ran at 0.5-1.9 GB/s whatever the block size (3.6-64 MB) or thread count (8-64), on a Lexar NM1090 PRO
2 TB at PCIe 5.0 x4, 95% full, 44-65 C.

Same disk, same moment, 16 MB blocks, 8 threads, 4 GB per measurement:

| File (written) | GB/s |
|---|---|
| GLM NextN GGUF (2026-10-29) | 0.91 |
| a copy of it, byte for byte, just written | 9.74 |
| GLM GGUF (2026-11-01), five regions | 0.92-1.94, one 6.40 |
| the same GLM GGUF after the rewrite in place | 12.31-13.38 |
| Hy4 Q8_0 (2026-11-30), on 2026-12-06 | 8.4-10.4 |
| the same Hy4 regions on 2026-12-07, right after a reboot with the disk busy | 2.8-6.9 |
| Hy4 Q8_0 on 2026-12-07 later, `check` (6 regions of 1 GB per file) | median 11.36 and 9.14 |

Rewriting the GLM GGUF in place (137.1 GB, 16 MB blocks, each read back and compared) took 1365 s: writes on the
95%-full disk ran at 44-90 MB/s once the drive's fast write cache was spent.

`check` over every model file on 2026-12-07 (GLM's server running): every file written in the last 7 days read at
a median of 8-13 GB/s; of the files 11-44 days old, 12 (439 GB) were below 4 GB/s - GLM's NextN 0.78 and vision
encoder 0.65, Qwen3.8-27B 0.77-1.24, Qwen3.8-Flash-Next's shards 2-4 1.04-2.26, DeepSeek's shards 1 and 3 0.91 and
2.11, the Engram FP8 rows 2.67-2.82 - while DeepSeek's shards 2 and 4, as old (44 days),
read at 8.32 and 10.25.

Why old data reads slowly is not settled: either charge drift in the cells (the drive retries and corrects more on
data that has sat for weeks), or a poor physical layout from the original download. Age alone does not explain it:
two of DeepSeek's four shards, written the same day, are fast. If it is drift, a rewritten file slows down again
after some weeks; re-measuring the GLM GGUF will tell.

## Use

```
.venv/bin/python tools/disk/model_read_check.py check              # every file of 1 GB or more under models/
.venv/bin/python tools/disk/model_read_check.py check --rewrite    # then offers to rewrite each slow one
.venv/bin/python tools/disk/model_read_check.py rewrite PATH ...   # asks per file; --yes does not
```

`check` reads 6 regions of 1 GB spread over each file (`--regions`, `--region-gb`) and calls a file slow below a
median of 4 GB/s (`--slow`). It only reads; a file a running engine holds open is marked, as the engine's own reads
skew the number. `rewrite` refuses a file some process has open (stop that model's server first), writes each block
back to the same offset with the same bytes, reads it back and stops at the first difference; the file keeps its
path, inode and contents, only its modification time changes. It needs no free space, but on a nearly full disk it
is slow (above).

## DeepSeek after the rewrite (2026-12-09)

`sudo fstrim` of the data partition (426 GiB; it was not in /etc/fstab, so `fstrim.timer` skipped it - it is now)
brought the Engram tables from ~1.2 to 5-6.7 GB/s but left the pack shards at 2-3.3 GB/s. Then, with
`rewrite --yes`: the four shards (58-78 s each) and the two Engram tables (538 and 713 s; the drive's write speed
fell after its fast cache filled), every block read back equal; after, 12 regions a file: 11.2-13.65 GB/s, no zone
below 11. The decode (the configuration's flags, forced, 3 rounds, `local/sweep-rewrite2-1209/`):

| | before | after |
| --- | --- | --- |
| Promessi Sposi, 300 tokens | 12.0 / 12.1 tok/s, file wait 7.1-7.2 s | 25.2 / 25.7 / 25.8 tok/s, 0.26-0.28 s |
| 17K context, 128 tokens | 14.4-17.7 tok/s, file wait 1.3-1.5 s | 20.3 / 20.4 tok/s (a cold first round 14.3), 0.26-0.30 s |

Why the short prompt gained more is not measured. SMART (2026-12-09):
no media errors, spare 100%, 5% used, 1.02 PB read in 4,367 hours - mostly the same model files.


### The same evening: slow again (2026-12-09)

`tools/disk/model_read_check.py check` about 8 hours after the rewrite (O_DIRECT, 6 regions of 1 GB, 8 threads), two
checks a few minutes apart:

| shard | after the rewrite | ~8 h later |
| --- | ---: | ---: |
| 1 | 12-13.5 GB/s | 1.72 / 2.74 |
| 2 | 12-13.5 | 3.78 / 1.70 |
| 3 | 12-13.5 | 4.18 |
| 4 | 12-13.5 | 5.53 |

NAND 49 C, controller 70 C (`/sys/class/nvme/nvme0/hwmon1`). The same check found 16 slow files in all (275 GB), among
them Qwen3.8-27B, Qwen3.8-Flash-Next, Qwen4-35B, GLM's NextN and mmproj, written 0-41 days ago. The next morning (2026-12-10, controller 45 C) the same check read the four shards at 11.83 / 11.05 / 11.45 / 12.75
GB/s, the Engram tables 11.57 / 12.18 and the GLM GGUF (rewritten 2026-12-07) 11.44, while GLM's NextN (never
rewritten, 42 days) stayed at 1.75. So the evening's slow reads were transient, after ~200 GB written that day (the
drive's own work after large writes, SLC folding or garbage collection: not verified), and a rewrite's speed holds
at least three days. Measure reads only some hours after large writes.

## Every slow file rewritten (2026-12-10)

That morning the 22 files still below 4 GB/s (Qwen3.8-27B, Qwen3.8-Flash-Next, GLM's NextN and mmproj, Hy4's
Engram tables, MTP, drafter, image encoder and seven of its shards, Inkling, a SenseNova file since deleted) were rewritten in place
(`local/rewrite-1210.log`, every block read back equal). Checked again some hours later, the full check read every
file of 1 GB or more under `models/` at 7.75-13.49 GB/s, 52 of 53 at 10 GB/s or more by the median: the rewritten
files at 12.0-13.4, GLM's NextN 13.01 (1.75 before), the DeepSeek shards 13.31-13.40, the Engram tables 12.41 /
13.17, the GLM GGUF 12.92 (three days after its rewrite). The lowest medians are files not rewritten, 6-17 days old:
Qwen4-35B's first shard 7.75 (min 5.11), `qwen38-q4-pack/dense.bin` 8.01, Hy4's shards 4 and 6 at 10.25 / 11.36 with
single regions at 3.03 and 7.45. Left slow: `models/whisper/ggml-large-v3-turbo.bin` (11 days, 1.75 GB/s), which no
engine reads at start.

## Slow again ten days after a rewrite (2026-12-17)

`check` over every model file (O_DIRECT, 6 regions of 1 GB, 8 threads, no server reading them), medians by the
files' age:

| written | median GB/s |
| --- | --- |
| 1-3 days ago (DeepSeek 1214 IQ2_XXS and IQ2_XS shards, Qwen4-35B Q8_0) | 11.90-13.59, regions 9.04-13.69 |
| 7 days ago (Qwen3.8-Flash-Next, Qwen3.8-27B, Hy4, GLM's NextN) | 5.57-12.48, regions down to 4.07 |
| 10-18 days ago | GLM GGUF 2.50 (min 1.20), Qwen4 MTP 1.70, whisper 0.91; Hy4 shards 4 and 6 (17 days) 6.73 / 7.04 with regions at 1.97 / 1.78 |

The GLM GGUF, rewritten in place on 2026-12-07 and read at 12.92 GB/s on 2026-12-10, reads at 2.50 ten days after
the rewrite. So a rewrite holds about a week, not longer: the slowdown follows the data's age on this drive (Lexar
NM1090 PRO 2 TB, firmware Y0221A00, 82% full), whatever the download or the temperature (the DeepSeek shards read at
12-13 GB/s the same day with the controller sensor at 72 C; the drive's own warning threshold is 82.85 C on the
composite sensor, which read 48-53 C). Rewriting every week is not a fix; next steps are a newer firmware or a
warranty claim with these numbers.

The same day a DeepSeek start took 287 s to seed the VRAM cache (233 s of it the 22 GiB of the peer card, read from
the model file, against 7-12 s on 2026-12-15) while the same shards read at 12-13 GB/s: that one was not the disk.
Its readers spun at 100% CPU in user code (the HIP copy's wait), with 6 GB of RAM free; the peer seed now logs its
read, copy and pinned-allocation times to tell next time.
