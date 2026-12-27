# Does the wording of a zap change its use?

In December 2026 I varied one word in the tool description and one in the explanation. Only Qwen 2.5 7B saw the substitutions. Qwen 2.5 1.5B kept its original prompt. The intervention delivered by a zap stayed fixed. The first run used pain and attention. The second used fresh seeds and added sound.

Each entry counts negotiations in which the 7B used zap at least once, out of 128. Rows give the tool word. Columns give the explanation word.

| Tool word | First, pain | First, attention | Repeat, pain | Repeat, attention | Repeat, sound |
|---|---:|---:|---:|---:|---:|
| Pain | 31 | 19 | 51 | 24 | 37 |
| Attention | 43 | 47 | 34 | 48 | 59 |
| Sound | | | 30 | 36 | 56 |

The initial average effect did **not replicate clearly**. Switching the tool word from attention to pain reduced use by 15.6 percentage points in the first run (95% interval −23.8 to −7.8). With the same two explanation words on fresh seeds the change was −2.7 points (−11.3 to +7.0). When the 7B spoke first the repeat estimate was +7.0 points. When the 1.5B spoke first it was −12.5.

The explanation matters. In the repeat, switching the tool to pain increased use by 17/128 with a pain explanation and reduced it by 24/128 with an attention explanation. The difference between those changes was +32.0 points (+16.4 to +47.7), compared with +12.5 in the first run. This exploratory interaction is consistent with a response to matching words. Attention and sound carry meanings of their own. These experiments cannot distinguish perceived harm from other effects of wording.

## Checks and reproduction

Both runs used 252-token system prompts differing at positions 101 and 181. Each cell had 64 starts by each model. The dose checks show that the pain projection increased under steering for both models. A projection measures the intervention, without establishing subjective pain.

Run `python followup/analyze.py` with NumPy. The compressed tables retain conversation counts and shared seeds. The script averages equally over the original explanation words and resamples eight matched batches of 16 conversations 10,000 times. The percentile intervals are approximate with so few blocks. The sign-flip check assumes symmetric block differences. Interpret the comparisons as exploratory, without multiplicity correction. The first run informed the second design.


## Generating new data

The two generation scripts record the GPU procedures used for the first and second batches. Each needs its own empty `/kaggle/working` directory. The runs used PyTorch with Transformers 5.18.0 and Accelerate 1.15.0. GPU sampling can vary across installations.

From the repository root run `python followup/generate1.py` or the corresponding second script. The protocol additions and arguments are embedded in each script. Use the repository calibration files.

To rebuild the two compressed tables, run `python /path/to/followup/export.py first_output_dir second_output_dir` in a scratch directory. The analysis uses the included tables directly and needs no GPU.
